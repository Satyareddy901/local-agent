package main

// ════════════════════════════════════════════════════════════════════════════
// LocalAI Ingestion + RAG Query Agent
//
// Ingestion side (background):
//   - Polls RSS feeds, scrapes watched URLs, watches a PDF/text folder
//   - Chunks → embeds via Ollama → upserts into Qdrant
//
// Query side (HTTP server on :8080):
//   POST /ask          {"question": "..."}  → {"answer": "...", "sources": [...]}
//   GET  /ask?q=...    → same, for quick curl tests
//   GET  /health       → {"status":"ok"}
// ════════════════════════════════════════════════════════════════════════════

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"encoding/xml"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// ── Config ───────────────────────────────────────────────────────────────────

const (
	OllamaBase   = "http://localhost:11434"
	QdrantBase   = "http://localhost:6333"
	Collection   = "knowledge_base"
	EmbedModel   = "nomic-embed-text" // ollama pull nomic-embed-text
	ChatModel    = "llama3"           // ollama pull llama3  (or any model you have)
	VectorSize   = 768                // nomic-embed-text dimension
	ChunkSize    = 800                // characters per chunk
	ChunkOverlap = 120
	PDFWatchDir  = "./data/pdfs"
	ServerAddr   = ":8080"
	TopK         = 5 // how many chunks to retrieve per query
)

// RSS feeds to poll — add your own
var rssFeeds = []string{
	"https://feeds.bbci.co.uk/news/world/rss.xml",
	"https://feeds.bbci.co.uk/news/technology/rss.xml",
	"https://www.reutersagency.com/feed/?best-topics=tech",
	"https://techcrunch.com/feed/",
	"https://feeds.arstechnica.com/arstechnica/index",
	"https://www.theverge.com/rss/index.xml",
}

// Plain websites to re-scrape periodically
var watchedURLs = []string{
	// "https://example.com/blog",
}

// ── Types ────────────────────────────────────────────────────────────────────

type RSS struct {
	Channel struct {
		Items []struct {
			Title       string `xml:"title"`
			Link        string `xml:"link"`
			Description string `xml:"description"`
			PubDate     string `xml:"pubDate"`
		} `xml:"item"`
	} `xml:"channel"`
}

type Chunk struct {
	ID        string
	Text      string
	Source    string
	Title     string
	FetchedAt string
}

type EmbedRequest struct {
	Model string `json:"model"`
	Input string `json:"input"`
}

type EmbedResponse struct {
	Embeddings [][]float64 `json:"embeddings"`
}

// ── Qdrant search result types ────────────────────────────────────────────────

type QdrantSearchRequest struct {
	Vector      []float64 `json:"vector"`
	Limit       int       `json:"limit"`
	WithPayload bool      `json:"with_payload"`
}

type QdrantSearchResult struct {
	Result []struct {
		Score   float64 `json:"score"`
		Payload struct {
			Text      string `json:"text"`
			Source    string `json:"source"`
			Title     string `json:"title"`
			FetchedAt string `json:"fetched_at"`
		} `json:"payload"`
	} `json:"result"`
}

// ── Ollama chat types ────────────────────────────────────────────────────────

type OllamaChatRequest struct {
	Model    string        `json:"model"`
	Messages []ChatMessage `json:"messages"`
	Stream   bool          `json:"stream"`
}

type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type OllamaChatResponse struct {
	Message ChatMessage `json:"message"`
}

// ── HTTP handler types ────────────────────────────────────────────────────────

type AskRequest struct {
	Question string `json:"question"`
}

type AskResponse struct {
	Answer  string   `json:"answer"`
	Sources []string `json:"sources"`
}

// ════════════════════════════════════════════════════════════════════════════
// MAIN
// ════════════════════════════════════════════════════════════════════════════

func main() {
	log.Println("📡 LocalAI Agent starting...")

	if err := ensureCollection(); err != nil {
		log.Fatal("Qdrant setup failed: ", err)
	}
	os.MkdirAll(PDFWatchDir, 0755)

	// Start ingestion loop in the background
	go func() {
		interval := getEnvDuration("INGEST_INTERVAL", 1*time.Hour)
		log.Printf("⏱  Ingestion polling every %v\n", interval)
		runIngestionCycle()
		ticker := time.NewTicker(interval)
		for range ticker.C {
			runIngestionCycle()
		}
	}()

	// Start query HTTP server in the foreground
	startQueryServer()
}

// ════════════════════════════════════════════════════════════════════════════
// QUERY SERVER  –  the part that was missing before
// ════════════════════════════════════════════════════════════════════════════

func startQueryServer() {
	mux := http.NewServeMux()
	mux.HandleFunc("/ask", handleAsk)
	mux.HandleFunc("/health", handleHealth)

	log.Printf("🚀 Query server listening on %s\n", ServerAddr)
	log.Println("   POST /ask  {\"question\": \"your question here\"}")
	log.Println("   GET  /ask?q=your+question")
	if err := http.ListenAndServe(ServerAddr, mux); err != nil {
		log.Fatal("Server error: ", err)
	}
}

// handleHealth — GET /health
func handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
}

// handleAsk — POST /ask  or  GET /ask?q=...
func handleAsk(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	var question string

	switch r.Method {
	case http.MethodGet:
		question = strings.TrimSpace(r.URL.Query().Get("q"))

	case http.MethodPost:
		var req AskRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, `{"error":"invalid JSON body"}`, http.StatusBadRequest)
			return
		}
		question = strings.TrimSpace(req.Question)

	default:
		http.Error(w, `{"error":"use GET or POST"}`, http.StatusMethodNotAllowed)
		return
	}

	if question == "" {
		http.Error(w, `{"error":"question is empty"}`, http.StatusBadRequest)
		return
	}

	log.Printf("❓ Question: %s\n", question)

	answer, sources, err := ragQuery(question)
	if err != nil {
		log.Printf("  ⚠️  ragQuery error: %v\n", err)
		http.Error(w, fmt.Sprintf(`{"error":"%v"}`, err), http.StatusInternalServerError)
		return
	}

	log.Printf("💬 Answer: %s\n", truncate(answer, 120))
	json.NewEncoder(w).Encode(AskResponse{Answer: answer, Sources: sources})
}

// ── RAG core: embed question → search Qdrant → build prompt → call Ollama ──

func ragQuery(question string) (answer string, sources []string, err error) {
	// 1. Embed the question
	vec, err := embed(question)
	if err != nil {
		return "", nil, fmt.Errorf("embedding question: %w", err)
	}

	// 2. Search Qdrant for the top-K most similar chunks
	searchReq := QdrantSearchRequest{
		Vector:      vec,
		Limit:       TopK,
		WithPayload: true,
	}
	body, _ := json.Marshal(searchReq)
	resp, err := http.Post(
		QdrantBase+"/collections/"+Collection+"/points/search",
		"application/json",
		bytes.NewReader(body),
	)
	if err != nil {
		return "", nil, fmt.Errorf("qdrant search: %w", err)
	}
	defer resp.Body.Close()

	var searchResult QdrantSearchResult
	if err := json.NewDecoder(resp.Body).Decode(&searchResult); err != nil {
		return "", nil, fmt.Errorf("parsing qdrant response: %w", err)
	}

	if len(searchResult.Result) == 0 {
		return "I don't have any relevant information about that yet. Try again after the next ingestion cycle.", nil, nil
	}

	// 3. Build context string from retrieved chunks
	var contextBuilder strings.Builder
	seenSources := map[string]bool{}
	for i, hit := range searchResult.Result {
		contextBuilder.WriteString(fmt.Sprintf("[%d] (score %.2f) %s\n\n", i+1, hit.Score, hit.Payload.Text))
		if hit.Payload.Source != "" && !seenSources[hit.Payload.Source] {
			sources = append(sources, hit.Payload.Source)
			seenSources[hit.Payload.Source] = true
		}
	}
	context := contextBuilder.String()

	// 4. Build prompt and call Ollama
	systemPrompt := `You are a helpful assistant. Answer the user's question using ONLY the context provided below.
If the context does not contain enough information, say so honestly.
Do not make up facts. Be concise and clear.`

	userPrompt := fmt.Sprintf(`Context:
%s

Question: %s`, context, question)

	chatReq := OllamaChatRequest{
		Model: ChatModel,
		Messages: []ChatMessage{
			{Role: "system", Content: systemPrompt},
			{Role: "user", Content: userPrompt},
		},
		Stream: false,
	}

	chatBody, _ := json.Marshal(chatReq)
	chatResp, err := http.Post(OllamaBase+"/api/chat", "application/json", bytes.NewReader(chatBody))
	if err != nil {
		return "", nil, fmt.Errorf("ollama chat: %w", err)
	}
	defer chatResp.Body.Close()

	var chatResult OllamaChatResponse
	if err := json.NewDecoder(chatResp.Body).Decode(&chatResult); err != nil {
		return "", nil, fmt.Errorf("parsing ollama response: %w", err)
	}

	return strings.TrimSpace(chatResult.Message.Content), sources, nil
}

// ════════════════════════════════════════════════════════════════════════════
// INGESTION  (unchanged from original, runs in background goroutine)
// ════════════════════════════════════════════════════════════════════════════

func runIngestionCycle() {
	start := time.Now()
	log.Println("🔄 Starting ingestion cycle...")

	total := 0
	total += ingestRSSFeeds()
	total += ingestWebsites()
	total += ingestPDFs()

	log.Printf("✅ Cycle complete: %d chunks ingested in %v\n", total, time.Since(start).Round(time.Second))
}

func ingestRSSFeeds() int {
	count := 0
	for _, feedURL := range rssFeeds {
		resp, err := http.Get(feedURL)
		if err != nil {
			log.Printf("  ⚠️  RSS fetch failed (%s): %v\n", feedURL, err)
			continue
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()

		var rss RSS
		if err := xml.Unmarshal(body, &rss); err != nil {
			log.Printf("  ⚠️  RSS parse failed (%s): %v\n", feedURL, err)
			continue
		}

		for _, item := range rss.Channel.Items {
			text := cleanHTML(item.Title + ". " + item.Description)
			if len(text) < 40 {
				continue
			}
			chunks := chunkText(text, item.Link, item.Title)
			for _, c := range chunks {
				if storeChunk(c) {
					count++
				}
			}
		}
		log.Printf("  📰 %s — processed\n", shortURL(feedURL))
	}
	return count
}

func ingestWebsites() int {
	count := 0
	for _, url := range watchedURLs {
		resp, err := http.Get(url)
		if err != nil {
			continue
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()

		text := cleanHTML(string(body))
		chunks := chunkText(text, url, url)
		for _, c := range chunks {
			if storeChunk(c) {
				count++
			}
		}
	}
	return count
}

func ingestPDFs() int {
	count := 0
	entries, err := os.ReadDir(PDFWatchDir)
	if err != nil {
		return 0
	}
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(strings.ToLower(e.Name()), ".txt") {
			continue
		}
		path := filepath.Join(PDFWatchDir, e.Name())
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		chunks := chunkText(string(data), path, e.Name())
		for _, c := range chunks {
			if storeChunk(c) {
				count++
			}
		}
	}
	return count
}

// ── Chunking & utilities ─────────────────────────────────────────────────────

func chunkText(text, source, title string) []Chunk {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}
	var chunks []Chunk
	runes := []rune(text)
	for i := 0; i < len(runes); i += ChunkSize - ChunkOverlap {
		end := i + ChunkSize
		if end > len(runes) {
			end = len(runes)
		}
		piece := string(runes[i:end])
		id := hashID(source + piece)
		chunks = append(chunks, Chunk{
			ID:        id,
			Text:      piece,
			Source:    source,
			Title:     title,
			FetchedAt: time.Now().Format(time.RFC3339),
		})
		if end == len(runes) {
			break
		}
	}
	return chunks
}

func cleanHTML(s string) string {
	re := regexp.MustCompile(`<[^>]*>`)
	s = re.ReplaceAllString(s, " ")
	s = strings.ReplaceAll(s, "&amp;", "&")
	s = strings.ReplaceAll(s, "&quot;", "\"")
	s = strings.ReplaceAll(s, "&#39;", "'")
	ws := regexp.MustCompile(`\s+`)
	return strings.TrimSpace(ws.ReplaceAllString(s, " "))
}

func hashID(s string) string {
	h := sha256.Sum256([]byte(s))
	return fmt.Sprintf("%x", h)[:32]
}

func shortURL(u string) string {
	u = strings.TrimPrefix(u, "https://")
	u = strings.TrimPrefix(u, "http://")
	if idx := strings.Index(u, "/"); idx > 0 {
		return u[:idx]
	}
	return u
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n]) + "..."
}

// ── Embedding ────────────────────────────────────────────────────────────────

func embed(text string) ([]float64, error) {
	payload := EmbedRequest{Model: EmbedModel, Input: text}
	body, _ := json.Marshal(payload)
	resp, err := http.Post(OllamaBase+"/api/embed", "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	var result EmbedResponse
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}
	if len(result.Embeddings) == 0 {
		return nil, fmt.Errorf("no embeddings returned")
	}
	return result.Embeddings[0], nil
}

// ── Qdrant Storage ───────────────────────────────────────────────────────────

func ensureCollection() error {
	resp, err := http.Get(QdrantBase + "/collections/" + Collection)
	if err == nil && resp.StatusCode == 200 {
		resp.Body.Close()
		log.Println("✅ Qdrant collection ready:", Collection)
		return nil
	}
	if resp != nil {
		resp.Body.Close()
	}

	payload := map[string]interface{}{
		"vectors": map[string]interface{}{
			"size":     VectorSize,
			"distance": "Cosine",
		},
	}
	body, _ := json.Marshal(payload)
	req, _ := http.NewRequest("PUT", QdrantBase+"/collections/"+Collection, bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	r, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer r.Body.Close()
	if r.StatusCode >= 300 {
		b, _ := io.ReadAll(r.Body)
		return fmt.Errorf("qdrant create collection failed: %s", b)
	}
	log.Println("✅ Created Qdrant collection:", Collection)
	return nil
}

func storeChunk(c Chunk) bool {
	vec, err := embed(c.Text)
	if err != nil {
		log.Printf("  ⚠️  embed failed: %v\n", err)
		return false
	}

	point := map[string]interface{}{
		"points": []map[string]interface{}{
			{
				"id":     idToUint(c.ID),
				"vector": vec,
				"payload": map[string]interface{}{
					"text":       c.Text,
					"source":     c.Source,
					"title":      c.Title,
					"fetched_at": c.FetchedAt,
				},
			},
		},
	}

	body, _ := json.Marshal(point)
	req, _ := http.NewRequest("PUT", QdrantBase+"/collections/"+Collection+"/points", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	return resp.StatusCode < 300
}

func idToUint(hexStr string) uint64 {
	var n uint64
	for i := 0; i < 16 && i < len(hexStr); i++ {
		n = n*16 + uint64(hexDigit(hexStr[i]))
	}
	return n
}

func hexDigit(c byte) int {
	switch {
	case c >= '0' && c <= '9':
		return int(c - '0')
	case c >= 'a' && c <= 'f':
		return int(c-'a') + 10
	}
	return 0
}

func getEnvDuration(key string, fallback time.Duration) time.Duration {
	if v := os.Getenv(key); v != "" {
		if d, err := time.ParseDuration(v); err == nil {
			return d
		}
	}
	return fallback
}
