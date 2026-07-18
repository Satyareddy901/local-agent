package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// ── Config

const (
	OllamaBase  = "http://localhost:11434"
	QdrantBase  = "http://localhost:6333"
	Collection  = "knowledge_base"
	EmbedModel  = "nomic-embed-text"
	MCPPort     = "8090"
	BackendPort = "8080"
	TopK        = 4 // how many chunks to retrieve per query
)

var defaultModel = getEnv("OLLAMA_MODEL", "llama3.2")

func getEnv(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

// ── Types 

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type ChatRequest struct {
	Messages  []Message `json:"messages"`
	Model     string    `json:"model,omitempty"`
	SessionID string    `json:"session_id,omitempty"`
}

type OllamaRequest struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	Stream   bool      `json:"stream"`
}

type OllamaResponse struct {
	Message Message `json:"message"`
	Done    bool    `json:"done"`
}

type StreamChunk struct {
	Type    string `json:"type"`
	Content string `json:"content"`
	Model   string `json:"model,omitempty"`
}

type MCPToolCall struct {
	Name      string                 `json:"name"`
	Arguments map[string]interface{} `json:"arguments"`
}

// ── Session Store ─────────────────────────────────────────────────────────────

type Session struct {
	ID       string
	Messages []Message
	Model    string
	mu       sync.Mutex
}

type SessionStore struct {
	sessions map[string]*Session
	mu       sync.RWMutex
}

var store = &SessionStore{sessions: make(map[string]*Session)}

func (s *SessionStore) Get(id string) *Session {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.sessions[id]
}

func (s *SessionStore) GetOrCreate(id, model string) *Session {
	s.mu.Lock()
	defer s.mu.Unlock()
	if sess, ok := s.sessions[id]; ok {
		return sess
	}
	sess := &Session{
		ID:    id,
		Model: model,
		Messages: []Message{{
			Role:    "system",
			Content: "You are a helpful, smart, and friendly AI assistant running locally on the user's machine. You have access to tools. Be concise but thorough. Format code with markdown code blocks.",
		}},
	}
	s.sessions[id] = sess
	return sess
}

func (s *SessionStore) Delete(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.sessions, id)
}

// ── CORS middleware ───────────────────────────────────────────────────────────

func withCORS(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		h.ServeHTTP(w, r)
	})
}

// ── Handlers ──────────────────────────────────────────────────────────────────

func handleChat(w http.ResponseWriter, r *http.Request) {
	var req ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "bad request", 400)
		return
	}

	model := req.Model
	if model == "" {
		model = defaultModel
	}
	sessionID := req.SessionID
	if sessionID == "" {
		sessionID = fmt.Sprintf("sess-%d", time.Now().UnixNano())
	}

	sess := store.GetOrCreate(sessionID, model)
	sess.mu.Lock()
	if len(req.Messages) > 0 {
		sess.Messages = append(sess.Messages, req.Messages[len(req.Messages)-1])
	}
	msgsCopy := make([]Message, len(sess.Messages))
	copy(msgsCopy, sess.Messages)
	sess.mu.Unlock()

	// SSE headers
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Session-ID", sessionID)

	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", 500)
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), 120*time.Second)
	defer cancel()

	// Check for MCP tool use
	userMsg := ""
	for _, m := range req.Messages {
		if m.Role == "user" {
			userMsg = m.Content
		}
	}

	// Retrieve relevant knowledge from Qdrant (RAG)
	ragContext := retrieveContext(userMsg)
	if ragContext != "" {
		msgsCopy = append(msgsCopy, Message{
			Role: "system",
			Content: "Relevant background information retrieved from your knowledge base " +
				"(news, docs, web pages ingested earlier). Use it if relevant, ignore if not:\n\n" + ragContext,
		})
		sendSSE(w, flusher, StreamChunk{Type: "tool_call", Content: "📚 Searching knowledge base..."})
	}

	toolResult := tryMCPTool(userMsg)
	if toolResult != "" {
		msgsCopy = append(msgsCopy, Message{Role: "system", Content: "Tool result: " + toolResult})
		sendSSE(w, flusher, StreamChunk{Type: "tool_call", Content: "🔧 Using tool..."})
	}

	// Stream from Ollama
	fullResponse := ""
	err := streamOllama(ctx, model, msgsCopy, func(token string) {
		fullResponse += token
		sendSSE(w, flusher, StreamChunk{Type: "token", Content: token})
	})

	if err != nil {
		sendSSE(w, flusher, StreamChunk{Type: "error", Content: err.Error()})
		return
	}

	sess.mu.Lock()
	sess.Messages = append(sess.Messages, Message{Role: "assistant", Content: fullResponse})
	sess.mu.Unlock()

	sendSSE(w, flusher, StreamChunk{Type: "done", Content: "", Model: model})
}

func sendSSE(w http.ResponseWriter, f http.Flusher, chunk StreamChunk) {
	data, _ := json.Marshal(chunk)
	fmt.Fprintf(w, "data: %s\n\n", data)
	f.Flush()
}

func handleGetSession(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimPrefix(r.URL.Path, "/api/session/")
	sess := store.Get(id)
	if sess == nil {
		http.Error(w, "not found", 404)
		return
	}
	sess.mu.Lock()
	defer sess.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"id":       sess.ID,
		"messages": sess.Messages[1:],
		"model":    sess.Model,
	})
}

func handleDeleteSession(w http.ResponseWriter, r *http.Request) {
	id := strings.TrimPrefix(r.URL.Path, "/api/session/")
	store.Delete(id)
	w.WriteHeader(204)
}

func handleModels(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	resp, err := http.Get(OllamaBase + "/api/tags")
	if err != nil {
		json.NewEncoder(w).Encode(map[string]interface{}{"models": []map[string]string{{"name": defaultModel}}})
		return
	}
	defer resp.Body.Close()
	var result map[string]interface{}
	json.NewDecoder(resp.Body).Decode(&result)
	json.NewEncoder(w).Encode(result)
}

func handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	ollamaOK := false
	resp, err := http.Get(OllamaBase + "/api/tags")
	if err == nil {
		resp.Body.Close()
		ollamaOK = resp.StatusCode == 200
	}
	json.NewEncoder(w).Encode(map[string]interface{}{
		"status":  "ok",
		"ollama":  ollamaOK,
		"model":   defaultModel,
		"version": "1.0.0",
	})
}

// ── Ollama Streaming ──────────────────────────────────────────────────────────

func streamOllama(ctx context.Context, model string, messages []Message, onToken func(string)) error {
	payload := OllamaRequest{Model: model, Messages: messages, Stream: true}
	body, _ := json.Marshal(payload)

	req, err := http.NewRequestWithContext(ctx, "POST", OllamaBase+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("ollama unreachable — is it running? (%w)", err)
	}
	defer resp.Body.Close()

	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			continue
		}
		var ollamaResp OllamaResponse
		if err := json.Unmarshal([]byte(line), &ollamaResp); err != nil {
			continue
		}
		if ollamaResp.Message.Content != "" {
			onToken(ollamaResp.Message.Content)
		}
		if ollamaResp.Done {
			break
		}
	}
	return scanner.Err()
}

// ── RAG: Qdrant Retrieval ────────────────────────────────────────────────────

type EmbedReq struct {
	Model string `json:"model"`
	Input string `json:"input"`
}

type EmbedResp struct {
	Embeddings [][]float64 `json:"embeddings"`
}

func embedQuery(text string) ([]float64, error) {
	payload := EmbedReq{Model: EmbedModel, Input: text}
	body, _ := json.Marshal(payload)
	resp, err := http.Post(OllamaBase+"/api/embed", "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var result EmbedResp
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}
	if len(result.Embeddings) == 0 {
		return nil, fmt.Errorf("no embedding returned")
	}
	return result.Embeddings[0], nil
}

func retrieveContext(query string) string {
	if strings.TrimSpace(query) == "" {
		return ""
	}
	vec, err := embedQuery(query)
	if err != nil {
		return "" // Qdrant/embed model not available — fail silently, chat still works
	}

	searchPayload := map[string]interface{}{
		"vector":       vec,
		"limit":        TopK,
		"with_payload": true,
	}
	body, _ := json.Marshal(searchPayload)
	resp, err := http.Post(QdrantBase+"/collections/"+Collection+"/points/search", "application/json", bytes.NewReader(body))
	if err != nil {
		return ""
	}
	defer resp.Body.Close()

	var result struct {
		Result []struct {
			Score   float64                `json:"score"`
			Payload map[string]interface{} `json:"payload"`
		} `json:"result"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return ""
	}

	var sb strings.Builder
	for _, r := range result.Result {
		if r.Score < 0.5 { // relevance threshold
			continue
		}
		title, _ := r.Payload["title"].(string)
		text, _ := r.Payload["text"].(string)
		source, _ := r.Payload["source"].(string)
		fmt.Fprintf(&sb, "[%s] %s\nSource: %s\n\n", title, text, source)
	}
	return sb.String()
}

// ── MCP Tool Integration ──────────────────────────────────────────────────────

func tryMCPTool(msg string) string {
	lower := strings.ToLower(msg)
	if strings.Contains(lower, "time") || strings.Contains(lower, "date") {
		return callMCPTool("get_time", nil)
	}
	if strings.Contains(lower, "system") || strings.Contains(lower, "hostname") {
		return callMCPTool("system_info", nil)
	}
	return ""
}

func callMCPTool(name string, args map[string]interface{}) string {
	payload := map[string]interface{}{"name": name, "arguments": args}
	body, _ := json.Marshal(payload)
	resp, err := http.Post("http://localhost:"+MCPPort+"/tools/call", "application/json", bytes.NewReader(body))
	if err != nil {
		return ""
	}
	defer resp.Body.Close()
	var result map[string]interface{}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return ""
	}
	if content, ok := result["content"].([]interface{}); ok && len(content) > 0 {
		if item, ok := content[0].(map[string]interface{}); ok {
			if text, ok := item["text"].(string); ok {
				return text
			}
		}
	}
	return ""
}

// ── MCP Server ────────────────────────────────────────────────────────────────

func startMCPServer() {
	mux := http.NewServeMux()

	mux.HandleFunc("/tools/list", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Access-Control-Allow-Origin", "*")
		json.NewEncoder(w).Encode(map[string]interface{}{
			"tools": []map[string]interface{}{
				{"name": "get_time", "description": "Returns current local date and time"},
				{"name": "system_info", "description": "Returns system hostname and platform info"},
				{"name": "math_calc", "description": "Evaluates a math expression"},
			},
		})
	})

	mux.HandleFunc("/tools/call", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Access-Control-Allow-Origin", "*")
		var req MCPToolCall
		json.NewDecoder(r.Body).Decode(&req)

		var result string
		switch req.Name {
		case "get_time":
			result = "Current time: " + time.Now().Format("Monday, January 2, 2006 at 3:04:05 PM MST")
		case "system_info":
			hostname, _ := os.Hostname()
			result = fmt.Sprintf("Hostname: %s | Backend port: %s", hostname, BackendPort)
		case "math_calc":
			expr, _ := req.Arguments["expression"].(string)
			result = "Expression: " + expr + " (use a full math lib for evaluation)"
		default:
			result = "Unknown tool: " + req.Name
		}

		json.NewEncoder(w).Encode(map[string]interface{}{
			"content": []map[string]interface{}{{"type": "text", "text": result}},
		})
	})

	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
	})

	log.Println("🔧 MCP server on :" + MCPPort)
	http.ListenAndServe(":"+MCPPort, mux)
}

// ── Router ────────────────────────────────────────────────────────────────────

func newRouter() http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("/api/chat", handleChat)
	mux.HandleFunc("/api/models", handleModels)
	mux.HandleFunc("/api/health", handleHealth)
	mux.HandleFunc("/api/session/", func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodGet:
			handleGetSession(w, r)
		case http.MethodDelete:
			handleDeleteSession(w, r)
		default:
			http.Error(w, "method not allowed", 405)
		}
	})

	// Serve frontend/index.html for everything else
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "frontend/index.html")
	})

	return withCORS(mux)
}

// ── Main ──────────────────────────────────────────────────────────────────────

func main() {
	go startMCPServer()
	time.Sleep(100 * time.Millisecond)

	srv := &http.Server{
		Addr:         ":" + BackendPort,
		Handler:      newRouter(),
		ReadTimeout:  30 * time.Second,
		WriteTimeout: 120 * time.Second,
	}

	log.Println("🚀 LocalAI on http://localhost:" + BackendPort)
	log.Println("📦 Ollama:", OllamaBase)
	log.Println("🤖 Model:", defaultModel)

	if err := srv.ListenAndServe(); err != nil {
		log.Fatal(err)
	}
}
