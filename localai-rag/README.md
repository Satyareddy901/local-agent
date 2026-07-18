# LocalAI + Autonomous RAG

Your chat model now **feeds itself** — a background agent pulls news, RSS, websites, and PDFs on a schedule, embeds them, and stores them in a local vector database. Every chat message automatically searches that knowledge base before answering.

---

## How it stays current — no manual training

```
Every N hours (default 1h)
   │
   ├─ Pull RSS feeds (BBC, TechCrunch, Verge, Ars Technica, Reuters...)
   ├─ Scrape watched websites
   ├─ Pick up new PDFs dropped in data/pdfs/
   │
   ▼
Chunk text → embed with Ollama (nomic-embed-text) → store in Qdrant
   │
   ▼
You ask a question
   │
   ▼
Backend embeds your question → searches Qdrant for the closest chunks
   → injects them as context → Ollama answers using fresh info
```

This is **RAG (Retrieval-Augmented Generation)** — the model's weights never change, but its *effective* knowledge updates continuously. This is faster, cheaper, and more reliable than retraining the model itself, and it's how most "AI with live knowledge" products actually work.

---

## Setup

### Prerequisites
- Everything from the base LocalAI setup (Go, Ollama, NVIDIA drivers)
- **Docker** (for Qdrant): `sudo apt install docker.io && sudo usermod -aG docker $USER` (then log out/in)

### Run
```bash
chmod +x run.sh scripts/convert_pdfs.sh
./run.sh
```

This single command:
1. Starts Qdrant in Docker (persists to `./data/qdrant_storage`)
2. Starts Ollama
3. Pulls `nomic-embed-text` (the embedding model) if missing
4. Pulls your chat model if missing
5. Builds and starts the **ingestion agent** (runs immediately, then every hour)
6. Builds and starts the **chat backend** with RAG wired in

Open **http://localhost:8080** and ask: *"What's in the news today?"*

---

## Adding your own sources

### RSS feeds
Edit `ingestion/main.go`:
```go
var rssFeeds = []string{
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://your-favorite-feed.com/rss",   // add yours
}
```

### Websites to re-scrape
```go
var watchedURLs = []string{
    "https://example.com/blog",
}
```

### PDFs
1. Drop PDF files into `data/pdfs/`
2. Run `./scripts/convert_pdfs.sh` (converts PDF → text)
3. The ingestion agent picks up new `.txt` files automatically

### News APIs (optional upgrade)
For broader news coverage, sign up for a free key at [NewsAPI.org](https://newsapi.org) or use [GDELT](https://www.gdeltproject.org/) (no key needed) and add a fetcher function in `ingestion/main.go` following the same pattern as `ingestRSSFeeds()`.

After editing, rebuild:
```bash
cd ingestion && go build -o ../ingestion-agent . && cd ..
# restart run.sh
```

---

## Tuning

| Setting | Where | Default | Effect |
|---|---|---|---|
| Polling interval | `INGEST_INTERVAL` env var | `1h` | How often new data is pulled |
| Chunk size | `ChunkSize` in `ingestion/main.go` | 800 chars | Smaller = more precise retrieval, more storage |
| Relevance threshold | `retrieveContext()` in `main.go` | 0.5 | Higher = stricter match, fewer false positives |
| Chunks per answer | `TopK` in `main.go` | 4 | More context = better answers but slower |

```bash
INGEST_INTERVAL=15m ./run.sh   # poll every 15 minutes for fast-moving news
```

---

## Checking it's working

```bash
# See ingestion activity
tail -f /tmp/ingestion.log

# Check what's stored in Qdrant
curl http://localhost:6333/collections/knowledge_base

# Qdrant's built-in dashboard
open http://localhost:6333/dashboard
```

If `ragContext` comes back empty in chat, the UI will skip the "📚 Searching knowledge base..." badge — that's normal until the first ingestion cycle completes (check the log).

---

## Architecture recap

| Component | Port | Role |
|---|---|---|
| Chat UI | 8080 | Your browser interface |
| Go chat backend | 8080 | Streams Ollama responses, queries Qdrant for RAG |
| MCP server | 8090 | Tool calls (time, system info, etc.) |
| Ollama | 11434 | Runs the LLM and the embedding model on your GPU |
| Qdrant | 6333 | Vector database — stores embedded news/docs |
| Ingestion agent | — (background) | Pulls sources, embeds, stores — runs on schedule |

---

## Going further: actual fine-tuning

RAG keeps knowledge fresh without touching the model. If you later want the model's *style* or *deep domain knowledge* to change (not just facts it can look up), that's fine-tuning — a separate, heavier process requiring:
- A dataset of (prompt, ideal response) pairs
- A GPU with enough VRAM to hold gradients (roughly 2-3x the model's inference VRAM)
- Tools like `unsloth` or `axolotl` for LoRA fine-tuning (the practical approach on a single GPU)

Worth doing only if RAG genuinely can't get you what you need — for daily news and updates, RAG is the right tool and what you have running now.
