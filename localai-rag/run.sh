#!/bin/bash
# ════════════════════════════════════════════════════════════════════════════
# LocalAI + RAG — full autonomous stack
# Starts: Qdrant (vector DB) → Ollama → ingestion agent → chat backend
# ════════════════════════════════════════════════════════════════════════════
set -e

cd "$(dirname "$0")"

GREEN='\033[0;32m'; BLUE='\033[0;34m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'

cleanup() {
  echo -e "\n${YELLOW}Shutting down...${NC}"
  kill "$INGEST_PID" "$BACKEND_PID" 2>/dev/null || true
  exit 0
}
trap cleanup SIGINT SIGTERM

echo -e "${BLUE}🚀 Starting LocalAI + autonomous RAG${NC}\n"

# ── 1. Qdrant (vector DB) via Docker ─────────────────────────────────────────
if ! docker ps --format '{{.Names}}' | grep -q '^qdrant$'; then
  if docker ps -a --format '{{.Names}}' | grep -q '^qdrant$'; then
    echo "  Starting existing Qdrant container..."
    docker start qdrant > /dev/null
  else
    echo "  Creating Qdrant container..."
    mkdir -p ./data/qdrant_storage
    docker run -d --name qdrant \
      -p 6333:6333 -p 6334:6334 \
      -v "$(pwd)/data/qdrant_storage:/qdrant/storage" \
      qdrant/qdrant > /dev/null
  fi
  sleep 3
fi
if curl -sf http://localhost:6333/healthz > /dev/null 2>&1 || curl -sf http://localhost:6333/ > /dev/null 2>&1; then
  echo -e "  ${GREEN}✅ Qdrant running on :6333${NC}"
else
  echo -e "  ${RED}❌ Qdrant failed to start. Is Docker running?${NC}"
  exit 1
fi

# ── 2. Ollama ──────────────────────────────────────────────────────────────
if ! pgrep -x "ollama" > /dev/null 2>&1; then
  echo "  Starting Ollama..."
  ollama serve > /tmp/ollama.log 2>&1 &
  sleep 3
fi
if curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; then
  echo -e "  ${GREEN}✅ Ollama running on :11434${NC}"
else
  echo -e "  ${RED}❌ Ollama not responding${NC}"; exit 1
fi

# ── 3. Ensure embedding model is pulled ──────────────────────────────────────
if ! ollama list | grep -q "nomic-embed-text"; then
  echo "  Pulling embedding model (nomic-embed-text)..."
  ollama pull nomic-embed-text
fi
echo -e "  ${GREEN}✅ Embedding model ready${NC}"

# ── 4. Ensure chat model is pulled ───────────────────────────────────────────
MODEL="${OLLAMA_MODEL:-llama3.2}"
if ! ollama list | grep -q "$MODEL"; then
  echo "  Pulling chat model ($MODEL)..."
  ollama pull "$MODEL"
fi
export OLLAMA_MODEL="$MODEL"
echo -e "  ${GREEN}✅ Chat model: $MODEL${NC}\n"

# ── 5. Build binaries ─────────────────────────────────────────────────────────
echo "  Building..."
go build -o ./localai-server . 2>&1
cd ingestion && go build -o ../ingestion-agent . 2>&1 && cd ..
echo -e "  ${GREEN}✅ Build OK${NC}\n"

# ── 6. Start ingestion agent (background, runs on schedule) ─────────────────
export INGEST_INTERVAL="${INGEST_INTERVAL:-1h}"
./ingestion-agent > /tmp/ingestion.log 2>&1 &
INGEST_PID=$!
echo -e "  ${GREEN}✅ Ingestion agent running${NC} (interval: $INGEST_INTERVAL, log: /tmp/ingestion.log)"

# ── 7. Start chat backend ─────────────────────────────────────────────────────
./localai-server &
BACKEND_PID=$!
sleep 1
echo -e "  ${GREEN}✅ Chat backend running${NC}\n"

echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo "  🌐 UI:         http://localhost:8080"
echo "  🗄  Qdrant:     http://localhost:6333/dashboard"
echo "  🔧 MCP:        http://localhost:8090/tools/list"
echo "  🦙 Ollama:     http://localhost:11434"
echo "  📰 Ingestion:  tail -f /tmp/ingestion.log"
echo ""
echo "  Press Ctrl+C to stop everything"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

command -v xdg-open &>/dev/null && (sleep 1 && xdg-open "http://localhost:8080" &>/dev/null &)

wait "$BACKEND_PID"
