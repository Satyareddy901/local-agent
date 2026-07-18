#!/bin/bash
# Converts every PDF in ./data/pdfs/ to a .txt file the ingestion agent can read.
# Requires: pdftotext (poppler-utils) — install with: sudo apt install poppler-utils

DIR="$(dirname "$0")/data/pdfs"

if ! command -v pdftotext &> /dev/null; then
  echo "Installing poppler-utils (provides pdftotext)..."
  sudo apt-get update -qq && sudo apt-get install -y poppler-utils
fi

count=0
for pdf in "$DIR"/*.pdf; do
  [ -e "$pdf" ] || continue
  txt="${pdf%.pdf}.txt"
  if [ ! -f "$txt" ]; then
    pdftotext -layout "$pdf" "$txt"
    echo "  Converted: $(basename "$pdf")"
    count=$((count+1))
  fi
done

echo "Done. $count new PDF(s) converted to text."
echo "They'll be picked up on the next ingestion cycle (or restart the ingestion agent)."
