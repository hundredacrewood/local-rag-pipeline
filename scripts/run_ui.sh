#!/usr/bin/env bash
set -euo pipefail

if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "⚠️ Ollama サーバーが起動していないようです。別ターミナルで 'ollama serve' を確認してください。"
fi

echo "🚀 Streamlit を起動します。Windows のブラウザで以下を開いてください:"
echo "   http://localhost:8501"
echo ""

exec uv run streamlit run src/chat_app.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --server.headless true
