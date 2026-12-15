#!/usr/bin/env bash
# ==============================================================================
# scripts/verify.sh
# ローカル環境（GitHub / Google Drive / uv / Ollama）の疎通と動作を一括検証し、
# 結果を logs/latest_report.md へ自動出力するスクリプト
# ==============================================================================
set -uo pipefail

REPORT_DIR="./logs"
REPORT_FILE="${REPORT_DIR}/latest_report.md"
MOUNT_POINT="${MOUNT_POINT:-/mnt/g}"
OLLAMA_MODEL_NAME="${OLLAMA_MODEL_NAME:-}"

mkdir -p "${REPORT_DIR}"

run_check() {
  local title="$1"
  shift
  echo "### ${title}"
  echo '```text'
  if "$@" 2>&1; then
    echo "[STATUS: OK]"
  else
    echo "[STATUS: WARN/FAIL]"
  fi
  echo '```'
  echo ""
}

{
  echo "# 環境・動作検証レポート"
  echo ""
  echo "- 実行日時: $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "- ホスト / 作業ディレクトリ: $(hostname) / $(pwd)"
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "- Git ブランチ / コミット: $(git branch --show-current) ($(git rev-parse --short HEAD 2>/dev/null || echo 'no-commit'))"
  fi
  echo ""

  run_check "1. GitHub CLI 認証状態 (gh auth status)" gh auth status
  run_check "2. Google Drive マウント状態 (${MOUNT_POINT}/マイドライブ)" bash -lc "mountpoint -q '${MOUNT_POINT}' && ls -ld '${MOUNT_POINT}/マイドライブ'"
  run_check "3. Python / uv バージョン" bash -lc "uv --version && python3 --version"
  run_check "4. Ollama モデル一覧" ollama list

  if [[ -n "${OLLAMA_MODEL_NAME}" ]]; then
    run_check "5. Ollama モデル疎通テスト (${OLLAMA_MODEL_NAME})"       ollama run "${OLLAMA_MODEL_NAME}" "一言で自己紹介してください。"
  fi

  if [[ -d "tests" ]] && command -v uv >/dev/null 2>&1; then
    run_check "6. 自動テスト (uv run pytest)" uv run pytest -q
  fi
} | tee "${REPORT_FILE}"

echo ""
echo "✅ 検証レポートを保存しました: ${REPORT_FILE}"
