#!/usr/bin/env bash
# ==============================================================================
# scripts/import_model.sh
# パソコン版 Google ドライブ (G:) を自動マウントし、最新の .gguf を取り込んで
# ローカル Ollama モデルとして登録するスクリプト
# ==============================================================================
set -euo pipefail

# --- 設定（環境変数で上書き可能） ---
DRIVE_LETTER="${DRIVE_LETTER:-G}"
MOUNT_POINT="${MOUNT_POINT:-/mnt/g}"
DRIVE_MODEL_DIR="${DRIVE_MODEL_DIR:-${MOUNT_POINT}/マイドライブ/05_FineTuning実機検証}"
LOCAL_MODEL_DIR="${LOCAL_MODEL_DIR:-./models}"
OLLAMA_MODEL_NAME="${OLLAMA_MODEL_NAME:-my-local-slm}"
MODELFILE_PATH="${MODELFILE_PATH:-./Modelfile}"

echo "=== [1/4] Google Drive (${DRIVE_LETTER}:) マウント確認 ==="
if ! mountpoint -q "${MOUNT_POINT}"; then
  echo "マウントされていないため ${MOUNT_POINT} へ自動マウントします..."
  sudo mkdir -p "${MOUNT_POINT}"
  sudo mount -t drvfs "${DRIVE_LETTER}:" "${MOUNT_POINT}"
fi

if [[ ! -d "${DRIVE_MODEL_DIR}" ]]; then
  echo "エラー: 指定フォルダが見つかりません: ${DRIVE_MODEL_DIR}" >&2
  echo "ヒント: DRIVE_MODEL_DIR="/mnt/g/マイドライブ/<実際のフォルダ名>" bash scripts/import_model.sh" >&2
  exit 1
fi

echo "=== [2/4] 最新の .gguf ファイルを検索 ==="
LATEST_GGUF="$(ls -t "${DRIVE_MODEL_DIR}"/*.gguf 2>/dev/null | head -n 1 || true)"
if [[ -z "${LATEST_GGUF}" ]]; then
  echo "エラー: ${DRIVE_MODEL_DIR} 内に .gguf ファイルが見つかりません。" >&2
  exit 1
fi

GGUF_BASENAME="$(basename "${LATEST_GGUF}")"
mkdir -p "${LOCAL_MODEL_DIR}"
LOCAL_GGUF="${LOCAL_MODEL_DIR}/${GGUF_BASENAME}"

echo "検出: ${LATEST_GGUF}"
if [[ -f "${LOCAL_GGUF}" ]] && [[ "$(stat -c%s "${LATEST_GGUF}")" == "$(stat -c%s "${LOCAL_GGUF}")" ]]; then
  echo "同一サイズのファイルが既に存在するためコピーをスキップします: ${LOCAL_GGUF}"
else
  echo "WSL2 ローカル領域へコピー中: ${LOCAL_GGUF}"
  cp -f "${LATEST_GGUF}" "${LOCAL_GGUF}"
fi

echo "=== [3/4] Modelfile の準備 ==="
TMP_MODELFILE="$(mktemp)"
trap 'rm -f "${TMP_MODELFILE}"' EXIT

if [[ -f "${MODELFILE_PATH}" ]]; then
  # 既存の Modelfile があれば FROM 行のみ最新ファイルへ差し替え
  sed "s|^FROM .*|FROM ${LOCAL_GGUF}|" "${MODELFILE_PATH}" > "${TMP_MODELFILE}"
else
  cat <<EOF > "${TMP_MODELFILE}"
FROM ${LOCAL_GGUF}
PARAMETER temperature 0.2
PARAMETER num_ctx 4096
EOF
fi

echo "=== [4/4] Ollama へモデル登録 (${OLLAMA_MODEL_NAME}) ==="
if ! command -v ollama >/dev/null 2>&1; then
  echo "エラー: ollama コマンドが見つかりません。先に Ollama を導入してください。" >&2
  exit 1
fi

ollama create "${OLLAMA_MODEL_NAME}" -f "${TMP_MODELFILE}"
echo "✅ 登録完了しました。現在のモデル一覧:"
ollama list
