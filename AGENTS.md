# AGENTS.md — Antigravity IDE（WSL2 / Ubuntu）常設ルール

## 1. プロジェクト運用方針（コピペ最小化プロトコル）
- **唯一の正本（SSOT）**: コード・指示書・軽量データ（`data/train.jsonl` 等）は GitHub で管理する。
- **大容量成果物の保管**: `.gguf`・`lora_adapter/` などの大容量バイナリは Git にコミットせず、Google Drive（Windows `G:` ドライブ → WSL2 `/mnt/g/マイドライブ`）経由で受け渡す。
- **指示駆動**: 実装・修正前に必ず `docs/SPEC.md` と `docs/TASKS.md`（存在する場合）を確認し、完了後は `bash scripts/verify.sh` を実行して `logs/latest_report.md` を更新する。

## 2. 開発・実行環境
- OS / シェル: Windows 11 上の WSL2（Ubuntu / Bash）
- Python 環境管理: `uv`（`pip` のグローバルインストールは避け、`uv run` / `.venv` を使う）
- ローカル推論基盤: `Ollama`
- GitHub 操作: `gh` CLI および HTTPS 認証（パスワード入力不要）
- Google Drive 連携: `/mnt/g/マイドライブ`（未マウント時は `scripts/import_model.sh` が自動マウント）

## 3. 禁止事項・注意事項
1. **Google Drive（`/mnt/g/...`）内に `.git`・`.venv`・`node_modules` を作成しない**（同期競合・低速化の原因になるため、開発作業は必ず WSL2 ネイティブ領域 `~/projects/...` で行う）。
2. **シェルスクリプトは必ず LF 改行コードで保存する**（`.gitattributes` に準拠）。
3. **大容量モデルファイル（`*.gguf`, `*.safetensors`, `*.bin`）を `git add` しない**（`.gitignore` にも登録すること）。
4. エラー発生時はユーザーに手動コピペを求めず、エージェント自身がログを読み取り修正・再検証まで完結させる。

## 4. 標準コマンド
- モデル取り込み＆Ollama登録: `bash scripts/import_model.sh`
- 環境・連携・動作の一括検証: `bash scripts/verify.sh`
- 変更の反映: `git status` 確認後、意味のある単位で `git commit` & `git push`
