# Fine-Tuning 用データセット作成ガイド（Google スプレッドシート連携）

## 1. スプレッドシートの列構成

- id（任意）: 管理用の連番やメモ（JSONL 出力には含まれません）
- category（任意）: 分類タグ（フィルタ整理用）
- enabled（任意）: TRUE（または空欄）で有効、FALSE で学習対象から除外
- system（任意）: システムプロンプト（空欄の場合は省略）
- user（必須）: ユーザーからの質問・指示
- assistant（必須）: モデルに学習させたい理想の回答

## 2. 変換コマンド

A. Google スプレッドシートから直接変換（推奨）
スプレッドシートの右上「共有」→ アクセス権を「リンクを知っている全員（閲覧者）」にし、URL をそのまま渡します。

    uv run python scripts/build_dataset.py --source "https://docs.google.com/spreadsheets/d/<スプレッドシートID>/edit?usp=sharing"

B. ダウンロードした CSV から変換（非公開シートの場合）
スプレッドシートを「ファイル → ダウンロード → カンマ区切り形式（.csv）」で保存し、パスを指定します。

    uv run python scripts/build_dataset.py --source "/mnt/c/Users/matsu/Downloads/<ファイル名>.csv"
