import argparse
import csv
import io
import json
import re
import urllib.request
from pathlib import Path


def to_csv_export_url(url: str) -> str:
    """Google スプレッドシートの通常URLをCSVエクスポートURLへ変換する"""
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url)
    if not match:
        return url
    sheet_id = match.group(1)
    gid_match = re.search(r"[?&#]gid=([0-9]+)", url)
    gid_param = f"&gid={gid_match.group(1)}" if gid_match else ""
    return f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv{gid_param}"


def load_csv_text(source: str) -> str:
    if source.startswith(("http://", "https://")):
        export_url = to_csv_export_url(source)
        print(f"🌐 Google スプレッドシートから取得中: {export_url}")
        req = urllib.request.Request(
            export_url,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            content_type = resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8-sig")
            if "text/html" in content_type and "<!DOCTYPE html" in raw[:200]:
                raise RuntimeError(
                    "HTMLが返されました。スプレッドシートの共有設定が「リンクを知っている全員（閲覧者）」になっているか確認してください。"
                )
            return raw
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"CSVファイルが見つかりません: {path}")
    print(f"📄 ローカルCSVから読み込み中: {path}")
    return path.read_text(encoding="utf-8-sig")


def is_enabled(val: str | None) -> bool:
    if val is None or val.strip() == "":
        return True
    return val.strip().lower() not in {"false", "0", "no", "off", "無効"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Google スプレッドシートURLまたはCSVから data/train.jsonl を生成・検証する"
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Google スプレッドシートのURL または ローカルCSVのパス",
    )
    parser.add_argument(
        "--output",
        default="data/train.jsonl",
        help="出力先 JSONL パス（既定: data/train.jsonl）",
    )
    parser.add_argument(
        "--default-system",
        default="",
        help="system列が空のときに補完するデフォルトのシステムプロンプト",
    )
    args = parser.parse_args()

    csv_text = load_csv_text(args.source)
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        raise ValueError("CSVのヘッダー行を読み取れませんでした。")

    required_cols = {"user", "assistant"}
    missing = required_cols - set(reader.fieldnames)
    if missing:
        raise ValueError(f"必須列が不足しています: {sorted(missing)} (検出された列: {reader.fieldnames})")

    records = []
    seen_pairs = set()
    skipped_disabled = 0
    skipped_empty = 0
    duplicate_count = 0

    for row_num, row in enumerate(reader, start=2):
        if not is_enabled(row.get("enabled")):
            skipped_disabled += 1
            continue

        user_text = (row.get("user") or "").strip()
        assistant_text = (row.get("assistant") or "").strip()
        system_text = (row.get("system") or args.default_system or "").strip()

        if not user_text or not assistant_text:
            print(f"⚠️ 行 {row_num}: user または assistant が空のためスキップしました。")
            skipped_empty += 1
            continue

        pair_key = (user_text, assistant_text)
        if pair_key in seen_pairs:
            print(f"⚠️ 行 {row_num}: 重複データのためスキップしました。")
            duplicate_count += 1
            continue
        seen_pairs.add(pair_key)

        messages = []
        if system_text:
            messages.append({"role": "system", "content": system_text})
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": assistant_text})
        records.append({"messages": messages})

    if not records:
        raise RuntimeError("有効な学習データが 0 件でした。CSVの内容を確認してください。")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 書き出した JSONL を全行パースして構文検証
    total_chars = 0
    with out_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            parsed = json.loads(line)
            total_chars += sum(len(m["content"]) for m in parsed["messages"])

    avg_chars = total_chars / len(records)
    print("")
    print("✅ JSONL 変換・構文検証が完了しました:")
    print(f"   - 出力ファイル: {out_path}")
    print(f"   - 有効件数    : {len(records)} 件 (平均 {avg_chars:.1f} 文字/件)")
    print(f"   - スキップ    : 無効フラグ={skipped_disabled} 件, 空欄={skipped_empty} 件, 重複={duplicate_count} 件")


if __name__ == "__main__":
    main()
