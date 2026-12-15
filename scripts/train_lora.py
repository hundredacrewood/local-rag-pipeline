import argparse
import os
from datetime import datetime


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab疎通確認用の最小テストスクリプト")
    parser.add_argument("--output-dir", default="outputs", help="出力先ディレクトリ")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    dummy_gguf = os.path.join(args.output_dir, "smoke_test_dummy.gguf")

    with open(dummy_gguf, "w", encoding="utf-8") as f:
        f.write(f"Colab smoke test passed at {datetime.now().isoformat()}\n")

    print(f"✅ テスト用ダミー出力を作成しました: {dummy_gguf}")


if __name__ == "__main__":
    main()
