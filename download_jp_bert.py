#!/usr/bin/env python3
# JP BERT だけをダウンロードする小さなスクリプト (2026-12-08)
#
# initialize.py は BERT 以外にも SLM や学習済みモデル一式を落とすため、
# CPU 合成サーバの初回セットアップには重い。このスクリプトは
# bert/bert_models.json を読んで、日本語 BERT のエントリだけを
# initialize.py の download_bert_models() と同じ手順で落とす。
# 既にあるファイルは飛ばす。
#
# 使い方 (ツリーのルートで):
#   python3 download_jp_bert.py
# コンテナ経由 (bert/ が volume マウントされている前提):
#   docker compose exec sbv2-cpu python download_jp_bert.py
# 依存: huggingface_hub のみ (transformers と一緒に入っている)。

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> int:
    ap = argparse.ArgumentParser(description="JP BERT ダウンローダ")
    ap.add_argument(
        "--key",
        default=None,
        help="bert_models.json のキー (既定: 'japanese' を含むキーを自動選択)",
    )
    ap.add_argument("--bert-dir", default="bert", help="bert フォルダのパス")
    args = ap.parse_args()

    bert_dir = Path(args.bert_dir)
    index_path = bert_dir / "bert_models.json"
    if not index_path.exists():
        print(f"見つかりません: {index_path} (ツリーのルートで実行してください)")
        return 1

    models = json.loads(index_path.read_text(encoding="utf-8"))

    key = args.key
    if key is None:
        candidates = [k for k in models if "japanese" in k.lower()]
        if len(candidates) != 1:
            print(f"JP キーを自動選択できませんでした: {candidates}")
            print(f"--key で指定してください。候補: {list(models)}")
            return 1
        key = candidates[0]

    if key not in models:
        print(f"キーがありません: {key} (候補: {list(models)})")
        return 1

    entry = models[key]
    local_path = bert_dir / key
    local_path.mkdir(parents=True, exist_ok=True)

    downloaded, skipped = 0, 0
    for file in entry["files"]:
        dest = local_path / file
        if dest.exists():
            print(f"skip (既存): {key}/{file}")
            skipped += 1
            continue
        print(f"download: {key}/{file} from {entry['repo_id']}")
        hf_hub_download(entry["repo_id"], file, local_dir=local_path)
        downloaded += 1

    print(f"完了: {downloaded} 件ダウンロード / {skipped} 件スキップ -> {local_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

