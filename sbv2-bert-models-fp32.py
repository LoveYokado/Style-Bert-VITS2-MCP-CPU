#!/usr/bin/env python3
# bert_models.py の BERT 読み込みを float32 に固定する当てもの (2026-12-08)
#
# 背景: JP BERT (deberta-v2-large-japanese-char-wwm) の config.json が
# "torch_dtype": "float16" を宣言しているため、CPU でも BERT が Half で
# 読まれ、float32 の TTS モデルと衝突する
# (RuntimeError: Input type (c10::Half) and bias type (float))。
# このリポジトリは CPU 専用なので、load_model の from_pretrained に
# torch_dtype=torch.float32 を明示して上書きする。
#
# 使い方: Style-Bert-VITS2 ツリーのルートで
#   python3 sbv2-bert-models-fp32-fix-2026-12-08.py
# 対象: style_bert_vits2/nlp/bert_models.py
# (二度当てても何もしない)。適用後に構文検証する。

import ast
import re
import sys
from pathlib import Path

TARGET = Path("style_bert_vits2/nlp/bert_models.py")

# (置換前, 置換後) — load_model 内の2つの from_pretrained 呼び出し
PATCHES = [
    (
        """            DebertaV2Model.from_pretrained(
                pretrained_model_name_or_path,
                device_map=device_map,
                cache_dir=cache_dir,
                revision=revision,
            ),""",
        """            DebertaV2Model.from_pretrained(
                pretrained_model_name_or_path,
                device_map=device_map,
                cache_dir=cache_dir,
                revision=revision,
                torch_dtype=torch.float32,
            ),""",
    ),
    (
        """        __loaded_models[language] = AutoModelForMaskedLM.from_pretrained(
            pretrained_model_name_or_path,
            device_map=device_map,
            cache_dir=cache_dir,
            revision=revision,
        )""",
        """        __loaded_models[language] = AutoModelForMaskedLM.from_pretrained(
            pretrained_model_name_or_path,
            device_map=device_map,
            cache_dir=cache_dir,
            revision=revision,
            torch_dtype=torch.float32,
        )""",
    ),
]


def main() -> int:
    if not TARGET.exists():
        print(f"対象が見つかりません: {TARGET} (ツリーのルートで実行してください)")
        return 1

    src = TARGET.read_text(encoding="utf-8")

    changed = 0

    # モジュールレベルの `import torch` を正しい位置に置く。
    # `from __future__ import ...` より後でなければならないので、
    # ファイル先頭の前文 (docstring・空行・コメント・import 文) の中で
    # 正規化する: 既存の import torch を前文から一旦除き、__future__ 行の
    # 直後 (無ければ前文の末尾) に入れ直す。誤った位置にある場合も直る。
    # ※対象ファイルが構文エラー状態でも直せるよう、文字列走査で処理する。
    lines = src.splitlines(keepends=True)
    preamble_end = 0
    in_docstring = False
    for i, line in enumerate(lines):
        s = line.strip()
        if in_docstring:
            preamble_end = i + 1
            if '"""' in s or "'''" in s:
                in_docstring = False
            continue
        if s.startswith('"""') or s.startswith("'''"):
            preamble_end = i + 1
            if s.count(s[:3]) < 2:
                in_docstring = True
            continue
        if (
            s == ""
            or s.startswith("#")
            or s.startswith("import ")
            or s.startswith("from ")
        ):
            preamble_end = i + 1
            continue
        break

    preamble = lines[:preamble_end]
    rest = lines[preamble_end:]
    new_preamble = [ln for ln in preamble if ln.strip() != "import torch"]
    future_idx = [
        i for i, ln in enumerate(new_preamble) if ln.startswith("from __future__ import")
    ]
    insert_at = future_idx[-1] + 1 if future_idx else len(new_preamble)
    new_preamble.insert(insert_at, "import torch\n")
    if new_preamble != preamble:
        src = "".join(new_preamble + rest)
        changed += 1
    for old, new in PATCHES:
        if new in src:
            continue  # 適用済み
        if old in src:
            src = src.replace(old, new, 1)
            changed += 1

    if changed == 0:
        print("変更なし (適用済みか、対象ブロックが見つかりません)")
        return 0

    ast.parse(src)  # 構文検証 (落ちたら例外で止まる)
    TARGET.write_text(src, encoding="utf-8")
    print(f"適用しました: {changed} 件の変更 (import torch の追加 / torch_dtype 指定)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

