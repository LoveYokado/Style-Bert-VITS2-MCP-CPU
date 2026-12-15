#!/usr/bin/env python3
# SBV2 CPU サーバ (server_editor.py) 用の最小合成クライアント (2026-12-08)
#
# 使い方:
#   python3 sbv2-cpu-synth-client-2026-12-08.py "テストです。"
#   python3 sbv2-cpu-synth-client-2026-12-08.py "こんにちは" --out hello.wav
#   python3 sbv2-cpu-synth-client-2026-12-08.py "本文" --url http://192.168.x.x:5051
#
# 既定値は環境変数でも差し替えられる (優先順位: 引数 > 環境変数 > 既定値)。
#   SBV2_URL / SBV2_MODEL / SBV2_MODEL_FILE / SBV2_STYLE / SBV2_TIMEOUT
#
# 終了時に合成にかかった秒数とファイルサイズを表示する (CPU 時間の計測用)。

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


class ApiError(Exception):
    pass


def post_json(url: str, payload: dict, timeout: float) -> bytes:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        # HTTPError は応答オブジェクトでもあるので、ボディ (サーバ側の
        # エラー詳細) を読んでから整形して投げ直す
        body = e.read().decode("utf-8", errors="replace")
        raise ApiError(f"HTTP {e.code} {e.reason} ({url})\n{body[:1000]}") from e
    except urllib.error.URLError as e:
        raise ApiError(f"接続エラー ({url}): {e.reason}") from e


def main() -> int:
    ap = argparse.ArgumentParser(description="SBV2 editor API 合成クライアント")
    ap.add_argument("text", help="合成するテキスト")
    ap.add_argument(
        "--url",
        default=os.environ.get("SBV2_URL", "http://localhost:5051"),
        help="サーバのベースURL",
    )
    ap.add_argument(
        "--model", default=os.environ.get("SBV2_MODEL", "downer"), help="モデル名"
    )
    ap.add_argument(
        "--model-file",
        default=os.environ.get(
            "SBV2_MODEL_FILE", "model_assets/downer/downer_e100_s7000.safetensors"
        ),
        help="モデルファイルのパス (サーバ側の相対パス)",
    )
    ap.add_argument(
        "--style", default=os.environ.get("SBV2_STYLE", "neutral"), help="スタイル名"
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=float(os.environ.get("SBV2_TIMEOUT", "300")),
        help="各リクエストのタイムアウト秒 (CPU 合成は遅いので既定 300)",
    )
    ap.add_argument("--out", default="/tmp/test_sbv2.wav", help="出力 wav パス")
    args = ap.parse_args()

    base = args.url.rstrip("/")

    try:
        t0 = time.perf_counter()
        g2p_raw = post_json(f"{base}/api/g2p", {"text": args.text}, args.timeout)
        try:
            mora_tone_list = json.loads(g2p_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            snippet = repr(g2p_raw[:200])
            raise ApiError(f"g2p の応答が JSON ではありません: {e}\n{snippet}") from e
        t1 = time.perf_counter()

        wav = post_json(
            f"{base}/api/synthesis",
            {
                "model": args.model,
                "modelFile": args.model_file,
                "text": args.text,
                "moraToneList": mora_tone_list,
                "style": args.style,
            },
            args.timeout,
        )
        t2 = time.perf_counter()
    except ApiError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1

    if not wav.startswith(b"RIFF"):
        print(f"エラー: wav ではない応答が返りました: {wav[:200]!r}", file=sys.stderr)
        return 1

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(wav)

    print(f"g2p: {t1 - t0:.2f}s / 合成: {t2 - t1:.2f}s / 合計: {t2 - t0:.2f}s")
    print(f"出力: {args.out} ({len(wav)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
