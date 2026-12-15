# SBV2 CPU 版 (server_editor.py) 用 MCP サーバ — FastMCP 版
#
# モデル登録 (優先順):
#   1. SBV2_MODELS_FILE  JSON ファイルへのパス (書式は models.example.json)
#   2. SBV2_MODELS_JSON  同じ書式の JSON 文字列
#   3. どちらも無ければ SBV2_MODEL / SBV2_MODEL_FILE / SBV2_STYLE で
#      model_id 0 の単一モデルとして登録する
#
# その他の環境変数:
#   SBV2_API_URL        バックエンドのベース URL。既定 http://sbv2-cpu:8000
#                       (compose サービス名で指定するのがおすすめ)
#   SBV2_TIMEOUT_SEC    バックエンド各リクエストのタイムアウト秒。既定 1800
#   MCP_HOST            既定 0.0.0.0
#   MCP_PORT            既定 8080
#   SBV2_MCP_OUTPUT_DIR 合成 WAV のサーバ側保存先。既定 /tmp/sbv2_mcp_out
#   SBV2_STYLE_WEIGHT_KEY 合成リクエストで style_weight を送るキー名。
#                       既定 "styleWeight"。空にすると weight を送らない
#
# ツール:
#   synthesize_voice  text (必須)。model_id / style / style_weight で
#                     モデルと話し方を選べる。WAV を OUTPUT_DIR に保存し、
#                     base64 でも返す
#   get_voice_models  登録済みモデル一覧
#   get_g2p           /api/g2p の素通し
#   get_speakers      話者一覧 (モデルと同数)
#   get_version       この MCP とバックエンドの情報

import base64
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

SBV2_API_URL = os.getenv("SBV2_API_URL", "http://sbv2-cpu:8000").rstrip("/")
SBV2_TIMEOUT_SEC = float(os.getenv("SBV2_TIMEOUT_SEC", "1800"))
MCP_HOST = os.getenv("MCP_HOST", "0.0.0.0")
MCP_PORT = int(os.getenv("MCP_PORT", "8080"))
OUTPUT_DIR = Path(os.getenv("SBV2_MCP_OUTPUT_DIR", "/tmp/sbv2_mcp_out"))
SBV2_STYLE_WEIGHT_KEY = os.getenv("SBV2_STYLE_WEIGHT_KEY", "styleWeight").strip()


def _normalise_entry(model_id: Any, raw: dict[str, Any]) -> dict[str, Any]:
    try:
        name = str(raw["name"])
        model_file = str(raw["model_file"])
    except KeyError as exc:
        raise ValueError(
            f"model_id {model_id}: 'name' と 'model_file' が必要です"
        ) from exc
    weights = raw.get("style_weights") or {}
    return {
        "name": name,
        "model_file": model_file,
        "default_style": str(raw.get("default_style") or "Neutral"),
        "style_weights": {str(k): float(v) for k, v in weights.items()},
    }


def _load_models() -> dict[int, dict[str, Any]]:
    """設定ファイル / 環境変数からモデルレジストリを組み立てる。"""
    raw: Any = None
    models_file = os.getenv("SBV2_MODELS_FILE", "").strip()
    models_json = os.getenv("SBV2_MODELS_JSON", "").strip()
    if models_file:
        raw = json.loads(Path(models_file).read_text(encoding="utf-8"))
    elif models_json:
        raw = json.loads(models_json)

    if raw is None:
        # 設定が無ければ単一モデル。値は環境変数で差し替える前提の仮置き。
        return {
            0: _normalise_entry(
                0,
                {
                    "name": os.getenv("SBV2_MODEL", "your-model"),
                    "model_file": os.getenv(
                        "SBV2_MODEL_FILE",
                        "model_assets/your-model/your-model.safetensors",
                    ),
                    "default_style": os.getenv("SBV2_STYLE", "Neutral"),
                },
            )
        }

    if not isinstance(raw, dict) or not raw:
        raise ValueError("モデル設定は {model_id: {...}, ...} の形で書いてください")
    return {
        int(model_id): _normalise_entry(model_id, entry)
        for model_id, entry in raw.items()
    }


# model_id -> {name, model_file, default_style, style_weights}
MODELS = _load_models()

MCP_VERSION = "sbv2-mcp (FastMCP, multi-model)"

mcp = FastMCP("sbv2-mcp", host=MCP_HOST, port=MCP_PORT)


async def _post_json(url: str, payload: dict[str, Any]) -> bytes:
    # trust_env=False: バックエンドは同一 Docker ネットワーク内の相手なので、
    # 環境の HTTP(S)_PROXY を拾って遠回り/失敗するのを防ぐ。
    async with httpx.AsyncClient(timeout=SBV2_TIMEOUT_SEC, trust_env=False) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        return resp.content


async def _synthesize_wav(
    text: str,
    model_id: int = 0,
    style: str | None = None,
    style_weight: float | None = None,
) -> bytes:
    """二段階合成。model_id でモデルを選び、style を素通しする。"""
    entry = MODELS.get(model_id)
    if entry is None:
        raise ValueError(f"unknown model_id: {model_id} (have {sorted(MODELS)})")
    use_style = style or entry["default_style"]
    if style_weight is None:
        style_weight = entry["style_weights"].get(use_style)

    g2p_raw = await _post_json(f"{SBV2_API_URL}/api/g2p", {"text": text})
    mora_tone_list = json.loads(g2p_raw.decode("utf-8"))
    payload: dict[str, Any] = {
        "model": entry["name"],
        "modelFile": entry["model_file"],
        "text": text,
        "moraToneList": mora_tone_list,
        "style": use_style,
    }
    if SBV2_STYLE_WEIGHT_KEY and style_weight is not None:
        payload[SBV2_STYLE_WEIGHT_KEY] = style_weight
    wav = await _post_json(f"{SBV2_API_URL}/api/synthesis", payload)
    if not wav.startswith(b"RIFF"):
        raise ValueError(f"wav ではない応答が返りました: {wav[:200]!r}")
    return wav


@mcp.tool()
async def synthesize_voice(
    text: str,
    model_id: int = 0,
    speaker_id: int = 0,
    style: str | None = None,
    style_weight: float | None = None,
    length: float = 1.0,
    noise_scale: float = 0.6,
    noisew: float = 0.8,
) -> str:
    """テキストを音声に合成し、base64 WAV を返す。

    model_id は get_voice_models の一覧から選ぶ。style 省略時はモデルの
    既定、style_weight 省略時は設定ファイルの style_weights を使う。
    合成した WAV は SBV2_MCP_OUTPUT_DIR にも保存される。
    speaker_id / length / noise_scale / noisew は互換用で、現在は未使用。
    """
    wav = await _synthesize_wav(text, model_id, style, style_weight)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (OUTPUT_DIR / f"sbv2-{stamp}.wav").write_bytes(wav)
    return base64.b64encode(wav).decode("ascii")


@mcp.tool()
async def get_voice_models() -> str:
    """登録済みの音声モデル一覧。"""
    return json.dumps(
        [
            {
                "model_id": mid,
                "name": e["name"],
                "model": e["name"],
                "model_file": e["model_file"],
                "style": e["default_style"],
                "style_weights": e["style_weights"],
            }
            for mid, e in sorted(MODELS.items())
        ],
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
async def get_g2p(text: str, language: str = "JP") -> str:
    """テキストのモーラ・アクセント情報 (/api/g2p の素通し)。"""
    raw = await _post_json(f"{SBV2_API_URL}/api/g2p", {"text": text})
    return raw.decode("utf-8")


@mcp.tool()
async def get_speakers() -> str:
    """利用可能な話者一覧 (モデルと同数)。"""
    return json.dumps(
        [
            {"speaker_id": mid, "name": e["name"], "model": e["name"]}
            for mid, e in sorted(MODELS.items())
        ],
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool()
async def get_version() -> str:
    """この MCP とバックエンドの情報。"""
    return json.dumps(
        {
            "mcp": MCP_VERSION,
            "backend": SBV2_API_URL,
            "models": {str(mid): e["name"] for mid, e in MODELS.items()},
            "style_weight_key": SBV2_STYLE_WEIGHT_KEY or None,
        },
        ensure_ascii=False,
        indent=2,
    )


if __name__ == "__main__":
    mcp.run(transport="sse")
