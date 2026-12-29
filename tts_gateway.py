"""Realtime TTS Gateway Backend + Web Player Host for GPT-SoVITS.

Responsibilities:
- Hosts the web player UI at http://127.0.0.1:9885
- Accepts speech jobs at POST /api/speak (from Antigravity Stop hook, web UI, or external apps)
- Runs mature-library preprocessing (markdown-it-py + emoji + wetext + acronym_rules)
- Maintains a queue (append-by-default) and broadcasts updates via WebSocket (/ws)
- Proxies streaming PCM audio from upstream GPT-SoVITS api_v2.py (127.0.0.1:9880)
- Exposes weight/reference switching and an OpenAI-compatible POST /v1/audio/speech endpoint
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Set

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from tts_preprocessor import get_preprocessor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web_player")
CONFIG_PATH = os.path.join(BASE_DIR, "gateway_config.json")
UPSTREAM_URL = os.environ.get("TTS_API_URL", "http://127.0.0.1:9880").rstrip("/")
MAX_QUEUE_ITEMS = 100


def _default_ref_audio() -> str:
    candidate = os.path.join(BASE_DIR, "ref_audio", "ref_sample.wav")
    if os.path.exists(candidate):
        return candidate
    wavs = sorted(glob.glob(os.path.join(BASE_DIR, "ref_audio", "*.wav")))
    return wavs[0] if wavs else candidate


def _default_ref_text() -> str:
    candidate = os.path.join(BASE_DIR, "ref_audio", "ref_text.txt")
    if os.path.exists(candidate):
        with open(candidate, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""


def _list_assets() -> Dict[str, List[str]]:
    gpt_globs = [
        os.path.join(BASE_DIR, "GPT_weights_v2", "*.ckpt"),
        os.path.join(BASE_DIR, "GPT_SoVITS", "pretrained_models", "**", "*.ckpt"),
    ]
    sovits_globs = [
        os.path.join(BASE_DIR, "SoVITS_weights_v2", "*.pth"),
        os.path.join(BASE_DIR, "GPT_SoVITS", "pretrained_models", "**", "*.pth"),
    ]
    ref_globs = [
        os.path.join(BASE_DIR, "ref_audio", "*.wav"),
        os.path.join(BASE_DIR, "ref_audio", "*.mp3"),
        os.path.join(BASE_DIR, "ref_audio", "*.flac"),
    ]
    gpt_list = sorted(
        {
            os.path.relpath(p, BASE_DIR).replace("\\", "/")
            for g in gpt_globs
            for p in glob.glob(g, recursive=True)
        }
    )
    sovits_list = sorted(
        {
            os.path.relpath(p, BASE_DIR).replace("\\", "/")
            for g in sovits_globs
            for p in glob.glob(g, recursive=True)
            if "chinese-hubert" not in p.lower() and "roberta" not in p.lower()
        }
    )
    ref_list = sorted(
        {
            os.path.relpath(p, BASE_DIR).replace("\\", "/")
            for g in ref_globs
            for p in glob.glob(g)
        }
    )
    return {
        "gpt_weights": gpt_list,
        "sovits_weights": sovits_list,
        "ref_audios": ref_list,
    }


def _default_config() -> Dict[str, Any]:
    ref_audio_abs = _default_ref_audio()
    ref_rel = (
        os.path.relpath(ref_audio_abs, BASE_DIR).replace("\\", "/")
        if os.path.exists(ref_audio_abs)
        else "ref_audio/ref_sample.wav"
    )
    return {
        "upstream_url": UPSTREAM_URL,
        "gpt_weights": "GPT_weights_v2/my_voice-e5.ckpt",
        "sovits_weights": "SoVITS_weights_v2/my_voice_e4_s92.pth",
        "ref_audio_path": ref_rel,
        "prompt_text": _default_ref_text(),
        "prompt_lang": "zh",
        "text_lang": "auto",
        "streaming_mode": 2,
        "min_chunk_length": 16,
        "speed_factor": 1.0,
        "top_k": 15,
        "top_p": 1.0,
        "temperature": 0.9,
        "text_split_method": "cut5",
        "fragment_interval": 0.25,
        "accept_agy_hook": True,
        "speak_code_hints": True,
        "use_tn": True,
        "use_acronyms": True,
    }


def load_config() -> Dict[str, Any]:
    cfg = _default_config()
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception:
            pass
    return cfg


def save_config(cfg: Dict[str, Any]) -> None:
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[tts_gateway] failed to save config: {e}")


class SpeakRequest(BaseModel):
    text: str
    source: str = "api"
    title: str = ""
    skip_preprocess: bool = False


class StreamRequest(BaseModel):
    item_id: Optional[int] = None
    text: Optional[str] = None
    override_config: Optional[Dict[str, Any]] = None


class SwitchWeightsRequest(BaseModel):
    gpt_weights: Optional[str] = None
    sovits_weights: Optional[str] = None


class PreviewRequest(BaseModel):
    text: str
    speak_code_hints: Optional[bool] = None
    use_tn: Optional[bool] = None
    use_acronyms: Optional[bool] = None


class OpenAISpeechRequest(BaseModel):
    model: str = "gpt-sovits"
    input: str
    voice: str = "default"
    response_format: str = "wav"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class GatewayState:
    def __init__(self) -> None:
        self.config: Dict[str, Any] = load_config()
        self.items: Deque[Dict[str, Any]] = deque(maxlen=MAX_QUEUE_ITEMS)
        self.next_id: int = 1
        self.ws_clients: Set[WebSocket] = set()
        self.lock = asyncio.Lock()

    def get_item(self, item_id: int) -> Optional[Dict[str, Any]]:
        for it in self.items:
            if it["id"] == item_id:
                return it
        return None

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        dead: List[WebSocket] = []
        message = json.dumps(payload, ensure_ascii=False)
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)


state = GatewayState()
app = FastAPI(title="GPT-SoVITS Realtime TTS Gateway")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_ref_audio_path(path_value: str) -> str:
    if not path_value:
        return _default_ref_audio()
    if os.path.isabs(path_value):
        return path_value
    return os.path.abspath(os.path.join(BASE_DIR, path_value))


def _build_upstream_payload(text: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "text": text,
        "text_lang": cfg.get("text_lang", "auto"),
        "ref_audio_path": _resolve_ref_audio_path(cfg.get("ref_audio_path", "")),
        "prompt_text": cfg.get("prompt_text", ""),
        "prompt_lang": cfg.get("prompt_lang", "zh"),
        "top_k": int(cfg.get("top_k", 15)),
        "top_p": float(cfg.get("top_p", 1.0)),
        "temperature": float(cfg.get("temperature", 0.9)),
        "text_split_method": cfg.get("text_split_method", "cut5"),
        "batch_size": 1,
        "speed_factor": float(cfg.get("speed_factor", 1.0)),
        "fragment_interval": float(cfg.get("fragment_interval", 0.25)),
        "media_type": "wav",
        "streaming_mode": int(cfg.get("streaming_mode", 2)),
        "min_chunk_length": int(cfg.get("min_chunk_length", 16)),
        "parallel_infer": True,
        "split_bucket": True,
    }


@app.on_event("startup")
async def _warmup_preprocessor() -> None:
    # Initialize wetext FSTs once at server startup so first /api/speak is instant
    await asyncio.to_thread(get_preprocessor)


@app.get("/")
async def serve_index() -> FileResponse:
    index_path = os.path.join(WEB_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="web_player/index.html not found")
    return FileResponse(index_path)


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    upstream = state.config.get("upstream_url", UPSTREAM_URL).rstrip("/")
    upstream_ok = False
    upstream_detail = ""
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"{upstream}/openapi.json")
            upstream_ok = resp.status_code == 200
            if not upstream_ok:
                upstream_detail = f"HTTP {resp.status_code}"
    except Exception as e:
        upstream_detail = str(e)

    prep = get_preprocessor()
    return {
        "gateway": "ok",
        "upstream_url": upstream,
        "upstream_ok": upstream_ok,
        "upstream_detail": upstream_detail,
        "ws_clients": len(state.ws_clients),
        "queue_size": len(state.items),
        "preprocessor": prep.backend_info,
    }


@app.get("/api/config")
async def get_config() -> Dict[str, Any]:
    prep = get_preprocessor()
    return {
        "config": state.config,
        "assets": _list_assets(),
        "preprocessor": prep.backend_info,
    }


@app.post("/api/config")
async def update_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    allowed = set(_default_config().keys())
    updated = {k: v for k, v in payload.items() if k in allowed}
    state.config.update(updated)
    save_config(state.config)
    await state.broadcast({"type": "config_updated", "config": state.config})
    return {"config": state.config}


@app.post("/api/weights/switch")
async def switch_weights(req: SwitchWeightsRequest) -> Dict[str, Any]:
    upstream = state.config.get("upstream_url", UPSTREAM_URL).rstrip("/")
    results: Dict[str, str] = {}
    async with httpx.AsyncClient(timeout=60.0) as client:
        if req.gpt_weights:
            r1 = await client.get(f"{upstream}/set_gpt_weights", params={"weights_path": req.gpt_weights})
            if r1.status_code != 200:
                raise HTTPException(status_code=502, detail=f"GPT switch failed: {r1.text}")
            state.config["gpt_weights"] = req.gpt_weights
            results["gpt_weights"] = r1.text or "ok"
        if req.sovits_weights:
            r2 = await client.get(f"{upstream}/set_sovits_weights", params={"weights_path": req.sovits_weights})
            if r2.status_code != 200:
                raise HTTPException(status_code=502, detail=f"SoVITS switch failed: {r2.text}")
            state.config["sovits_weights"] = req.sovits_weights
            results["sovits_weights"] = r2.text or "ok"
    save_config(state.config)
    await state.broadcast({"type": "config_updated", "config": state.config})
    return {"ok": True, "results": results, "config": state.config}


@app.get("/api/queue")
async def get_queue() -> Dict[str, Any]:
    return {"items": list(state.items)}


@app.delete("/api/queue")
async def clear_queue() -> Dict[str, Any]:
    async with state.lock:
        state.items.clear()
    await state.broadcast({"type": "queue_cleared"})
    return {"ok": True}


@app.post("/api/preprocess/preview")
async def preprocess_preview(req: PreviewRequest) -> Dict[str, Any]:
    prep = get_preprocessor()
    cfg = state.config
    spoken = await asyncio.to_thread(
        prep.preprocess,
        req.text,
        speak_code_hints=cfg["speak_code_hints"] if req.speak_code_hints is None else req.speak_code_hints,
        use_tn=cfg["use_tn"] if req.use_tn is None else req.use_tn,
        use_acronyms=cfg["use_acronyms"] if req.use_acronyms is None else req.use_acronyms,
    )
    return {"spoken_text": spoken, "backend": prep.backend_info}


@app.post("/api/speak")
async def enqueue_speak(req: SpeakRequest) -> Dict[str, Any]:
    if req.source == "agy" and not state.config.get("accept_agy_hook", True):
        return {"accepted": False, "reason": "agy_hook_disabled"}

    raw = (req.text or "").strip()
    if not raw:
        return {"accepted": False, "reason": "empty_text"}

    if req.skip_preprocess:
        spoken = raw
    else:
        prep = get_preprocessor()
        cfg = state.config
        spoken = await asyncio.to_thread(
            prep.preprocess,
            raw,
            speak_code_hints=bool(cfg.get("speak_code_hints", True)),
            use_tn=bool(cfg.get("use_tn", True)),
            use_acronyms=bool(cfg.get("use_acronyms", True)),
        )

    if not spoken.strip():
        return {"accepted": False, "reason": "empty_after_preprocess"}

    async with state.lock:
        item = {
            "id": state.next_id,
            "created_at": time.strftime("%H:%M:%S"),
            "timestamp": time.time(),
            "source": req.source or "api",
            "title": req.title or ("AGY 回复" if req.source == "agy" else "手动试听"),
            "raw_text": raw,
            "spoken_text": spoken,
        }
        state.next_id += 1
        state.items.append(item)

    await state.broadcast({"type": "item_added", "item": item})
    return {"accepted": True, "item": item}


@app.post("/api/tts/stream")
async def stream_tts(req: StreamRequest, request: Request) -> StreamingResponse:
    text = (req.text or "").strip()
    if not text and req.item_id is not None:
        item = state.get_item(req.item_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"item {req.item_id} not found")
        text = item["spoken_text"]
    if not text:
        raise HTTPException(status_code=400, detail="text or valid item_id is required")

    cfg = dict(state.config)
    if req.override_config:
        cfg.update(req.override_config)

    upstream = cfg.get("upstream_url", UPSTREAM_URL).rstrip("/")
    payload = _build_upstream_payload(text, cfg)

    client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=None, write=30.0, pool=10.0))
    stream_cm = client.stream("POST", f"{upstream}/tts", json=payload)
    try:
        upstream_resp = await stream_cm.__aenter__()
    except Exception as e:
        await client.aclose()
        raise HTTPException(status_code=502, detail=f"Cannot reach GPT-SoVITS at {upstream}: {e}")

    if upstream_resp.status_code != 200:
        err_body = (await upstream_resp.aread()).decode("utf-8", errors="replace")
        await stream_cm.__aexit__(None, None, None)
        await client.aclose()
        return JSONResponse(status_code=upstream_resp.status_code, content={"detail": err_body})

    async def audio_iter():
        try:
            async for chunk in upstream_resp.aiter_bytes(chunk_size=4096):
                if await request.is_disconnected():
                    break
                if chunk:
                    yield chunk
        finally:
            await stream_cm.__aexit__(None, None, None)
            await client.aclose()

    return StreamingResponse(audio_iter(), media_type="audio/wav")


@app.post("/v1/audio/speech")
async def openai_compatible_speech(req: OpenAISpeechRequest, request: Request) -> StreamingResponse:
    prep = get_preprocessor()
    cfg = dict(state.config)
    cfg["speed_factor"] = req.speed
    spoken = await asyncio.to_thread(
        prep.preprocess,
        req.input,
        speak_code_hints=bool(cfg.get("speak_code_hints", True)),
        use_tn=bool(cfg.get("use_tn", True)),
        use_acronyms=bool(cfg.get("use_acronyms", True)),
    )
    if not spoken:
        raise HTTPException(status_code=400, detail="Empty text after preprocessing")
    return await stream_tts(StreamRequest(text=spoken, override_config=cfg), request)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    state.ws_clients.add(ws)
    try:
        await ws.send_text(
            json.dumps(
                {
                    "type": "snapshot",
                    "items": list(state.items),
                    "config": state.config,
                },
                ensure_ascii=False,
            )
        )
        while True:
            # Keep alive; client may send ping or control messages
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_text('{"type":"pong"}')
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        state.ws_clients.discard(ws)


def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-SoVITS Realtime TTS Gateway")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9885)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
