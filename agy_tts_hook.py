"""Antigravity Stop Hook -> Local Realtime TTS Gateway.

Reads the latest assistant reply from the conversation transcript (preferring
transcript_full.jsonl so long replies are never truncated) and fires a quick
POST to http://127.0.0.1:9885/api/speak.

Design guarantees:
- Pure Python stdlib (fast startup, zero extra dependencies)
- Fails open & silent if the TTS gateway is not running (never blocks Antigravity)
- Always emits valid JSON `{}` on stdout and exits 0
- Can be disabled instantly via env AGY_TTS_DISABLED=1 or the web UI switch
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Optional

GATEWAY_URL = os.environ.get("AGY_TTS_GATEWAY_URL", "http://127.0.0.1:9885/api/speak")
HTTP_TIMEOUT_SEC = float(os.environ.get("AGY_TTS_TIMEOUT", "1.5"))


def _extract_last_assistant_content(jsonl_path: str) -> Optional[str]:
    if not jsonl_path or not os.path.exists(jsonl_path):
        return None
    last_content: Optional[str] = None
    try:
        with open(jsonl_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("source") == "MODEL" and rec.get("type") == "PLANNER_RESPONSE":
                    content = rec.get("content")
                    if isinstance(content, str) and content.strip():
                        last_content = content.strip()
    except Exception:
        return None
    return last_content


def _resolve_best_reply(transcript_path: str) -> Optional[str]:
    if not transcript_path:
        return None
    # Prefer transcript_full.jsonl in the same folder so long responses aren't truncated
    parent = os.path.dirname(transcript_path)
    full_path = os.path.join(parent, "transcript_full.jsonl")
    if os.path.exists(full_path):
        text = _extract_last_assistant_content(full_path)
        if text:
            return text
    return _extract_last_assistant_content(transcript_path)


def _post_to_gateway(text: str, conversation_id: str) -> None:
    title = f"AGY · {conversation_id[:8]}" if conversation_id else "AGY 回复"
    body = json.dumps(
        {
            "text": text,
            "source": "agy",
            "title": title,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    req = urllib.request.Request(
        GATEWAY_URL,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
            resp.read(256)
    except Exception:
        # Gateway offline or busy -> fail open silently
        pass


def main() -> None:
    try:
        if os.environ.get("AGY_TTS_DISABLED", "").strip().lower() in ("1", "true", "yes"):
            print("{}")
            return

        raw_stdin = sys.stdin.read()
        if not raw_stdin.strip():
            print("{}")
            return

        payload = json.loads(raw_stdin)
        # Only speak on normal turn completion
        reason = payload.get("terminationReason", "")
        if reason and reason != "NO_TOOL_CALL":
            print("{}")
            return

        transcript_path = payload.get("transcriptPath", "")
        conv_id = payload.get("conversationId", "")
        reply_text = _resolve_best_reply(transcript_path)
        if reply_text:
            _post_to_gateway(reply_text, conv_id)
    except Exception:
        pass
    print("{}")


if __name__ == "__main__":
    main()
