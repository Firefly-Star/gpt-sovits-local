import json
import os
import re
from typing import Dict, List, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RULES_PATH = os.path.join(BASE_DIR, "acronym_rules.json")


def load_acronym_rules(rules_path: str = DEFAULT_RULES_PATH) -> Tuple[set, Dict[str, str]]:
    """Load spell-out acronyms and word-pronunciation overrides from JSON."""
    if not os.path.exists(rules_path):
        return set(), {}
    with open(rules_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    spell_out = {w.strip().upper() for w in data.get("spell_out", []) if w.strip()}
    word_pronounce = {k.strip(): v.strip() for k, v in data.get("word_pronounce", {}).items() if k.strip()}
    return spell_out, word_pronounce


def _expand_digits_in_token(token: str) -> str:
    """Convert trailing digits in mixed tokens like v2 -> v 2, MP3 -> M P 3."""
    return re.sub(r"([A-Za-z])(\d+)", r"\1 \2", token)


def normalize_mixed_text(text: str, rules_path: str = DEFAULT_RULES_PATH) -> str:
    """Normalize Chinese-English mixed text for GPT-SoVITS synthesis.

    - Applies custom word-pronunciation overrides (e.g. JSON -> jayson, CUDA -> kuda).
    - Expands spell-out acronyms into space-separated letters (e.g. API -> A P I).
    - Splits hyphenated English compounds (e.g. GPT-SoVITS -> G P T so vits).
    - Adds clean spacing at CJK/ASCII boundaries without breaking punctuation.
    """
    if not text or not text.strip():
        return text

    spell_out, word_pronounce = load_acronym_rules(rules_path)
    # Build case-insensitive lookup for word_pronounce while preferring exact match first
    word_lower_map = {k.lower(): v for k, v in word_pronounce.items()}

    # Split snake_case / underscore identifiers like min_chunk_length -> min chunk length
    result = re.sub(r"(?<=[A-Za-z0-9])_+(?=[A-Za-z0-9])", " ", text)
    # Strip leading dot on standalone file extensions like (.ckpt) / .pth / .wav
    result = re.sub(r"(?<![A-Za-z0-9])\.([A-Za-z][A-Za-z0-9]{1,5})\b", r"\1", result)
    # Split hyphenated ASCII words like GPT-SoVITS or end-to-end without breaking dates (2026-12-29) or ranges (10-20)
    result = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", result)

    def _replace_ascii_token(match: re.Match) -> str:
        tok = match.group(0)
        # 1. Exact match in word_pronounce
        if tok in word_pronounce:
            return word_pronounce[tok]
        # 2. Case-insensitive match for all-uppercase or known mixed-case terms
        if tok.lower() in word_lower_map and (tok.isupper() or tok.lower() in {"sovits", "webui", "fastapi", "pytorch", "github", "macos", "ios", "wifi", "lora", "gradio", "ckpt", "pth", "wav", "onnx"}):
            return word_lower_map[tok.lower()]
        # 3. Spell-out acronyms (exact uppercase or known alphanumeric like MP3/MP4)
        if tok.upper() in spell_out and (tok.isupper() or any(c.isdigit() for c in tok)):
            expanded = _expand_digits_in_token(tok.upper())
            parts = []
            for ch in expanded:
                if ch.isalpha():
                    parts.append(ch)
                elif ch.isdigit():
                    parts.append(ch)
                elif ch == " ":
                    continue
            return " ".join(parts)
        # 4. Split camelCase identifiers like streamingMode -> streaming Mode
        if re.search(r"[a-z][A-Z]", tok):
            tok = re.sub(r"([a-z])([A-Z])", r"\1 \2", tok)
        # 5. General mixed-case / alphanumeric tokens like v2, e5
        if re.match(r"^[A-Za-z]+\d+$", tok):
            return _expand_digits_in_token(tok)
        return tok

    result = re.sub(r"\b[A-Za-z][A-Za-z0-9]*\b", _replace_ascii_token, result)

    # Add space between CJK and ASCII letters/digits to prevent phoneme sticking
    result = re.sub(r"([\u4e00-\u9fff])([A-Za-z0-9])", r"\1 \2", result)
    result = re.sub(r"([A-Za-z0-9])([\u4e00-\u9fff])", r"\1 \2", result)
    result = re.sub(r" {2,}", " ", result).strip()
    return result


def split_mixed_segments(text: str, min_en_words: int = 3) -> List[Tuple[str, str]]:
    """Split text into sentences and route each sentence to 'zh' (fine-tuned) or 'en' (base).

    A sentence is routed to 'en' when it contains no CJK characters and has ASCII letters,
    or when English words dominate (>= min_en_words and CJK chars < 4).
    Returns list of (segment_text, route_lang) where route_lang is 'zh' or 'en'.
    """
    # Split on sentence-ending punctuation while keeping delimiters attached
    raw_parts = re.split(r"(?<=[。！？!?\.；;\n])", text)
    segments: List[Tuple[str, str]] = []
    for part in raw_parts:
        s = part.strip()
        if not s:
            continue
        cjk_count = len(re.findall(r"[\u4e00-\u9fff]", s))
        en_words = re.findall(r"[A-Za-z]+", s)
        if cjk_count == 0 and en_words:
            route = "en"
        elif cjk_count < 4 and len(en_words) >= min_en_words:
            route = "en"
        else:
            route = "zh"
        if segments and segments[-1][1] == route:
            prev_text, _ = segments[-1]
            sep = " " if (prev_text[-1].isascii() and s[0].isascii()) else ""
            segments[-1] = (prev_text + sep + s, route)
        else:
            segments.append((s, route))
    return segments
