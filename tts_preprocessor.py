"""Mature-library-based text preprocessing pipeline for AI -> Realtime TTS.

Uses battle-tested third-party libraries instead of hand-rolled parsers:
1. markdown-it-py : AST-level Markdown parsing (strips formatting/URLs, replaces code blocks)
2. emoji          : strips emoji characters cleanly
3. wetext         : WeNet WFST Text Normalizer for Chinese/English numbers, dates, units, punctuation
                    (gracefully falls back to cn2an if wetext is unavailable)
4. acronym_rules  : lightweight user-editable JSON dictionary via existing text_normalizer.py
"""
from __future__ import annotations

import json
import os
import random
import re
import threading
from typing import Dict, List, Optional

from markdown_it import MarkdownIt

try:
    import emoji as _emoji_lib
except ImportError:
    _emoji_lib = None

try:
    from wetext import Normalizer as _WeTextNormalizer
except ImportError:
    _WeTextNormalizer = None

try:
    import cn2an as _cn2an
except ImportError:
    _cn2an = None

from text_normalizer import DEFAULT_RULES_PATH, normalize_mixed_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CODE_PROMPTS_PATH = os.path.join(BASE_DIR, "code_block_prompts.json")

# Minimal fallback regex only for stripping raw URLs / Windows paths that appear outside Markdown links
_URL_RE = re.compile(r"https?://\S+|file:///\S+")
_WIN_PATH_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\(?:[^\s`\"'<>|，。！？；：、（）()]+\\)+[^\s`\"'<>|，。！？；：、（）()]*")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


class CodePromptPicker:
    """Shuffle-bag picker so code-block spoken hints vary and never repeat consecutively."""

    def __init__(self, prompts_path: str = DEFAULT_CODE_PROMPTS_PATH):
        self.prompts_path = prompts_path
        self._lock = threading.Lock()
        self._bags: Dict[str, List[str]] = {}
        self._last_prompt: Optional[str] = None
        self._mtime: float = -1.0
        self._generic: List[str] = ["这里有一段代码，主人看屏幕就好。"]
        self._by_lang: Dict[str, List[str]] = {}
        self._reload_if_needed()

    def _reload_if_needed(self) -> None:
        if not os.path.exists(self.prompts_path):
            return
        mtime = os.path.getmtime(self.prompts_path)
        if mtime == self._mtime:
            return
        try:
            with open(self.prompts_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            generic = [s.strip() for s in data.get("generic", []) if isinstance(s, str) and s.strip()]
            by_lang = {
                k.strip().lower(): [s.strip() for s in v if isinstance(s, str) and s.strip()]
                for k, v in data.get("by_lang", {}).items()
                if isinstance(k, str) and isinstance(v, list)
            }
            if generic:
                self._generic = generic
            self._by_lang = {k: v for k, v in by_lang.items() if v}
            self._bags.clear()
            self._mtime = mtime
        except Exception:
            pass

    def pick(self, lang: str = "") -> str:
        with self._lock:
            self._reload_if_needed()
            norm_lang = (lang or "").strip().lower().split()[0] if lang else ""
            # Mix language-specific hints with generic hints so even repeated Python blocks stay varied
            pool_key = norm_lang if norm_lang in self._by_lang else "_generic"
            if pool_key == "_generic":
                source = list(self._generic)
            else:
                source = list(dict.fromkeys(self._by_lang[pool_key] + self._generic))

            bag = self._bags.get(pool_key)
            if not bag:
                bag = list(source)
                random.shuffle(bag)
                if len(bag) > 1 and bag[-1] == self._last_prompt:
                    bag[0], bag[-1] = bag[-1], bag[0]
                self._bags[pool_key] = bag

            chosen = bag.pop()
            self._last_prompt = chosen
            return chosen


class TTSPreprocessor:
    """Converts Markdown AI responses into clean, spoken-ready text using mature libraries."""

    def __init__(
        self,
        code_prompts_path: str = DEFAULT_CODE_PROMPTS_PATH,
        acronym_rules_path: str = DEFAULT_RULES_PATH,
        enable_wetext: bool = True,
    ):
        self.md = MarkdownIt("commonmark").enable("table").enable("strikethrough")
        self.code_picker = CodePromptPicker(code_prompts_path)
        self.acronym_rules_path = acronym_rules_path
        self.enable_wetext = enable_wetext
        self._zh_tn = None
        self._en_tn = None
        self._tn_lock = threading.Lock()
        self._tn_backend = "none"
        self._init_tn_backend()

    def _init_tn_backend(self) -> None:
        if self.enable_wetext and _WeTextNormalizer is not None:
            try:
                self._zh_tn = _WeTextNormalizer(lang="zh", operator="tn", remove_erhua=False)
                self._en_tn = _WeTextNormalizer(lang="en", operator="tn")
                self._tn_backend = "wetext"
                return
            except Exception as e:
                print(f"[TTSPreprocessor] wetext init failed, falling back: {e}")
        if _cn2an is not None:
            self._tn_backend = "cn2an"
        else:
            self._tn_backend = "builtin"

    @property
    def backend_info(self) -> Dict[str, object]:
        return {
            "markdown": "markdown-it-py",
            "emoji": "emoji" if _emoji_lib is not None else "none",
            "tn_backend": self._tn_backend,
            "acronym_rules": os.path.basename(self.acronym_rules_path),
            "code_prompts": os.path.basename(self.code_picker.prompts_path),
        }

    def _extract_from_markdown(self, md_text: str, speak_code_hints: bool = True) -> str:
        """Walk markdown-it-py token AST to extract spoken prose and replace code fences."""
        tokens = self.md.parse(md_text)
        out_parts: List[str] = []
        in_table = False
        table_hint_emitted = False

        for tok in tokens:
            t = tok.type

            if t == "table_open":
                in_table = True
                table_hint_emitted = False
                continue
            if t == "table_close":
                in_table = False
                out_parts.append("\n")
                continue

            if t == "fence" or t == "code_block":
                if speak_code_hints:
                    hint = self.code_picker.pick(tok.info or "")
                    out_parts.append(f"\n{hint}\n")
                continue

            if t == "hr":
                out_parts.append("\n")
                continue

            if t in ("paragraph_close", "heading_close", "list_item_close", "blockquote_close", "tr_close"):
                out_parts.append("\n")
                continue

            if t == "inline" and tok.children:
                if in_table and not table_hint_emitted:
                    table_hint_emitted = True
                inline_buf: List[str] = []
                for child in tok.children:
                    ct = child.type
                    if ct == "text":
                        inline_buf.append(child.content)
                    elif ct == "code_inline":
                        val = child.content.strip()
                        # Long inline paths / CLI commands are noisy to read verbatim
                        if len(val) > 48 or ("\\" in val and val.count("\\") >= 2) or val.startswith("http"):
                            inline_buf.append("这里")
                        else:
                            inline_buf.append(val)
                    elif ct in ("softbreak", "hardbreak"):
                        prev = "".join(inline_buf).rstrip()
                        if prev and prev[-1] not in "。！？!?，,；;：:…~～":
                            inline_buf.append("，")
                        else:
                            inline_buf.append(" ")
                    elif ct == "image":
                        # Skip images (alt text is usually redundant)
                        continue
                    elif ct == "html_inline":
                        continue
                segment = "".join(inline_buf).strip()
                if segment:
                    out_parts.append(segment)
                    if in_table:
                        out_parts.append("，")

        text = "".join(out_parts)
        return text

    def _normalize_zh_units(self, line: str) -> str:
        """Convert common tech storage/rate units in Chinese lines into natural Chinese spoken units."""
        line = re.sub(r"(\d+(?:\.\d+)?)\s*(?:MB|MiB)\b", r"\1兆", line, flags=re.IGNORECASE)
        line = re.sub(r"(\d+(?:\.\d+)?)\s*(?:GB|GiB)\b", r"\1G", line, flags=re.IGNORECASE)
        line = re.sub(r"(\d+(?:\.\d+)?)\s*(?:KB|KiB)\b", r"\1K", line, flags=re.IGNORECASE)
        line = re.sub(r"(\d+(?:\.\d+)?)\s*(?:TB|TiB)\b", r"\1T", line, flags=re.IGNORECASE)
        line = re.sub(r"(\d+(?:\.\d+)?)\s*ms\b", r"\1毫秒", line, flags=re.IGNORECASE)
        return line

    def _apply_tn(self, text: str) -> str:
        """Normalize numbers, dates, units, currency, and punctuation via wetext (or cn2an fallback)."""
        if not text.strip():
            return text
        if self._tn_backend == "wetext" and self._zh_tn is not None:
            with self._tn_lock:
                lines = []
                for line in text.splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", s))
                    en_words = re.findall(r"[A-Za-z]+", s)
                    # Only route purely English lines (zero CJK) to English TN so Chinese lines never switch to English numbers
                    use_en = (cjk_count == 0 and bool(en_words))
                    try:
                        if use_en:
                            norm = self._en_tn.normalize(s)
                        else:
                            norm = self._zh_tn.normalize(self._normalize_zh_units(s))
                        lines.append(norm)
                    except Exception:
                        lines.append(s)
                return "\n".join(lines)
        if self._tn_backend == "cn2an" and _cn2an is not None:
            try:
                return _cn2an.transform(text, "an2cn")
            except Exception:
                return text
        return text

    def preprocess(
        self,
        raw_text: str,
        *,
        speak_code_hints: bool = True,
        use_tn: bool = True,
        use_acronyms: bool = True,
    ) -> str:
        if not raw_text or not raw_text.strip():
            return ""

        # 1. AST-level Markdown extraction + varied code-block prompts
        text = self._extract_from_markdown(raw_text, speak_code_hints=speak_code_hints)

        # 2. Remove raw URLs and long Windows file paths left in plain text
        text = _URL_RE.sub("", text)
        text = _WIN_PATH_RE.sub("", text)

        # 3. Strip emojis using mature emoji library
        if _emoji_lib is not None:
            text = _emoji_lib.replace_emoji(text, replace="")

        # 4. Apply custom acronym & pronunciation dictionary first (so MP3 -> M P 3 before TN)
        if use_acronyms:
            cleaned_lines = [
                normalize_mixed_text(line, rules_path=self.acronym_rules_path)
                for line in text.splitlines()
                if line.strip()
            ]
            text = "\n".join(cleaned_lines)

        # 5. Normalize numbers, dates, currencies, percentages, punctuation via wetext / cn2an
        if use_tn:
            text = self._apply_tn(text)

        # 6. Tidy whitespace & dangling punctuation per line
        final_lines: List[str] = []
        for line in text.splitlines():
            s = _MULTI_SPACE_RE.sub(" ", line).strip()
            s = re.sub(r"^[，,、；;：:\s]+", "", s)
            s = re.sub(r"[，,]{2,}", "，", s)
            if not s:
                continue
            # Ensure sentence boundary pause at end of paragraph/list item
            if s[-1] not in "。！？!?.…~～":
                s = s.rstrip("，,、；;：:") + "。"
            final_lines.append(s)

        return _MULTI_NEWLINE_RE.sub("\n", "\n".join(final_lines)).strip()


_singleton: Optional[TTSPreprocessor] = None
_singleton_lock = threading.Lock()


def get_preprocessor() -> TTSPreprocessor:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = TTSPreprocessor()
    return _singleton
