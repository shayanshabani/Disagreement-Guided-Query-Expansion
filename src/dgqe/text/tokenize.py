"""Language-aware lowercasing and tokenisation.

Turkish needs special casing: ``"I".lower()`` is ``"i"`` in Python, but in
Turkish the lowercase of ``I`` is dotless ``ı`` and the lowercase of ``İ`` is
``i``. Getting this wrong splits one word into two index terms.
"""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
# Turkish writes suffixes on proper nouns and numbers after an apostrophe
# ("İstanbul'da", "1924'te"); the suffix is dropped instead of becoming a token.
_TR_APOSTROPHE_SUFFIX = re.compile(r"(?<=\w)['’`]\w+", re.UNICODE)


def lowercase(text: str, language: str = "en") -> str:
    if language == "tr":
        text = text.replace("I", "ı").replace("İ", "i")
    text = text.lower()
    # Drop combining dot left over from "İ".lower() in non-Turkish mode.
    return unicodedata.normalize("NFC", text.replace("i̇", "i"))


def tokenize(text: str, language: str = "en") -> list[str]:
    """Lowercase and split on non-alphanumeric characters."""
    if language == "tr":
        text = _TR_APOSTROPHE_SUFFIX.sub("", text)
    return _TOKEN_RE.findall(lowercase(text, language))
