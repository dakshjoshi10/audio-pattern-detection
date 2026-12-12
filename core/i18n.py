"""Multilingual UI localization loader supporting English, Hindi, and Gujarati."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.config import get_config

LANGUAGE_OPTIONS: dict[str, str] = {
    "en": "English",
    "hi": "हिन्दी (Hindi)",
    "gu": "ગુજરાતી (Gujarati)",
}


@lru_cache(maxsize=8)
def load_locale(lang_code: str) -> dict[str, Any]:
    config = get_config()
    code = lang_code if lang_code in LANGUAGE_OPTIONS else "en"
    locale_path: Path = config.locales_dir / f"{code}.json"
    if not locale_path.exists():
        locale_path = config.locales_dir / "en.json"
    with locale_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def t(key: str, lang_code: str = "en", **kwargs: Any) -> str:
    """Translate dot-separated key with English fallback."""
    data = load_locale(lang_code)
    val: Any = data
    for part in key.split("."):
        if isinstance(val, dict) and part in val:
            val = val[part]
        else:
            val = None
            break
    if val is None and lang_code != "en":
        fallback = load_locale("en")
        val = fallback
        for part in key.split("."):
            if isinstance(val, dict) and part in val:
                val = val[part]
            else:
                val = None
                break
    if not isinstance(val, str):
        return key
    if kwargs:
        try:
            return val.format(**kwargs)
        except Exception:
            return val
    return val
