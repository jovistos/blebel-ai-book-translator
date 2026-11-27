"""ISO language code -> human-readable name mapping shared across stages and CLI."""

from __future__ import annotations

#: ISO code -> the name prompts and UI display for it. Codes outside this table
#: are passed through unchanged, so an unusual pair still produces a usable prompt.
LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "sr": "Serbian",
    "hr": "Croatian",
    "bs": "Bosnian",
    "sl": "Slovenian",
    "mk": "Macedonian",
    "bg": "Bulgarian",
    "ru": "Russian",
    "uk": "Ukrainian",
    "pl": "Polish",
    "cs": "Czech",
    "sk": "Slovak",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "sv": "Swedish",
    "no": "Norwegian",
    "da": "Danish",
    "fi": "Finnish",
    "el": "Greek",
    "tr": "Turkish",
    "hu": "Hungarian",
    "ro": "Romanian",
    "ar": "Arabic",
    "he": "Hebrew",
    "fa": "Persian",
    "hi": "Hindi",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ja-Latn": "Japanese (romanised)",
}


def language_name(code: str) -> str:
    """``"sr"`` -> ``"Serbian"``; an unknown code is returned unchanged."""
    value = str(code or "").strip()
    if not value:
        return "the source language"
    return LANGUAGE_NAMES.get(value) or LANGUAGE_NAMES.get(value.lower()) or value


__all__ = ["LANGUAGE_NAMES", "language_name"]
