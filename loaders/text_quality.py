"""Language-neutral text-quality signals for selective PDF OCR fallback."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from config import (
    OCR_MAX_CONTROL_RATIO,
    OCR_MAX_SUSPICIOUS_RATIO,
    OCR_MIN_NATURAL_LANGUAGE_RATIO,
    OCR_MIN_PRINTABLE_RATIO,
    OCR_MIN_TEXT_CHARS,
    OCR_MIN_TEXT_QUALITY_SCORE,
)


OCR_REASON_LABELS = {
    "force_ocr": "手動強制 OCR",
    "selected_page": "手動指定頁面 OCR",
    "low_text": "有效文字少於門檻",
    "high_control_ratio": "控制字元比例過高",
    "high_suspicious_ratio": "可疑亂碼或特殊符號比例過高",
    "low_printable_ratio": "可列印字元比例過低",
    "low_natural_language_ratio": "可列印自然語言文字比例過低",
    "replacement_characters": "含 Unicode replacement character",
    "meaningless_single_char_noise": "大量無意義單字元或亂碼",
    "low_quality_score": "綜合文字品質分數過低",
    "not_needed": "文字品質正常",
}

_LAYOUT_WHITESPACE = frozenset("\n\r\t")
_COMMON_SYMBOLS = frozenset(
    "%‰°℃℉+-−×÷=<>≤≥±$¥€£©®™&@#_~^|/\\•·○●◎△▲▽▼→←↔✓✔"
)
_TOKEN_PATTERN = re.compile(r"[\u3400-\u9fff]+|[A-Za-z0-9]+|[^\W_]+", re.UNICODE)


def _is_cjk(character: str) -> bool:
    codepoint = ord(character)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x20000 <= codepoint <= 0x2FA1F
    )


def _is_control(character: str) -> bool:
    if character in _LAYOUT_WHITESPACE:
        return False
    return unicodedata.category(character) in {"Cc", "Cf", "Cs"}


def _is_suspicious(character: str) -> bool:
    if character == "\ufffd":
        return True
    codepoint = ord(character)
    category = unicodedata.category(character)
    if _is_control(character) or category in {"Co", "Cn"}:
        return True
    # Repeated Latin-1 supplement letters such as Ñ/Ò/Õ/ß are a common
    # symptom of broken legacy PDF font mappings. Sparse accented text remains
    # acceptable because OCR is triggered only after the configured ratio.
    if 0x00C0 <= codepoint <= 0x00FF and category.startswith("L"):
        return True
    if category.startswith("S") and character not in _COMMON_SYMBOLS:
        return True
    return False


def _is_natural_language_character(character: str) -> bool:
    if character.isspace() or character in _LAYOUT_WHITESPACE:
        return True
    if _is_cjk(character) or character.isascii() and character.isalnum():
        return True
    category = unicodedata.category(character)
    if category[0] in {"L", "N"} and not _is_suspicious(character):
        return True
    if category.startswith("P") or character in _COMMON_SYMBOLS:
        return True
    return False


def format_ocr_reasons(reasons: list[str] | tuple[str, ...]) -> str:
    """Return readable Traditional Chinese labels for stable reason codes."""
    return "、".join(OCR_REASON_LABELS.get(reason, reason) for reason in reasons)


def evaluate_text_quality(text: str) -> dict[str, Any]:
    """Score extracted text without assuming that it must contain Chinese.

    The function intentionally accepts normal English manuals. Chinese and
    ASCII alphanumerics are separate observability metrics; neither ratio is a
    standalone failure condition.
    """
    if not isinstance(text, str):
        raise TypeError("text 必須是字串。")

    total_chars = len(text)
    if total_chars == 0:
        return {
            "total_chars": 0,
            "effective_text_chars": 0,
            "printable_char_ratio": 0.0,
            "control_char_ratio": 0.0,
            "chinese_char_ratio": 0.0,
            "latin_alnum_ratio": 0.0,
            "suspicious_char_ratio": 0.0,
            "natural_language_ratio": 0.0,
            "replacement_char_count": 0,
            "single_char_token_ratio": 0.0,
            "has_meaningless_single_char_noise": False,
            "quality_score": 0.0,
            "needs_ocr": True,
            "ocr_reasons": ["low_text", "low_printable_ratio", "low_natural_language_ratio", "low_quality_score"],
        }

    printable_count = 0
    control_count = 0
    chinese_count = 0
    latin_alnum_count = 0
    suspicious_count = 0
    natural_count = 0
    meaningful_count = 0
    replacement_count = text.count("\ufffd")

    for character in text:
        category = unicodedata.category(character)
        is_control = _is_control(character)
        is_suspicious = _is_suspicious(character)
        is_cjk = _is_cjk(character)
        is_ascii_alnum = character.isascii() and character.isalnum()

        if character.isprintable() or character in _LAYOUT_WHITESPACE:
            printable_count += 1
        if is_control:
            control_count += 1
        if is_cjk:
            chinese_count += 1
        if is_ascii_alnum:
            latin_alnum_count += 1
        if is_suspicious:
            suspicious_count += 1
        if _is_natural_language_character(character):
            natural_count += 1
        if (is_cjk or is_ascii_alnum or category[0] in {"L", "N"}) and not is_suspicious:
            meaningful_count += 1

    tokens = _TOKEN_PATTERN.findall(text)
    single_char_tokens = sum(1 for token in tokens if len(token) == 1)
    single_char_token_ratio = single_char_tokens / len(tokens) if tokens else 0.0

    printable_ratio = printable_count / total_chars
    control_ratio = control_count / total_chars
    chinese_ratio = chinese_count / total_chars
    latin_alnum_ratio = latin_alnum_count / total_chars
    suspicious_ratio = suspicious_count / total_chars
    natural_ratio = natural_count / total_chars
    meaningful_ratio = meaningful_count / total_chars

    has_single_char_noise = (
        len(tokens) >= 12
        and single_char_token_ratio >= 0.60
        and (
            control_ratio > OCR_MAX_CONTROL_RATIO
            or suspicious_ratio > OCR_MAX_SUSPICIOUS_RATIO
            or natural_ratio < 0.70
        )
    )

    meaningful_health = min(1.0, meaningful_ratio / 0.35)
    control_health = max(0.0, 1.0 - control_ratio / 0.10)
    suspicious_health = max(0.0, 1.0 - suspicious_ratio / 0.20)
    quality_score = (
        0.25 * printable_ratio
        + 0.30 * natural_ratio
        + 0.20 * meaningful_health
        + 0.15 * control_health
        + 0.10 * suspicious_health
    )
    if replacement_count:
        quality_score -= min(0.25, replacement_count / total_chars * 2.5)
    if has_single_char_noise:
        quality_score -= 0.10
    quality_score = max(0.0, min(1.0, quality_score))

    reasons: list[str] = []
    if meaningful_count < OCR_MIN_TEXT_CHARS:
        reasons.append("low_text")
    if control_ratio > OCR_MAX_CONTROL_RATIO:
        reasons.append("high_control_ratio")
    if suspicious_ratio > OCR_MAX_SUSPICIOUS_RATIO:
        reasons.append("high_suspicious_ratio")
    if printable_ratio < OCR_MIN_PRINTABLE_RATIO:
        reasons.append("low_printable_ratio")
    if natural_ratio < OCR_MIN_NATURAL_LANGUAGE_RATIO:
        reasons.append("low_natural_language_ratio")
    if replacement_count:
        reasons.append("replacement_characters")
    if has_single_char_noise:
        reasons.append("meaningless_single_char_noise")
    if quality_score < OCR_MIN_TEXT_QUALITY_SCORE:
        reasons.append("low_quality_score")

    return {
        "total_chars": total_chars,
        "effective_text_chars": meaningful_count,
        "printable_char_ratio": round(printable_ratio, 6),
        "control_char_ratio": round(control_ratio, 6),
        "chinese_char_ratio": round(chinese_ratio, 6),
        "latin_alnum_ratio": round(latin_alnum_ratio, 6),
        "suspicious_char_ratio": round(suspicious_ratio, 6),
        "natural_language_ratio": round(natural_ratio, 6),
        "replacement_char_count": replacement_count,
        "single_char_token_ratio": round(single_char_token_ratio, 6),
        "has_meaningless_single_char_noise": has_single_char_noise,
        "quality_score": round(quality_score, 6),
        "needs_ocr": bool(reasons),
        "ocr_reasons": reasons,
    }
