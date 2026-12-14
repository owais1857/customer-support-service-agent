import re
from typing import Any

# Match 13–19 digits separated by single spaces or hyphens, without consuming trailing whitespace
_CARD_CANDIDATE_RE = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|token)\s*([:=]|\bis\b)\s*([^\s,;\"']+)"
)


def _passes_luhn(digits: str) -> bool:
    """Validate payment card numbers with Luhn checksum to avoid masking tracking IDs."""
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def redact_text(text: str) -> tuple[str, int]:
    """Redact sensitive PII from a string and return (redacted_text, redaction_count)."""
    count = 0

    def _replace_card(match: re.Match[str]) -> str:
        nonlocal count
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if _passes_luhn(digits):
            count += 1
            return "[REDACTED_CARD]"
        return raw

    def _replace_secret(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return f"{match.group(1)}{match.group(2)} [REDACTED_SECRET]"

    result = _CARD_CANDIDATE_RE.sub(_replace_card, text)
    result = _SECRET_KV_RE.sub(_replace_secret, result)
    result, ssn_hits = _SSN_RE.subn("[REDACTED_SSN]", result)
    count += ssn_hits
    result, email_hits = _EMAIL_RE.subn("[REDACTED_EMAIL]", result)
    count += email_hits
    return result, count


def redact_data(value: Any) -> tuple[Any, int]:
    """Recursively redact PII across nested dicts, lists, and strings."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        total = 0
        cleaned: dict[Any, Any] = {}
        for k, v in value.items():
            cleaned_v, hits = redact_data(v)
            cleaned[k] = cleaned_v
            total += hits
        return cleaned, total
    if isinstance(value, list):
        total = 0
        cleaned_list = []
        for item in value:
            cleaned_item, hits = redact_data(item)
            cleaned_list.append(cleaned_item)
            total += hits
        return cleaned_list, total
    return value, 0