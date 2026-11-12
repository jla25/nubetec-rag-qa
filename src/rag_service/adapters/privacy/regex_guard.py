"""Privacy guard based on regular expressions and checksums. No model, no network.

Masks Mexican personal identifiers and contact data in the question BEFORE it is embedded,
sent to the LLM or written to the logs. Only the type travels on (e.g. "[RFC]"); the values
never leave this function.

Order matters: e-mails first (they may contain digits), then CURP before RFC (a CURP starts
like an RFC), then numbers. Numbers are read as runs of digits that may contain spaces, dots,
dashes or parentheses ("55 1234-5678", "(55) 1234 5678"), and classified by digit count:
- 18 digits                         -> [CLABE]   (bank account: always 18 digits)
- 13 to 19 digits passing Luhn      -> [TARJETA] (cards are 13-19 digits with a Luhn check)
- 11 digits                         -> [NSS]     (social security number)
- 10 digits, or 12 starting with 52 -> [TELEFONO] (Mexican number, with or without +52)
Anything else is left as is: dates (8 digits), amounts, or a 16-digit number that fails Luhn.
Each type is reported once, in detection order (EMAIL, CURP, RFC, then numbers).
Known limits, accepted and documented: two numbers separated only by spaces can be read as
one, and names, addresses or free-text personal data are not detected.
"""

import re

from rag_service.domain.models import RedactionResult

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CURP = re.compile(r"\b[A-Z]{4}\d{6}[HM][A-Z]{5}[A-Z0-9]\d\b", re.IGNORECASE)
_RFC = re.compile(r"\b[A-ZÑ&]{3,4}\d{6}[A-Z0-9]{3}\b", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w+])\+?\(?\d[\d\s().-]{7,}\d(?!\w)")


def luhn_valid(digits: str) -> bool:
    """Luhn checksum, used by payment cards."""
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def classify_number(digits: str) -> str | None:
    """Type of a run of digits, or None if it does not look like personal data."""
    length = len(digits)
    if length == 18:
        return "CLABE"
    if 13 <= length <= 19 and luhn_valid(digits):
        return "TARJETA"
    if length == 11:
        return "NSS"
    if length == 10 or (length == 12 and digits.startswith("52")):
        return "TELEFONO"
    return None


class RegexPrivacyGuard:
    """Masks CURP, RFC, NSS, CLABE, cards, e-mails and phone numbers."""

    def redact(self, text: str) -> RedactionResult:
        found: list[str] = []

        def mask(kind: str) -> str:
            if kind not in found:
                found.append(kind)
            return f"[{kind}]"

        text = _EMAIL.sub(lambda _: mask("EMAIL"), text)
        text = _CURP.sub(lambda _: mask("CURP"), text)
        text = _RFC.sub(lambda _: mask("RFC"), text)

        def mask_number(match: re.Match[str]) -> str:
            kind = classify_number(re.sub(r"\D", "", match.group(0)))
            return mask(kind) if kind else match.group(0)

        text = _NUMBER.sub(mask_number, text)
        return RedactionResult(text=text, redactions=found)


class NoopPrivacyGuard:
    """Masks nothing. Only for PRIVACY_GUARD_ENABLED=false (experiments, never production)."""

    def redact(self, text: str) -> RedactionResult:
        return RedactionResult(text=text)
