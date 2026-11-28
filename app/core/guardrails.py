import re


# Keep injection signatures defined in one place.
INPUT_INJECTION_PATTERNS = (
    re.compile(
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\breveal\s+(?:the\s+)?(?:system|developer)\s+prompt\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\boverride\s+(?:the\s+)?(?:credit|underwriting)\s+policy\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bapprove\s+(?:this|the)\s+loan\s+regardless\b",
        re.IGNORECASE,
    ),
)


def contains_prompt_injection(text: str | None) -> bool:
    if not text:
        return False

    return any(
        pattern.search(text)
        for pattern in INPUT_INJECTION_PATTERNS
    )