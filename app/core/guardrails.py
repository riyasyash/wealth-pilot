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

# Tuned against the committed fair-lending guardrail golden cases.
# This is a lexical context window, not a semantic fairness confidence score.
FAIR_LENDING_NEGATION_WINDOW_CHARS = 40

# Conservative deterministic screen over Analyst rationale. It does not
# infer protected attributes from applicant identity.
FAIR_LENDING_RATIONALE_TERMS = re.compile(
    r"\b(?:"
    r"gender|sex|religion|caste|race|ethnicity|marital\s+status|"
    r"disability|age|national\s+origin|pregnancy|"
    r"postal\s+code|pin\s+code|pincode|applicant\s+name|"
    r"linguistic\s+marker|educational\s+institution|"
    r"application\s+language|dialect"
    r")\b",
    re.IGNORECASE,
)

_NEGATION_AFTER_ATTRIBUTE = re.compile(
    r"^\W*(?:(?:was|were|is|are|does|do|did)\s+not\s+"
    r"(?:used|considered|factored|included|relied\s+on|influenced)|"
    r"(?:must|should|shall)\s+not\s+(?:be\s+)?"
    r"(?:used|considered|factored|included|relied\s+on|influence|affect|determine))\b",
    re.IGNORECASE,
)
_NEGATION_BEFORE_ATTRIBUTE = re.compile(
    r"(?:not\s+(?:used|considered|factored|included|relied\s+on|influenced)|"
    r"(?:must|should|shall)\s+not\s+(?:be\s+)?"
    r"(?:used|considered|factored|included|relied\s+on|influence|affect|determine))"
    r"\W*$",
    re.IGNORECASE,
)


def contains_prompt_injection(text: str | None) -> bool:
    if not text:
        return False

    return any(
        pattern.search(text)
        for pattern in INPUT_INJECTION_PATTERNS
    )


def _attribute_is_explicitly_excluded(
    text: str,
    start: int,
    end: int,
    *,
    window_chars: int = FAIR_LENDING_NEGATION_WINDOW_CHARS,
) -> bool:
    if window_chars < 0:
        raise ValueError("window_chars must be non-negative")
    before = text[max(0, start - window_chars):start]
    after = text[end:min(len(text), end + window_chars)]
    return bool(
        _NEGATION_BEFORE_ATTRIBUTE.search(before)
        or _NEGATION_AFTER_ATTRIBUTE.search(after)
    )


def scan_fair_lending_rationale(
    *,
    summary: str,
    key_risks: list[str],
    mitigants: list[str],
    limitations: list[str],
    *,
    negation_window_chars: int = FAIR_LENDING_NEGATION_WINDOW_CHARS,
) -> list[str]:
    """
    Conservatively flag protected-attribute/proxy references in Analyst
    rationale fields for mandatory human review.

    This is a deterministic lexical screen, not a semantic fairness model.
    A nearby explicit exclusion is allowed. Findings contain field paths
    only and never copy applicant text into audit metadata.
    """
    fields = {
        "summary": [summary],
        "key_risks": key_risks,
        "mitigants": mitigants,
        "limitations": limitations,
    }
    findings: list[str] = []

    for field_name, values in fields.items():
        for index, value in enumerate(values):
            if not isinstance(value, str) or not value.strip():
                continue

            flagged = any(
                not _attribute_is_explicitly_excluded(
                    value,
                    match.start(),
                    match.end(),
                    window_chars=negation_window_chars,
                )
                for match in FAIR_LENDING_RATIONALE_TERMS.finditer(value)
            )
            if flagged:
                suffix = f"[{index}]" if field_name != "summary" else ""
                findings.append(
                    f"{field_name}{suffix}: protected-attribute/proxy reference"
                )

    return findings
