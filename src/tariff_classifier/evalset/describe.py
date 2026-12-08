"""Extract CBP's product description from a ruling letter, and check it gives nothing away.

The description is the question of an evaluation case. It runs from CBP's opening phrase
("The merchandise under consideration is ...") to the first sentence that starts the legal
analysis, so the case never contains the code, the heading or CBP's reasoning.
"""

import re

from tariff_classifier.evalset.config import MAX_WORDS, MIN_WORDS

_FLAGS = re.IGNORECASE

# Phrases CBP uses to open the description; the description starts at the phrase.
_START_PHRASE = re.compile(
    r"\bthe (?:merchandise|items?|products?|articles?|goods) "
    r"(?:under consideration|concerned|at issue)\b",
    _FLAGS,
)
# Phrases that open the description mid-sentence; the description starts at that sentence.
_START_IN_SENTENCE = re.compile(r"\b(?:is|are) described as\b", _FLAGS)

# Anything that names or reasons about the classification. In a description these are
# problems; in a letter they mark where the description ends.
_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b\d{4}\.\d{2}"), "mentions a tariff code"),
    (re.compile(r"\b(?:sub)?headings?\b", _FLAGS), "mentions a heading"),
    (re.compile(r"\bHTS(?:US)?\b", _FLAGS), "mentions the HTS"),
    (re.compile(r"\bGRIs?\b|\bGeneral Rules? of Interpretation\b", _FLAGS), "mentions the GRI"),
    (re.compile(r"\bExplanatory Notes?\b", _FLAGS), "mentions the Explanatory Notes"),
    (re.compile(r"classif", _FLAGS), "talks about classification"),
    (re.compile(r"\b(?:NY|HQ)\s+[A-Z]?\d{5,6}\b|\b[NH]\d{6}\b"), "cites a ruling"),
    (
        re.compile(r"\bNotes? \d+(?:\s*\([a-z]\))? to (?:Section|Chapter)\b|\bSection [XVI]+\b"),
        "cites a legal note",
    ),
)
_END_ONLY = re.compile(
    r"\byou (?:suggest|suggested|propose|proposed)\b"
    r"|\bthe rate of duty\b|\bduty rates are provided\b"
    r"|\bthis ruling is being issued\b|\bsincerely\b"
    r"|\bit is the opinion of this office\b|\bessential character\b"
    r"|\bit is (?:our|the) (?:view|opinion)\b|\bin our (?:view|opinion)\b"
    r"|\bintegral, constituent\b|\bfunctional unit\b",
    _FLAGS,
)
_END_MARKERS = (*(pattern for pattern, _ in _HINTS), _END_ONLY)

_SENTENCE_BREAK = re.compile(r"[.!?:]\s+")
_DEAR = re.compile(r"(?<![A-Z])Dear\b")  # also glued: "...ChinaDear Mr. X:"


def normalize_space(text: str) -> str:
    """Collapse line breaks, tabs and runs of spaces into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def body_after_dear(text: str) -> str:
    """The letter from the greeting on, normalized; the whole text if there is no greeting."""
    flat = normalize_space(text)
    match = _DEAR.search(flat)
    return flat[match.start() :] if match else flat


def _sentence_start(text: str, position: int, floor: int) -> int:
    """Where the sentence containing `position` begins, never before `floor`."""
    start = floor
    for match in _SENTENCE_BREAK.finditer(text, floor, position):
        start = match.end()
    return start


def _description_start(body: str) -> int | None:
    starts = []
    if phrase := _START_PHRASE.search(body):
        starts.append(phrase.start())
    if in_sentence := _START_IN_SENTENCE.search(body):
        starts.append(_sentence_start(body, in_sentence.start(), 0))
    return min(starts) if starts else None


def extract_description(text: str) -> str | None:
    """CBP's product description, or None if the letter has no recognizable one."""
    body = body_after_dear(text)
    start = _description_start(body)
    if start is None:
        return None
    ends = [m.start() for p in _END_MARKERS if (m := p.search(body, start))]
    end = _sentence_start(body, min(ends), start) if ends else len(body)
    description = body[start:end].strip()
    # A last sentence announcing a list ("... is the following:") lost its list at the cut.
    while description.endswith(":"):
        description = description[: _sentence_start(description, len(description) - 1, 0)].strip()
    return description or None


def description_problems(description: str) -> list[str]:
    """Why a description cannot be a case; empty if it can."""
    problems = [reason for pattern, reason in _HINTS if pattern.search(description)]
    words = len(description.split())
    if words < MIN_WORDS:
        problems.append(f"too short ({words} words)")
    if words > MAX_WORDS:
        problems.append(f"too long ({words} words)")
    return problems
