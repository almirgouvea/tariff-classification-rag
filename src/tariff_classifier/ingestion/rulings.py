"""Split a CBP New York ruling letter into the parts worth searching.

NY rulings follow a fixed template: header (number, date, reference, TARIFF NO.), address
block, "RE:" line, greeting, the facts, the legal analysis, the holding ("The applicable
subheading for ... will be ..."), then boilerplate (duty rates, Part 177, the specialist's
contact) and the signature. Only the facts (`description`), the reasoning (`analysis`) and
the conclusion (`holding`) are kept; the header, the addressee, the boilerplate and the
signature never reach the index. The "RE:" subject is kept apart, to label every chunk.

Each line is read sentence by sentence, because CROSS stores some letters with the whole body
on one line; consecutive sentences of one line that land in the same section are joined back
into a paragraph. A letter without a recognizable holding is kept whole as
`description` and marked `recognized=False`, so it is counted, never silently dropped.
"""

import re

from pydantic import BaseModel, ConfigDict

_DEAR = re.compile(r"(?<![A-Z])Dear\b")
# The greeting ends at its colon, or at the line break when the colon is missing.
_GREETING_END = re.compile(r"[:\r\n]")
_GREETING_MAX = 80
_RE_LINE = re.compile(r"RE:|\b[Rr]e:")
_LINES = re.compile(r"[\r\n]+")
_CONTINUATION = re.compile(r"[a-z]")
_SENTENCE_END = re.compile(r"[.!?:;][\"'\u201d)]*$")
# A sentence ends at . ! or ?, possibly followed by a closing quote or parenthesis; after a
# closing quote the space is sometimes missing ("will be Free.\u201dThe applicable ...").
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])|(?<=[.!?][\"'\u201d)])\s*(?=[A-Z(])")
# Some recent rulings lose the space after a period ("ruling.The merchandise"). A period
# after a lowercase letter or digit, followed by a capitalized word, is a break even then;
# "U.S.Market" (uppercase before the period) and "1.5" (no capital after it) are not.
_GLUED_BREAK = re.compile(r"(?<=[a-z0-9)]\.)(?=[A-Z][a-z])")
# A sentence break right after one of these is not a break.
_ABBREVIATIONS = (
    "U.S.",
    "No.",
    "Nos.",
    "i.e.",
    "e.g.",
    "Inc.",
    "Co.",
    "Corp.",
    "Ltd.",
    "Mr.",
    "Ms.",
    "Mrs.",
    "Dr.",
    "St.",
    "Fig.",
    "approx.",
    "v.",
)

_CLOSING = re.compile(
    r"(?:Duty rates are provided|The holding set forth above|This ruling is being issued"
    r"|A copy of the ruling|If you have any questions|Sincerely)",
    re.IGNORECASE,
)
_DROPPED_START = re.compile(
    r"(?:In your letter dated|This is in response to your letter"
    r"|The rate of duty|The general rate of duty"
    # The request opener ("..., you requested a ruling on behalf of your client, X") names
    # the importer and says nothing about the product. Its date part sits on its own line.
    r"|,?\s*you (?:have )?requested an? (?:tariff classification )?ruling)",
    re.IGNORECASE,
)
# Referrals to other agencies or offices (admissibility, FDA, FCC): non-tariff matters, out of
# scope, and they carry addresses and phone numbers.
_REFERRAL = re.compile(
    r"\b(?:may|can) be obtained\b|\bby calling\b|\bWeb ?site\b|www\.|https?://"
    r"|\byou may write to\b",
    re.IGNORECASE,
)
# A line that is only a date: what is left of "In your letter dated" split over lines.
_DATE_ONLY = re.compile(
    r"(?:January|February|March|April|May|June|July|August|September|October|November"
    r"|December)\s+\d{1,2},\s+\d{4}\.?",
)
# Duty rates and surcharge notices: the product classifies goods; rates are out of scope, and
# these sentences carry no classification reasoning.
_DUTY_NOTICE = re.compile(
    r"cited above are current as of|\bduty rate will be\b|\bad valorem rate of duty\b"
    r"|\bexcepted subheading\b|^(?:At )?the time of entry\b|\bPresidential proclamation\b"
    r"|\badditional (?:tariffs|duties)\b|\bReciprocal Tariffs\b"
    r"|^At this time,? (?:products|your product)\b",
    re.IGNORECASE,
)
# Fewer words than this is a fragment of a sentence broken across lines ("At", "of duty."),
# except CBP's verdict on the requester's suggested code, which must stay with it.
_MIN_WORDS = 3
_VERDICT = re.compile(r"We (?:dis)?agree\.?", re.IGNORECASE)
# Section 301 and other chapter 99 surcharges: out of scope for classification.
_CHAPTER_99 = re.compile(r"\bChapter 99\b|\b99\d\d\.\d\d", re.IGNORECASE)
_HOLDING = re.compile(
    r"applicable subheading|will be classified|is classifiable|are classifiable", re.IGNORECASE
)
# Where a holding glued to boilerplate starts.
_HOLDING_START = re.compile(
    r"(?:\b(?:As such|Accordingly|Therefore|Thus|Consequently),\s+)?\bthe applicable subheading",
    re.IGNORECASE,
)
_ANALYSIS = re.compile(
    r"\bGRIs?\b|General Rules? of Interpretation|Explanatory Notes?|\b(?:sub)?headings?\b"
    r"|classif",
    re.IGNORECASE,
)


class RulingSections(BaseModel):
    model_config = ConfigDict(frozen=True)

    subject: str
    description: tuple[str, ...]
    analysis: tuple[str, ...]
    holding: tuple[str, ...]
    recognized: bool


def _clean(text: str) -> str:
    """Printable characters only (CROSS leaves U+FFFD after "RE:"), single-spaced."""
    printable = "".join(ch if ch.isprintable() else " " for ch in text).replace("�", " ")
    return " ".join(printable.split())


def split_sentences(text: str) -> list[str]:
    pieces = _SENTENCE_BREAK.split(text)
    merged: list[str] = []
    for piece in pieces:
        if merged and merged[-1].endswith(_ABBREVIATIONS):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return [part for sentence in merged for part in _GLUED_BREAK.split(sentence)]


def _joined_lines(body: str) -> list[str]:
    """The body's lines, with a sentence broken across lines put back together.

    A line continues the previous one when the previous one does not end a sentence and the
    line starts with a lowercase letter ("inside the XRANGE" / "lithium-ion battery pack").
    """
    lines: list[str] = []
    for raw in _LINES.split(body):
        line = _clean(raw)
        if not line:
            continue
        if lines and _CONTINUATION.match(line) and not _SENTENCE_END.search(lines[-1]):
            lines[-1] = f"{lines[-1]} {line}"
        else:
            lines.append(line)
    return lines


def _sentences_by_line(body: str) -> list[tuple[int, str]]:
    """Every sentence of the body, tagged with the line it came from."""
    tagged = []
    for index, line in enumerate(_joined_lines(body)):
        for sentence in split_sentences(_clean(line)):
            if cleaned := _clean(sentence):
                tagged.append((index, cleaned))
    return tagged


def _subject(head: str) -> str:
    match = _RE_LINE.search(head)
    return _clean(head[match.end() :]) if match else ""


def _dropped(sentence: str) -> bool:
    return bool(
        _DROPPED_START.match(sentence)
        or _DATE_ONLY.fullmatch(sentence)
        or _DUTY_NOTICE.search(sentence)
        or (len(sentence.split()) < _MIN_WORDS and not _VERDICT.fullmatch(sentence))
        or _CHAPTER_99.search(sentence)
        or _REFERRAL.search(sentence)
    )


def _body_sentences(tagged: list[tuple[int, str]]) -> list[tuple[int, str]]:
    kept = []
    for line, sentence in tagged:
        if _CLOSING.match(sentence):
            break
        if _dropped(sentence) and _HOLDING.search(sentence):
            # A holding glued to boilerplate with no sentence break ("...ad valorem The
            # applicable subheading..."): keep the holding, drop what comes before it.
            start = _HOLDING_START.search(sentence)
            if start is None:
                continue
            sentence = sentence[start.start() :]
            if _DROPPED_START.match(sentence):
                continue
        elif _dropped(sentence):
            continue
        kept.append((line, sentence))
    return kept


def _paragraphs(labelled: list[tuple[int, str, str]], label: str) -> tuple[str, ...]:
    """Consecutive sentences of one line and one label, joined back into a paragraph."""
    paragraphs: list[str] = []
    previous: tuple[int, str] | None = None
    for line, own_label, sentence in labelled:
        if own_label == label and previous == (line, label):
            paragraphs[-1] = f"{paragraphs[-1]} {sentence}"
        elif own_label == label:
            paragraphs.append(sentence)
        previous = (line, own_label)
    return tuple(paragraphs)


def split_ruling(text: str) -> RulingSections:
    greeting = _DEAR.search(text)
    if greeting is None:
        head, body = "", text
    else:
        end = _GREETING_END.search(text, greeting.end(), greeting.end() + _GREETING_MAX)
        head = text[: greeting.start()]
        body = text[end.end() :] if end else text[greeting.end() :]
    sentences = _body_sentences(_sentences_by_line(body))
    subject = _subject(head)

    recognized = any(_HOLDING.search(sentence) for _, sentence in sentences)
    labelled: list[tuple[int, str, str]] = []
    in_description = True
    for line, sentence in sentences:
        if not recognized:
            labelled.append((line, "description", sentence))
            continue
        is_holding = bool(_HOLDING.search(sentence))
        if in_description and not is_holding and not _ANALYSIS.search(sentence):
            labelled.append((line, "description", sentence))
            continue
        in_description = False
        labelled.append((line, "holding" if is_holding else "analysis", sentence))
    return RulingSections(
        subject=subject,
        description=_paragraphs(labelled, "description"),
        analysis=_paragraphs(labelled, "analysis"),
        holding=_paragraphs(labelled, "holding"),
        recognized=recognized,
    )
