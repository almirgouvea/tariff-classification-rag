"""Find the requester's names in a ruling letter, replace them in the description, and
refuse to publish a description that still contains one.

Terms come from the address block, the greeting and "on behalf of ...". When a company
name is also the product brand, it is still redacted: losing a little product detail is
better than publishing who asked. Company names are matched in full and by their
distinctive words, so "Acme Widgets Inc." also catches a bare "Acme".

A word that other requesters' descriptions use often ("audio", "cable", "light") is a
product word, not a name: it is never a term on its own, only inside a longer name. The
surname in the greeting is always a term.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

from tariff_classifier.evalset.config import COMMON_WORD_RULINGS, REQUESTER_KEY_LETTERS

REDACTION = "[requester]"

_MIN_TERM_LETTERS = 3

_LEGAL_FORMS = frozenset(
    [
        "inc",
        "incorporated",
        "llc",
        "ltd",
        "limited",
        "co",
        "corp",
        "corporation",
        "company",
        "gmbh",
        "sa",
        "bv",
        "nv",
        "plc",
        "lp",
        "llp",
        "ag",
        "srl",
        "spa",
        "pte",
        "pty",
        "kg",
        "kk",
    ]
)
_HONORIFICS = frozenset(
    ["mr", "mrs", "ms", "miss", "dr", "sir", "madam", "sirs", "gentlemen", "attn", "attention"]
)
# Words that describe many companies, plus countries that end address blocks. A term made
# only of these would redact ordinary product words ("electronics", "made in Korea").
_GENERIC_WORDS = frozenset(
    [
        "electronics",
        "electronic",
        "electric",
        "electrical",
        "international",
        "technology",
        "technologies",
        "tech",
        "group",
        "associates",
        "trading",
        "industries",
        "industrial",
        "usa",
        "america",
        "american",
        "global",
        "products",
        "enterprises",
        "enterprise",
        "holdings",
        "imports",
        "import",
        "export",
        "exports",
        "logistics",
        "customs",
        "brokers",
        "broker",
        "services",
        "service",
        "solutions",
        "systems",
        "manufacturing",
        "supply",
        "supplies",
        "your",
        "client",
        "clients",
        "the",
        "and",
        "of",
        "for",
        "our",
        "china",
        "taiwan",
        "korea",
        "south",
        "north",
        "japan",
        "vietnam",
        "viet",
        "nam",
        "hong",
        "kong",
        "canada",
        "mexico",
        "germany",
        "india",
        "thailand",
        "malaysia",
        "singapore",
        "united",
        "states",
        "kingdom",
        "republic",
        "philippines",
        "indonesia",
        "israel",
        "italy",
        "france",
        "spain",
        "netherlands",
    ]
)
_STOP_WORDS = _LEGAL_FORMS | _HONORIFICS | _GENERIC_WORDS

_WORD = re.compile(r"[^\W\d_][\w'&-]*")
_LINE_OR_GAP = re.compile(r"\r\n|\r|\n|[ \t]{2,}")
_HEADER = re.compile(
    r"TARIFF NO\.?:[ \t]*(?:[\d.]+[ \t]*[;,]?[ \t]*)*|CATEGORY:[ \t]*\w+|CLA-2-\S+",
    re.IGNORECASE,
)
# No leading \b: some letters glue blocks together ("...JapanRE:", "...ChinaDear Mr. X:").
_RE_LINE = re.compile(r"RE:|\b[Rr]e:")
_DEAR = re.compile(r"(?<![A-Z])Dear\s+([^:,\r\n]{1,80})[:,]")
_GLUED = re.compile(r"(?<=[a-z])(?=[A-Z])")
_BEHALF = re.compile(r"\bon behalf of\s+(?:your\s+client,\s*)?([^,.;\r\n]{1,80})", re.IGNORECASE)


def _key(word: str) -> str:
    return word.strip(".,'").lower()


def _name_terms(name: str, common: frozenset[str], *, person: bool = False) -> set[str]:
    """The name, its distinctive part, and each distinctive word that is not a common word."""
    name = name.strip(" ,;:")
    words = _WORD.findall(name)
    distinctive = [w for w in words if _key(w) not in _STOP_WORDS]
    if not any(len(w) >= _MIN_TERM_LETTERS for w in distinctive):  # e.g. "Sir or Madam"
        return set()
    singles = {
        w for w in distinctive if len(w) >= _MIN_TERM_LETTERS and (person or _key(w) not in common)
    }
    terms = set(singles)
    for phrase, n_words in ((name, len(words)), (" ".join(distinctive), len(distinctive))):
        if n_words > 1 or phrase in singles:
            terms.add(phrase)
    return {t for t in terms if len(t) >= _MIN_TERM_LETTERS}


def _address_block(text: str) -> str:
    """The text between the letter header and "RE:"."""
    re_line = _RE_LINE.search(text)
    if re_line is None:
        return ""
    start = max((m.end() for m in _HEADER.finditer(text, 0, re_line.start())), default=0)
    return text[start : re_line.start()]


def _address_segments(block: str) -> list[str]:
    """Digit-free lines of the address block (street and zip lines dropped)."""
    segments = (s.strip() for s in _LINE_OR_GAP.split(block))
    return [s for s in segments if s and not any(ch.isdigit() for ch in s)]


def _block_name(block: str) -> str:
    """The address block up to its first digit, with glued words split ("RoeAcme"). Used
    when the address is one line, or has no separators at all."""
    head = re.split(r"\d", block, maxsplit=1)[0]
    return _GLUED.sub(" ", " ".join(head.split()))


def _has_legal_form(segment: str) -> bool:
    return any(_key(w) in _LEGAL_FORMS for w in segment.replace(".", " ").split())


def requester_terms(text: str, common: frozenset[str] = frozenset()) -> frozenset[str]:
    """Names of the people and company who asked for the ruling, as they may appear."""
    terms: set[str] = set()
    block = _address_block(text)
    for index, segment in enumerate(_address_segments(block)):
        # The first two lines are the addressee and the company; later digit-free lines
        # are usually a city or a country, unless they carry a legal form.
        if index < 2 or _has_legal_form(segment):
            terms |= _name_terms(segment, common)
    if not terms:
        terms |= _name_terms(_block_name(block), common)
    if dear := _DEAR.search(text):
        terms |= _name_terms(dear.group(1), common, person=True)
    for behalf in _BEHALF.finditer(text):
        terms |= _name_terms(behalf.group(1), common)
    return frozenset(terms)


def _person_words(text: str) -> set[str]:
    """Lowercase words of the person the letter addresses: the "Dear" name, the address line
    holding it (unless that line carries a legal form) and, in a one-line address block,
    every word up to the surname."""
    dear = _DEAR.search(text)
    person = {_key(w) for w in _WORD.findall(dear.group(1))} if dear else set()
    block = _address_block(text)
    for segment in _address_segments(block)[:2]:
        line = {_key(w) for w in _WORD.findall(segment)}
        if line & person and not _has_legal_form(segment):
            person |= line
    words = [_key(w) for w in _WORD.findall(_block_name(block))]
    hits = [i for i, w in enumerate(words) if w in person]
    if hits:
        person |= set(words[: hits[0] + 1])
    return person


def requester_keys(text: str, terms: frozenset[str]) -> frozenset[str]:
    """The requester terms that name the company, not the person: what links rulings of one
    requester. First names like "Thomas" would chain unrelated requesters."""
    person = _person_words(text)
    return frozenset(t for t in terms if " " not in t and _key(t) not in person)


def common_words(
    described: Iterable[tuple[str, frozenset[str]]], min_rulings: int = COMMON_WORD_RULINGS
) -> frozenset[str]:
    """Lowercase words found in the descriptions of at least `min_rulings` rulings, counting
    a ruling only if the word is not part of that ruling's own requester terms."""
    counts: Counter[str] = Counter()
    for description, terms in described:
        own = {_key(w) for term in terms for w in _WORD.findall(term)}
        counts.update({_key(w) for w in _WORD.findall(description)} - own)
    return frozenset(word for word, n in counts.items() if n >= min_rulings)


_SPLITTABLE_LETTERS = 6


def _word_pattern(word: str) -> str:
    """A long word also matches with a space or hyphen inside: "Lightspeed", "Light Speed"."""
    if len(word) < _SPLITTABLE_LETTERS or not word.isalpha():
        return re.escape(word)
    return r"[\s-]?".join(re.escape(ch) for ch in word)


def _pattern(term: str) -> re.Pattern[str]:
    body = r"\s+".join(_word_pattern(part) for part in term.split())
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def redact(description: str, terms: frozenset[str]) -> str:
    """Replace every term, longest first, case-insensitively and as whole words."""
    for term in sorted(terms, key=lambda t: (-len(t), t)):
        description = _pattern(term).sub(REDACTION, description)
    return description


def leftover_terms(description: str, terms: frozenset[str]) -> list[str]:
    """Terms still present in the description. The publication gate requires none."""
    return sorted(t for t in terms if _pattern(t).search(description))


def requester_groups(
    terms: Mapping[str, frozenset[str]], min_letters: int = REQUESTER_KEY_LETTERS
) -> dict[str, frozenset[str]]:
    """Each ruling mapped to every ruling linked to it by a shared one-word requester term of
    at least `min_letters` letters (short words like "Roe" or "Kim" are too ambiguous)."""
    by_word: dict[str, list[str]] = defaultdict(list)
    for number in sorted(terms):
        for term in terms[number]:
            if " " not in term and len(term) >= min_letters:
                by_word[term.lower()].append(number)
    parent = {n: n for n in terms}

    def root(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for numbers in by_word.values():
        for other in numbers[1:]:
            parent[root(other)] = root(numbers[0])
    members: dict[str, set[str]] = defaultdict(set)
    for n in terms:
        members[root(n)].add(n)
    return {n: frozenset(members[root(n)]) for n in terms}
