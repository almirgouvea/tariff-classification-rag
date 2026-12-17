"""Render the static demo page from recorded answers (offline, no keys).

Every recorded value is escaped with `html.escape`: ruling passages and model output are data,
never markup (the stage-12 XSS rule). The page has no JavaScript, and its CSP allows no script,
font, or remote resource. Links go only to the repository and to CBP ruling pages rebuilt from
a validated ruling number, never to a URL taken from recorded data. The numbers in the header
come from the committed test run, so they always match the published results.
"""

from collections.abc import Mapping
from html import escape
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel

from tariff_classifier.agent.tools import RULING_NUMBER
from tariff_classifier.api.schemas import Citation
from tariff_classifier.demo.record import RecordedExample, Recording

REPO_URL: Final = "https://github.com/almirgouvea/tariff-classification-rag"
PREDICTIONS_URL: Final = (
    f"{REPO_URL}/blob/main/evals/runs/20261215-195519-rag-vector-test/predictions.jsonl"
)
RULING_URL: Final = "https://rulings.cbp.gov/ruling/{ref}"
CSP: Final = "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:"
METRICS_PATH: Final = Path("evals/runs/20261215-195519-rag-vector-test/metrics.json")

ABSTAIN_REASONS: Final = {
    "out_of_scope": "outside chapter 85",
    "invalid_code": "no valid HTS code",
    "refused": "the model declined",
    "unparsable": "unreadable answer",
}


class Headline(BaseModel):
    cases: int
    accuracy_6: float
    low_6: float
    high_6: float
    abstention: float
    cost_mean_usd: float
    latency_median_s: float


def headline(metrics: Mapping[str, Any]) -> Headline:
    six = metrics["accuracy"]["6"]
    return Headline(
        cases=six["n"],
        accuracy_6=six["rate"],
        low_6=six["low"],
        high_6=six["high"],
        abstention=metrics["abstention"]["rate"],
        cost_mean_usd=metrics["cost_mean_usd"],
        latency_median_s=metrics["latency_median_s"],
    )


def _e(text: object) -> str:
    return escape(str(text), quote=True)


def _pct(rate: float) -> str:
    return f"{rate * 100:.0f}%"


def _ruling_link(ref: str, text: str | None = None) -> str:
    """A link to CBP for a valid ruling number; plain escaped text otherwise."""
    label = _e(text if text is not None else ref)
    if RULING_NUMBER.fullmatch(ref):
        return f'<a href="{_e(RULING_URL.format(ref=ref))}">{label}</a>'
    return f"<span>{label}</span>"


def _code(code: str) -> str:
    """The code with its heading set apart: 8544 | .49.3080."""
    head, rest = code[:4], code[4:]
    return f'<span class="code"><b>{_e(head)}</b>{_e(rest)}</span>'


def _reason(item: RecordedExample) -> str:
    reason = item.answer.abstain_reason or ""
    return ABSTAIN_REASONS.get(reason, reason.replace("_", " "))


def _rulings_count(item: RecordedExample) -> str:
    n = len(item.answer.citations)
    return "no ruling cited" if n == 0 else f"{n} ruling{'s' if n > 1 else ''} cited"


def _card(item: RecordedExample) -> str:
    a = item.answer
    if a.code is None:
        body = (
            f'<span class="abstain">Abstained: {_e(_reason(item))}</span>'
            '<span class="verdict">Right call: CBP classified it outside chapter 85</span>'
        )
    else:
        duty = a.hts.general_rate if a.hts and a.hts.general_rate else "not listed"
        body = (
            f"{_code(a.code)}"
            '<span class="verdict">Same code as CBP</span>'
            f'<span class="meta">Duty {_e(duty)}, {_e(_rulings_count(item))}</span>'
        )
    return (
        f'<li><a class="card" href="#ex-{_e(item.id)}">'
        f'<span class="card-title">{_e(item.title)}</span>{body}</a></li>'
    )


def _citation(citation: Citation) -> str:
    if citation.passages:
        passages = "".join(f"<blockquote>{_e(p)}</blockquote>" for p in citation.passages)
    else:
        passages = '<p class="quiet">No passage retrieved from this ruling.</p>'
    return f'<li><p class="ruling">Ruling {_ruling_link(citation.ruling)}</p>{passages}</li>'


def _detail(item: RecordedExample) -> str:
    a = item.answer
    cost = f"${a.cost_usd:.5f}" if a.cost_usd is not None else "not recorded"
    seconds = f"{a.latency_ms / 1000:.1f} s"
    if a.code is None:
        answer_rows = (
            f"<dt>Answer</dt><dd>Abstained: {_e(_reason(item))}</dd>"
            f"<dt>CBP ruling</dt><dd>{_ruling_link(item.id)}: outside chapter 85. "
            "Abstaining was the right call.</dd>"
        )
    else:
        hts_line = _e(a.hts.description) if a.hts else "HTS line not found"
        duty = _e(a.hts.general_rate) if a.hts and a.hts.general_rate else "not listed"
        answer_rows = (
            f"<dt>Suggested code</dt><dd>{_code(a.code)}</dd>"
            f"<dt>HTS line</dt><dd>{hts_line}</dd>"
            f"<dt>General duty rate</dt><dd>{duty}</dd>"
            f"<dt>CBP ruling</dt><dd>{_ruling_link(item.id)}: "
            f"{_e(item.expected_code or '')}. Same code as CBP.</dd>"
        )
    if a.citations:
        cited = '<ul class="citations">' + "".join(_citation(c) for c in a.citations) + "</ul>"
    else:
        cited = '<p class="quiet">It cited no ruling.</p>'
    return (
        f'<section id="ex-{_e(item.id)}" class="detail">'
        f"<h2>{_e(item.title)}</h2>"
        f'<p class="description">{_e(item.description)}</p>'
        f"<dl>{answer_rows}<dt>Cost and time</dt><dd>{_e(cost)}, {_e(seconds)}</dd></dl>"
        f"<h3>Rulings it cited, with the passages it read</h3>{cited}"
        '<p><a href="#top">Back to all examples</a></p>'
        "</section>"
    )


STYLE: Final = """
:root {
  --paper: #f6f8fa; --ink: #18212d; --form-blue: #1f3a5f; --muted: #576373;
  --rule: #d3d9e1; --match: #23704a; --abstain: #8a5a00; --target: #e9eff7;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
body {
  margin: 0; background: var(--paper); color: var(--ink);
  font: 1.0625rem/1.6 Charter, "Bitstream Charter", "Sitka Text", Cambria, Georgia, serif;
}
main, header, footer { max-width: 68rem; margin: 0 auto; padding: 0 1.25rem; }
header { padding-top: 3rem; }
header::after { content: ""; display: block; margin-top: 1.5rem;
  border-bottom: 2px solid var(--form-blue); }
h1 { font-size: 2.25rem; line-height: 1.15; margin: 0 0 .75rem; color: var(--form-blue); }
.lede { max-width: 42rem; margin: 0 0 .75rem; font-size: 1.1875rem; }
.numbers { max-width: 46rem; margin: 0; color: var(--muted); }
a { color: var(--form-blue); text-underline-offset: .15em; }
a:focus-visible { outline: 3px solid var(--form-blue); outline-offset: 2px; }
.gallery { list-style: none; padding: 0; margin: 2rem 0 3rem; display: grid; gap: 1rem;
  grid-template-columns: repeat(auto-fill, minmax(15.5rem, 1fr)); }
.card { display: flex; flex-direction: column; gap: .35rem; height: 100%; padding: 1rem 1.1rem;
  background: #fff; border: 1px solid var(--rule); border-left: 4px solid var(--match);
  text-decoration: none; color: var(--ink); }
.card:hover { border-color: var(--form-blue); border-left-color: var(--match); }
.card-title { font-weight: 700; line-height: 1.3; }
.code { font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: 1.5rem;
  font-variant-numeric: tabular-nums; letter-spacing: .02em; color: var(--form-blue); }
.code b { font-weight: 700; }
.verdict { color: var(--match); font-weight: 600; }
.abstain { color: var(--abstain); font-weight: 700; }
.meta, .quiet { color: var(--muted); font-size: .9375rem; }
.detail { background: #fff; border: 1px solid var(--rule); padding: 1.5rem 1.5rem 1rem;
  margin-bottom: 1.5rem; scroll-margin-top: 1rem; }
.detail:target { background: var(--target); border-color: var(--form-blue); }
.detail h2 { margin: 0 0 .75rem; font-size: 1.5rem; color: var(--form-blue); }
.detail h3 { font-size: 1.0625rem; margin: 1.5rem 0 .5rem; }
.description { max-width: 46rem; }
dl { display: grid; grid-template-columns: 11rem 1fr; gap: .4rem 1rem; margin: 1rem 0; }
dt { color: var(--muted); }
dd { margin: 0; overflow-wrap: anywhere; }
.citations { list-style: none; padding: 0; margin: 0; }
.ruling { margin: .75rem 0 .25rem; font-weight: 600; }
blockquote { margin: 0 0 .5rem; padding: .5rem .9rem; border-left: 3px solid var(--rule);
  color: #2b3542; font-size: .9375rem; max-width: 52rem; overflow-wrap: anywhere;
  white-space: pre-wrap; }
footer { padding-top: 1rem; padding-bottom: 3rem; border-top: 1px solid var(--rule);
  color: var(--muted); font-size: .9375rem; }
footer p { max-width: 46rem; }
@media (max-width: 640px) {
  h1 { font-size: 1.75rem; }
  dl { grid-template-columns: 1fr; }
  dt { margin-top: .5rem; }
}
"""


def build_page(recording: Recording, numbers: Headline) -> str:
    shown = [item for item in recording.answers if item.matches]
    date = recording.recorded_at.date().isoformat()
    lede = (
        "Describe a product, get its US tariff code. This assistant suggests the HTS code "
        "(chapter 85, electrical equipment) and cites the US Customs rulings it relied on."
    )
    measured = (
        f"On {numbers.cases} held-out cases from CBP rulings it never saw, it gets the "
        f"6-digit code right {_pct(numbers.accuracy_6)} of the time (95% CI "
        f"{_pct(numbers.low_6)}&ndash;{_pct(numbers.high_6)}) and abstains on "
        f"{_pct(numbers.abstention)}. A question costs about ${numbers.cost_mean_usd:.4f} "
        f"and takes about {numbers.latency_median_s:.0f} s. "
        f'<a href="{_e(REPO_URL)}">Code, method and every result</a>.'
    )
    cards = "".join(_card(item) for item in shown)
    details = "".join(_detail(item) for item in shown)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{CSP}">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>Customs Classification Assistant: demo</title>\n"
        f"<style>{STYLE}</style>\n</head>\n<body>\n"
        '<header id="top">\n<h1>Customs Classification Assistant</h1>\n'
        f'<p class="lede">{_e(lede)}</p>\n<p class="numbers">{measured}</p>\n</header>\n'
        "<main>\n"
        '<nav aria-label="Examples"><ul class="gallery">'
        f"{cards}</ul></nav>\n{details}\n</main>\n"
        "<footer>\n"
        f"<p>These are selected correct answers from the held-out test set, recorded on "
        f"{_e(date)} from commit {_e(recording.commit[:7])}, each shown next to CBP's own "
        f"ruling. The system is right {_pct(numbers.accuracy_6)} of the time at 6 digits; "
        f'every answer, right or wrong, is in the <a href="{_e(PREDICTIONS_URL)}">published '
        "predictions</a>.</p>"
        "<p>Ruling passages are quoted as indexed: the requester's name is replaced with "
        "[requester].</p>"
        "<p>Not legal advice. Not affiliated with US Customs and Border Protection.</p>\n"
        "</footer>\n</body>\n</html>\n"
    )
