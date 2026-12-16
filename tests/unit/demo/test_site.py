"""The static page: escaped text, no script, safe links, and the published numbers."""

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from tariff_classifier.api.schemas import Citation, HtsInfo
from tariff_classifier.demo.record import DemoAnswer, RecordedExample, Recording
from tariff_classifier.demo.site import CSP, METRICS_PATH, build_page, headline


def answer(**overrides: Any) -> DemoAnswer:
    values: dict[str, Any] = {
        "code": "8544.49.3080",
        "abstained": False,
        "abstain_reason": None,
        "hts": HtsInfo(description="Insulated wire > Other", general_rate="2.6%"),
        "citations": [
            Citation(
                ruling="N300001",
                url="https://rulings.cbp.gov/ruling/N300001",
                passages=["LAN cables are classified in 8544.49.3080."],
            )
        ],
        "cost_usd": 0.0007,
        "latency_ms": 4200,
    }
    values.update(overrides)
    return DemoAnswer(**values)


def example(id: str = "N353131", **overrides: Any) -> RecordedExample:
    values: dict[str, Any] = {
        "id": id,
        "title": "Local area network cables",
        "description": "Category 6 LAN cables.",
        "expected_code": "8544.49.3080",
        "kind": "in_scope",
        "answer": answer(),
        "matches": True,
    }
    values.update(overrides)
    return RecordedExample(**values)


def recording(*answers: RecordedExample) -> Recording:
    return Recording(
        recorded_at=datetime(2026, 12, 16, 12, tzinfo=UTC),
        commit="0123456789abcdef",
        config={"model": "claude-haiku-5-5"},
        answers=list(answers) or [example()],
    )


def page(*answers: RecordedExample) -> str:
    return build_page(recording(*answers), headline(json.loads(METRICS_PATH.read_text("utf-8"))))


def test_markup_in_recorded_text_is_escaped() -> None:
    hostile = example(
        title='a"b',
        description="<script>alert(1)</script>",
        answer=answer(
            hts=HtsInfo(description="</div><b>x", general_rate="Free"),
            citations=[
                Citation(
                    ruling="N300001",
                    url="https://rulings.cbp.gov/ruling/N300001",
                    passages=['"><img src=x onerror=1>'],
                )
            ],
        ),
    )
    html = page(hostile)
    assert "<script" not in html.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<img" not in html and "onerror=1>" not in html
    assert "</div><b>x" not in html and 'a"b' not in html


def test_page_has_csp_and_no_script() -> None:
    html = page()
    assert f'<meta http-equiv="Content-Security-Policy" content="{CSP}">' in html
    assert "<script" not in html.lower()


def test_ruling_links_only_for_valid_numbers() -> None:
    bad = Citation(ruling="javascript:alert(1)", url="javascript:alert(1)", passages=["x"])
    html = page(example(answer=answer(citations=[bad])), example(id="N353132"))
    assert 'href="https://rulings.cbp.gov/ruling/N300001"' in html
    assert 'href="javascript' not in html
    assert "javascript:alert(1)" in html  # shown as text


def test_headline_matches_the_test_run() -> None:
    numbers = headline(json.loads(METRICS_PATH.read_text("utf-8")))
    assert numbers.accuracy_6 == 0.78
    assert "78%" in page()


def test_abstention_card() -> None:
    oos = example(
        id="N366155",
        title="Pipe rack jack",
        expected_code=None,
        kind="out_of_scope",
        answer=answer(
            code=None, abstained=True, abstain_reason="out_of_scope", hts=None, citations=[]
        ),
    )
    html = page(oos)
    assert "Abstained" in html and "outside chapter 85" in html
    assert "2.6%" not in html


def test_missing_hts_line_and_empty_passages() -> None:
    empty = Citation(ruling="N300002", url="https://rulings.cbp.gov/ruling/N300002", passages=[])
    html = page(example(answer=answer(hts=None, citations=[empty])))
    assert "HTS line not found" in html and "No passage retrieved" in html


def test_every_example_has_a_card_and_a_section() -> None:
    html = page(*(example(id=f"N35313{i}") for i in range(9)))
    assert html.count('href="#ex-') == 9 and html.count('id="ex-') == 9


def test_non_matching_examples_are_left_out() -> None:
    wrong = example(
        id="N999999", title="Wrong one", answer=answer(code="9999.99.9999"), matches=False
    )
    html = page(example(), wrong)
    assert "Wrong one" not in html and "N999999" not in html


def test_cbp_answer_shown() -> None:
    html = page()
    assert 'href="https://rulings.cbp.gov/ruling/N353131"' in html
    assert "8544.49.3080" in html and "Same code as CBP" in html


def test_footer_explains_the_redaction_marker() -> None:
    assert "[requester]" in page()


def test_a_recorded_match_must_agree_with_the_answer() -> None:
    with pytest.raises(ValidationError, match="does not agree"):
        example(answer=answer(code="9999.99.9999"), matches=True)
    with pytest.raises(ValidationError, match="does not agree"):
        example(
            expected_code=None,
            kind="out_of_scope",
            answer=answer(code=None, abstained=True, abstain_reason="unparsable", hts=None),
            matches=True,
        )


def test_an_impossible_latency_is_rejected() -> None:
    with pytest.raises(ValidationError):
        answer(latency_ms=10**350)


def test_footer_links_the_published_predictions() -> None:
    assert "evals/runs/20261215-195519-rag-vector-test/predictions.jsonl" in page()
