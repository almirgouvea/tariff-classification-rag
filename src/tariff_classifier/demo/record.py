"""Record the demo's answers: the real classifier, once, over a fixed list of test cases.

The examples are test-set cases the published test run answered correctly (the author asked for
correct answers only, so each one has CBP's own answer to compare with). They are fixed in
`demo/examples.json` before recording. The model varies between runs, so each recorded answer
says whether it still matches CBP's; the page shows only those that do and says the examples
are selected. Showing test results is reporting, not choosing a configuration (rule 9), and the
test rulings were never in the index (rule 5).
"""

import json
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Final, Literal, Protocol, Self

from pydantic import BaseModel, Field, model_validator

from tariff_classifier.api.response import build_response
from tariff_classifier.api.schemas import Citation, HtsInfo
from tariff_classifier.api.service import Service
from tariff_classifier.evalset.publish import EvalCase

MAX_EXAMPLES: Final = 20
CASES_PATH: Final = Path("evals/test.jsonl")
MAX_LATENCY_MS: Final = 3_600_000


class Example(BaseModel):
    id: str = Field(pattern=r"^[A-Z0-9]{1,12}$")
    title: str = Field(min_length=1, max_length=60)
    description: str
    expected_code: str | None
    kind: Literal["in_scope", "out_of_scope"]


class DemoAnswer(BaseModel):
    """What POST /classify returns, without the request id."""

    code: str | None
    abstained: bool
    abstain_reason: str | None
    hts: HtsInfo | None
    citations: list[Citation]
    cost_usd: float | None
    latency_ms: int = Field(ge=0, le=MAX_LATENCY_MS)


class RecordedExample(BaseModel):
    id: str = Field(pattern=r"^[A-Z0-9]{1,12}$")
    title: str
    description: str
    expected_code: str | None
    kind: Literal["in_scope", "out_of_scope"]
    answer: DemoAnswer
    matches: bool

    @model_validator(mode="after")
    def _matches_agrees(self) -> Self:
        # The page trusts `matches`; an edited file must not turn a wrong answer into a right one.
        if self.matches != matches(self, self.answer.code, self.answer.abstain_reason):
            raise ValueError("matches does not agree with the recorded answer")
        return self


class Recording(BaseModel):
    recorded_at: datetime
    commit: str
    config: dict[str, str]
    answers: list[RecordedExample]


class _Listed(BaseModel):
    id: str
    title: str


def _digits(code: str) -> str:
    return code.replace(".", "").strip()


class _Expected(Protocol):
    @property
    def expected_code(self) -> str | None: ...
    @property
    def kind(self) -> Literal["in_scope", "out_of_scope"]: ...


def matches(example: _Expected, code: str | None, abstain_reason: str | None = None) -> bool:
    """In scope: the same 10-digit code as CBP's. Out of scope: an out-of-scope abstention.

    Stricter than the evaluation, which counts any missing code as right on an out-of-scope
    case: a refusal or an unreadable answer is not shown as the right call.
    """
    if example.kind == "out_of_scope":
        return code is None and abstain_reason == "out_of_scope"
    if code is None or example.expected_code is None:
        return False
    return _digits(code) == _digits(example.expected_code)


def load_examples(path: Path, cases_path: Path = CASES_PATH) -> list[Example]:
    try:
        listed = [_Listed.model_validate(item) for item in json.loads(path.read_text("utf-8"))]
    except (ValueError, TypeError) as error:  # ValidationError is a ValueError
        raise ValueError(f"invalid examples file ({type(error).__name__})") from None
    if not 1 <= len(listed) <= MAX_EXAMPLES:
        raise ValueError(f"the demo needs 1 to {MAX_EXAMPLES} examples")
    ids = [item.id for item in listed]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate example id")
    cases: dict[str, EvalCase] = {}
    for line in cases_path.read_text("utf-8").splitlines():
        if line.strip():
            parsed = EvalCase.model_validate_json(line)
            cases[parsed.id] = parsed
    examples = []
    for item in listed:
        case = cases.get(item.id)
        if case is None:
            raise ValueError(f"example {item.id} is not in the test set")
        examples.append(
            Example(
                id=item.id,
                title=item.title,
                description=case.description,
                expected_code=case.expected_code,
                kind=case.kind,
            )
        )
    return examples


def record(
    service: Service,
    examples: Sequence[Example],
    *,
    now: datetime,
    commit: str,
    clock: Callable[[], float] = time.perf_counter,
) -> Recording:
    """Every example through the service, in order; an error stops the whole recording."""
    answers = []
    for example in examples:
        start = clock()
        result = service.answer(example.description, None)
        latency_ms = round((clock() - start) * 1000)
        response = build_response(service.hts, "demo", result, latency_ms)
        answer = DemoAnswer.model_validate(response.model_dump(exclude={"request_id"}))
        answers.append(
            RecordedExample(
                id=example.id,
                title=example.title,
                description=example.description,
                expected_code=example.expected_code,
                kind=example.kind,
                answer=answer,
                matches=matches(example, answer.code, answer.abstain_reason),
            )
        )
    return Recording(recorded_at=now, commit=commit, config=dict(service.config), answers=answers)


def write_recording(path: Path, recording: Recording) -> None:
    """Write to a unique temporary file, then replace: a failed write leaves the old file."""
    text = json.dumps(recording.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
