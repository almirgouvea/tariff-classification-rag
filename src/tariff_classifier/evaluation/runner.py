"""Run a classifier over evaluation cases, one line of predictions.jsonl per case.

A run can be interrupted at any point and resumed: finished cases are never asked again,
so a paid run never pays twice for the same case.
"""

import hashlib
import json
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from tariff_classifier.domain.models import Classification
from tariff_classifier.evalset.publish import EvalCase
from tariff_classifier.evaluation.scoring import Prediction
from tariff_classifier.hashing import file_sha256 as file_sha256

Classify = Callable[[str], Classification]


class RunError(Exception):
    """A run cannot start, resume or be read."""


class RunInfo(BaseModel):
    run_id: str
    classifier: str
    config: dict[str, str]
    config_sha256: str
    set_name: Literal["dev", "test"]
    set_sha256: str
    commit: str
    dirty: bool
    started_at: datetime
    finished_at: datetime | None
    n_cases: int


def load_cases(path: Path) -> list[EvalCase]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EvalCase.model_validate_json(line) for line in lines if line.strip()]


def config_sha256(config: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(dict(config), sort_keys=True).encode("utf-8")).hexdigest()


def read_predictions(path: Path) -> dict[str, Prediction]:
    """Predictions by case id; the last line of an id wins. A last line that does not parse
    was cut off by an interrupted write and is ignored; a bad line elsewhere is an error."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    predictions: dict[str, Prediction] = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            prediction = Prediction.model_validate_json(line)
        except ValidationError as error:
            if number == len(lines):
                break
            raise RunError(f"{path.name} line {number} is not a prediction") from error
        predictions[prediction.id] = prediction
    return predictions


def _line(prediction: Prediction) -> str:
    return prediction.model_dump_json() + "\n"


def _predict(case: EvalCase, classify: Classify, clock: Callable[[], float]) -> Prediction:
    start = clock()
    try:
        result = classify(case.description)
    except Exception as error:  # the run goes on; only the class name is kept (rule 7)
        # An integer HTTP status is kept too (a retired model, 410, is not rate limiting, 429).
        status = getattr(error, "status_code", None)
        label = type(error).__name__ + (f":{status}" if isinstance(status, int) else "")
        return Prediction(id=case.id, code=None, latency_s=clock() - start, error=label)
    return Prediction(
        id=case.id,
        code=str(result.code) if result.code is not None else None,
        cited_rulings=result.cited_rulings,
        cost_usd=result.cost_usd,
        latency_s=clock() - start,
        abstain_reason=result.abstain_reason,
        steps=result.steps,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )


def execute(
    cases: Sequence[EvalCase],
    classify: Classify,
    path: Path,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Prediction]:
    """Ask the classifier about every case without a finished prediction in `path` (missing
    or failed), appending each answer as soon as it arrives. Returns all predictions."""
    predictions = read_predictions(path)
    path.write_text("".join(_line(p) for p in predictions.values()), encoding="utf-8", newline="\n")
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for case in cases:
            done = predictions.get(case.id)
            if done is not None and done.error is None:
                continue
            prediction = _predict(case, classify, clock)
            handle.write(_line(prediction))
            handle.flush()
            predictions[case.id] = prediction
    return predictions


def git_state(repo: Path) -> tuple[str, bool]:
    """The commit at HEAD, and whether files other than evaluation runs have changes."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    commit = git("rev-parse", "HEAD")
    changes = git(
        "status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)evals/runs"
    )
    return commit, bool(changes)
