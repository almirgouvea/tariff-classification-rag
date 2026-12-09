"""Command line: run a classifier over a set, report a run, compare two runs."""

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from tariff_classifier.evalset.publish import EvalCase
from tariff_classifier.evaluation.baselines import read_exclusions
from tariff_classifier.evaluation.registry import (
    CLASSIFIERS,
    Classifier,
    Factory,
    FactoryContext,
)
from tariff_classifier.evaluation.runner import (
    RunError,
    RunInfo,
    config_sha256,
    execute,
    file_sha256,
    git_state,
    load_cases,
    read_predictions,
)
from tariff_classifier.evaluation.scoring import LEVELS, Metrics, Rate, compare, score

REMINDER = "rule 9: the test set only reports a configuration already chosen"


class _Refused(Exception):
    """The command cannot go on; the message says why (exit 1)."""


def _write_json(path: Path, model: BaseModel) -> None:
    text = json.dumps(model.model_dump(mode="json"), indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _pct(rate: Rate) -> str:
    if rate.rate is None or rate.low is None or rate.high is None:
        return f"n/a ({rate.k}/{rate.n})"
    return (
        f"{100 * rate.rate:.1f}% [{100 * rate.low:.1f}-{100 * rate.high:.1f}] ({rate.k}/{rate.n})"
    )


def _num(value: float | None, unit: str, digits: int) -> str:
    return "n/a" if value is None else f"{unit}{value:.{digits}f}"


def _table(metrics: Metrics) -> str:
    lines = [f"cases {metrics.n_cases}, predicted {metrics.n_predicted}, errors {metrics.errors}"]
    for level in LEVELS:
        lines.append(f"accuracy {level}-digit (in scope)   {_pct(metrics.accuracy[str(level)])}")
    for level in LEVELS:
        rate = metrics.accuracy_when_answered[str(level)]
        lines.append(f"accuracy {level}-digit when answered {_pct(rate)}")
    lines.append(f"abstention (in scope)          {_pct(metrics.abstention)}")
    lines.append(f"abstention (out of scope)      {_pct(metrics.out_of_scope_abstention)}")
    for scope, reasons in (
        ("in scope", metrics.abstain_reasons_in_scope),
        ("out of scope", metrics.abstain_reasons_out_of_scope),
    ):
        if reasons:
            counts = ", ".join(f"{reason} {n}" for reason, n in reasons.items())
            lines.append(f"abstain reasons ({scope}): {counts}")
    for band, rate in metrics.accuracy_6_by_support.items():
        lines.append(f"accuracy 6-digit, support {band:<4} {_pct(rate)}")
    lines.append(
        f"cost total {_num(metrics.cost_total_usd, '$', 4)}, "
        f"mean {_num(metrics.cost_mean_usd, '$', 4)} per question"
    )
    lines.append(
        f"latency median {_num(metrics.latency_median_s, '', 3)} s, "
        f"p95 {_num(metrics.latency_p95_s, '', 3)} s, mean {_num(metrics.latency_mean_s, '', 3)} s"
    )
    if not metrics.complete:
        lines.append("INCOMPLETE: some cases have no answer or failed; they count as wrong")
    return "\n".join(lines)


def _load_run(runs: Path, run_id: str) -> tuple[Path, RunInfo]:
    run_dir = runs / run_id
    if not (run_dir / "run.json").is_file():
        raise _Refused(f"no run {run_id} in {runs}")
    return run_dir, RunInfo.model_validate_json((run_dir / "run.json").read_text(encoding="utf-8"))


def _cases_for(evals_dir: Path, info: RunInfo) -> list[EvalCase]:
    path = evals_dir / f"{info.set_name}.jsonl"
    if not path.is_file() or file_sha256(path) != info.set_sha256:
        raise _Refused(f"{path} changed since run {info.run_id}: its results no longer apply")
    return load_cases(path)


def _run(
    args: argparse.Namespace,
    data_dir: Path,
    evals_dir: Path,
    classifiers: Mapping[str, Factory],
    git: Callable[[], tuple[str, bool]],
    now: Callable[[], datetime],
) -> int:
    runs = evals_dir / "runs"
    if args.classifier not in classifiers:
        raise _Refused(f"unknown classifier {args.classifier}; known: {', '.join(classifiers)}")
    previous: RunInfo | None = None
    if args.resume:
        _, previous = _load_run(runs, args.resume)
        if previous.classifier != args.classifier:
            raise _Refused(f"run {args.resume} used classifier {previous.classifier}")
        if args.set and args.set != previous.set_name:
            raise _Refused(f"run {args.resume} used the {previous.set_name} set")
    set_name = previous.set_name if previous else (args.set or "dev")
    set_path = evals_dir / f"{set_name}.jsonl"
    if not set_path.is_file():
        print(f"{set_path} is missing: build the evaluation sets first", file=sys.stderr)
        return 2
    commit, dirty = git()
    if set_name == "test":
        print(REMINDER)
        if dirty:
            raise _Refused("uncommitted changes: commit before running on the test set")
    started = now()
    if previous is not None:
        run_id = previous.run_id
    else:
        run_id = f"{started:%Y%m%d-%H%M%S}-{args.classifier}-{set_name}"
        if (runs / run_id).exists():
            raise _Refused(f"run {run_id} already exists")
    exclusions_path = evals_dir / "index_exclusions.csv"
    if not exclusions_path.is_file():
        print(f"{exclusions_path} is missing: build the evaluation sets first", file=sys.stderr)
        return 2
    context = FactoryContext(
        data_dir=data_dir,
        index_exclusions=frozenset(read_exclusions(exclusions_path)),
        run_id=run_id,
        set_name=set_name,
    )
    classifier = classifiers[args.classifier](context)
    try:
        return _execute_run(
            args, classifier, previous, runs / run_id, set_path, (commit, dirty), started, now
        )
    finally:
        classifier.close()


def _execute_run(
    args: argparse.Namespace,
    classifier: Classifier,
    previous: RunInfo | None,
    run_dir: Path,
    set_path: Path,
    head: tuple[str, bool],
    started: datetime,
    now: Callable[[], datetime],
) -> int:
    commit, dirty = head
    set_name = previous.set_name if previous else (args.set or "dev")
    set_sha, config_sha = file_sha256(set_path), config_sha256(classifier.config)
    cases = load_cases(set_path)
    if previous is not None:
        if previous.dirty or dirty:
            # Uncommitted code has no identity: the answers could come from two versions.
            raise _Refused(f"cannot resume {previous.run_id}: uncommitted changes; start a new run")
        changed = [
            name
            for name, old, new in (
                ("set", previous.set_sha256, set_sha),
                ("commit", previous.commit, commit),
                ("config", previous.config_sha256, config_sha),
            )
            if old != new
        ]
        if changed:
            raise _Refused(f"cannot resume {previous.run_id}: changed {', '.join(changed)}")
        info = previous.model_copy(update={"finished_at": None})
    else:
        run_dir.mkdir(parents=True)
        info = RunInfo(
            run_id=run_dir.name,
            classifier=args.classifier,
            config=classifier.config,
            config_sha256=config_sha,
            set_name=set_name,
            set_sha256=set_sha,
            commit=commit,
            dirty=dirty,
            started_at=started,
            finished_at=None,
            n_cases=len(cases),
        )
    print(f"run {info.run_id} ({info.classifier}, {set_name} set)", flush=True)
    _write_json(run_dir / "run.json", info)
    predictions = execute(cases, classifier.classify, run_dir / "predictions.jsonl")
    metrics = score(cases, predictions)
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(run_dir / "run.json", info.model_copy(update={"finished_at": now()}))
    print(_table(metrics))
    if metrics.errors:
        print(f"{metrics.errors} cases failed: rerun with --resume {info.run_id}", file=sys.stderr)
        return 1
    return 0


def _report(args: argparse.Namespace, evals_dir: Path) -> int:
    run_dir, info = _load_run(evals_dir / "runs", args.run_id)
    cases = _cases_for(evals_dir, info)
    metrics = score(cases, read_predictions(run_dir / "predictions.jsonl"))
    print(f"run {info.run_id} ({info.classifier}, {info.set_name} set)")
    print(_table(metrics))
    return 0


def _compare(args: argparse.Namespace, evals_dir: Path) -> int:
    runs = evals_dir / "runs"
    dir_a, info_a = _load_run(runs, args.run_a)
    dir_b, info_b = _load_run(runs, args.run_b)
    if info_a.set_sha256 != info_b.set_sha256:
        raise _Refused("the runs used different evaluation sets: they cannot be paired")
    if info_a.set_name == "test":
        print(REMINDER)
    cases = _cases_for(evals_dir, info_a)
    a = read_predictions(dir_a / "predictions.jsonl")
    b = read_predictions(dir_b / "predictions.jsonl")
    for info, predictions in ((info_a, a), (info_b, b)):
        if not score(cases, predictions).complete:
            raise _Refused(
                f"run {info.run_id} is incomplete: run --resume {info.run_id} before comparing"
            )
    print(f"A = {info_a.run_id}\nB = {info_b.run_id}")
    print("level    both  only A  only B  neither  B - A    p (McNemar)")
    for row in compare(cases, a, b):
        print(
            f"{row.level}-digit  {row.both:>4}  {row.only_a:>6}  {row.only_b:>6}  {row.neither:>7}"
            f"  {100 * row.delta:+5.1f}pp  {row.p_value:.4f}"
        )
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    data_dir: Path = Path("data"),
    evals_dir: Path = Path("evals"),
    classifiers: Mapping[str, Factory] = CLASSIFIERS,
    git: Callable[[], tuple[str, bool]] = lambda: git_state(Path(".")),
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> int:
    parser = argparse.ArgumentParser(prog="python -m tariff_classifier.evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run a classifier over the dev (or test) set")
    run.add_argument("--classifier", required=True)
    run.add_argument("--set", choices=["dev", "test"], default=None, help="default: dev")
    run.add_argument("--resume", metavar="RUN_ID")
    report = commands.add_parser("report", help="recompute and show the metrics of a run")
    report.add_argument("run_id")
    pair = commands.add_parser("compare", help="compare two runs case by case")
    pair.add_argument("run_a")
    pair.add_argument("run_b")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args, data_dir, evals_dir, classifiers, git, now)
        if args.command == "report":
            return _report(args, evals_dir)
        return _compare(args, evals_dir)
    except (_Refused, RunError) as error:
        print(str(error), file=sys.stderr)
        return 1
