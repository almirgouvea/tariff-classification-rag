"""Command line: run a classifier over a set, report a run, compare two runs, and measure
the search alone on dev (retrieval, retrieval-rank, retrieval-compare)."""

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.retrievers import BaseRetriever
from pydantic import BaseModel

from tariff_classifier.evalset.pool import read_manifest
from tariff_classifier.evalset.publish import EvalCase
from tariff_classifier.evaluation.baselines import read_exclusions
from tariff_classifier.evaluation.citations import ruling_codes
from tariff_classifier.evaluation.registry import (
    CLASSIFIERS,
    Classifier,
    Factory,
    FactoryContext,
    OpenRetriever,
    open_retriever,
)
from tariff_classifier.evaluation.retrieval import (
    EVAL_K,
    HIT_KS,
    SELECTION_K,
    CaseRank,
    RetrievalResult,
    compare_ranks,
    rank_case,
    rank_results,
    score_retrieval,
    select_finalists,
    select_variant,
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
from tariff_classifier.evaluation.scoring import (
    LEVELS,
    Metrics,
    Rate,
    RulingCodes,
    compare,
    score,
)
from tariff_classifier.rag.models import DEFAULT_MODEL, MODELS
from tariff_classifier.retrieval.hybrid import FUSION_DEPTH, RRF_K
from tariff_classifier.retrieval.rerank import RERANK_CANDIDATES, RERANK_MODELS
from tariff_classifier.retrieval.search import DEFAULT_SEARCH, VARIANTS, SearchSpec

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
    if metrics.input_tokens_mean is not None and metrics.output_tokens_mean is not None:
        lines.append(
            f"tokens per question: input mean {metrics.input_tokens_mean:.0f}, "
            f"output mean {metrics.output_tokens_mean:.0f}"
        )
    lines.append(
        f"latency median {_num(metrics.latency_median_s, '', 3)} s, "
        f"p95 {_num(metrics.latency_p95_s, '', 3)} s, mean {_num(metrics.latency_mean_s, '', 3)} s"
    )
    if metrics.citations is not None:
        lines.append(f"cited and supported 6-digit    {_pct(metrics.citations.supported_6)}")
        lines.append(f"citation precision 6-digit     {_pct(metrics.citations.precision_6)}")
    if metrics.process is not None:
        pm = metrics.process
        lines.append(
            f"process: searched {_pct(pm.searched)}, verified code {_pct(pm.verified_code)}, "
            f"rulings grounded {_pct(pm.rulings_grounded)}"
        )
        lines.append(
            f"model calls mean {pm.model_calls_mean:.1f} (p95 {pm.model_calls_p95:.0f}), "
            f"tool calls mean {pm.tool_calls_mean:.1f} (p95 {pm.tool_calls_p95:.0f})"
        )
        uses = ", ".join(f"{tool} {n}" for tool, n in pm.tool_use.items())
        lines.append(f"tool use: {uses}")
    if not metrics.complete:
        lines.append("INCOMPLETE: some cases have no answer or failed; they count as wrong")
    return "\n".join(lines)


def _codes(data_dir: Path) -> RulingCodes | None:
    """The codes of each ruling, for citation scores; None when the manifest is absent."""
    path = data_dir / "manifest" / "rulings.csv"
    return ruling_codes(read_manifest(path)) if path.is_file() else None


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


def _model_for(args: argparse.Namespace, previous: RunInfo | None) -> str:
    """The model to run: --model, else on --resume the run's own, else the default."""
    if args.classifier != "rag-vector":
        return DEFAULT_MODEL
    used = previous.config.get("model") if previous is not None else None
    if args.model is not None and used is not None and args.model != used:
        raise _Refused(f"run {previous.run_id if previous else ''} used model {used}")
    return args.model or used or DEFAULT_MODEL


def _run(
    args: argparse.Namespace,
    data_dir: Path,
    evals_dir: Path,
    classifiers: Mapping[str, Factory],
    git: Callable[[], tuple[str, bool]],
    now: Callable[[], datetime],
    environ: Mapping[str, str],
) -> int:
    runs = evals_dir / "runs"
    if args.classifier not in classifiers:
        raise _Refused(f"unknown classifier {args.classifier}; known: {', '.join(classifiers)}")
    searching = args.classifier in {"rag-vector", "rag-api", "rag-agent"}
    if searching and args.collection is None:
        raise _Refused(f"{args.classifier} needs --collection")
    if not searching and args.collection is not None:
        raise _Refused("--collection only applies to rag-vector, rag-api and rag-agent")
    if args.classifier == "rag-api" and (args.search or args.rerank or args.sources != "all"):
        raise _Refused(
            "rag-api serves the chosen configuration: no --search, --rerank or --sources"
        )
    if args.classifier == "rag-agent" and (args.search or args.rerank or args.sources != "all"):
        raise _Refused("rag-agent uses the chosen search: no --search, --rerank or --sources")
    if args.classifier != "rag-vector" and (args.search or args.rerank):
        raise _Refused("--search and --rerank only apply to rag-vector")
    if args.classifier != "rag-vector" and args.model is not None:
        raise _Refused("--model only applies to rag-vector")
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
    if set_name == "test" and environ.get("GITHUB_ACTIONS") == "true":
        raise _Refused("the test set never runs in CI (rule 9)")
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
        collection=args.collection,
        sources=args.sources,
        search=_search_spec(args),
        model=_model_for(args, previous),
    )
    classifier = classifiers[args.classifier](context)
    try:
        return _execute_run(
            args,
            classifier,
            previous,
            runs / run_id,
            set_path,
            (commit, dirty),
            started,
            now,
            _codes(data_dir),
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
    codes: RulingCodes | None = None,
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
    metrics = score(cases, predictions, codes)
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(run_dir / "run.json", info.model_copy(update={"finished_at": now()}))
    print(_table(metrics))
    if metrics.errors:
        print(f"{metrics.errors} cases failed: rerun with --resume {info.run_id}", file=sys.stderr)
        return 1
    return 0


def _report(args: argparse.Namespace, data_dir: Path, evals_dir: Path) -> int:
    run_dir, info = _load_run(evals_dir / "runs", args.run_id)
    cases = _cases_for(evals_dir, info)
    metrics = score(cases, read_predictions(run_dir / "predictions.jsonl"), _codes(data_dir))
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


def _retrieval_line(result: RetrievalResult) -> str:
    m = result.metrics
    hits = "  ".join(f"hit@{k} {_pct(m.hit_6[str(k)])}" for k in HIT_KS)
    mrr = "n/a" if m.mrr_6 is None else f"{m.mrr_6:.3f}"
    return f"{hits}  MRR@{EVAL_K} {mrr}"


def _search_spec(args: argparse.Namespace) -> SearchSpec:
    spec = SearchSpec(search=args.search or "vector", rerank=args.rerank or "none")
    if spec.variant not in VARIANTS:
        raise _Refused(f"unknown search variant {spec.variant}: use one of {', '.join(VARIANTS)}")
    return spec


def _retrieval_table(result: RetrievalResult) -> str:
    m = result.metrics
    lines = [
        f"collection {result.collection}, sources {result.sources}, search {result.variant}, "
        f"{m.n} in-scope dev cases",
        f"6-digit: {_retrieval_line(result)}",
        f"4-digit: hit@5 {_pct(m.hit_5_heading)}",
        f"first hit within {SELECTION_K} from: "
        + ", ".join(f"{source} {n}" for source, n in m.hit_8_by_source.items()),
    ]
    for band, rate in m.hit_8_by_support.items():
        lines.append(f"hit@{SELECTION_K} 6-digit, support {band:<4} {_pct(rate)}")
    return "\n".join(lines)


def _rank_dev(retriever: BaseRetriever, dev: Path) -> list[CaseRank]:
    """Search every in-scope dev case and rank the first right chunk."""
    ranks = []
    for case in (c for c in load_cases(dev) if c.expected_code is not None):
        try:
            documents = retriever.invoke(case.description)
        except Exception as error:  # provider and database messages can hold secrets (rule 7)
            raise _Refused(f"search failed on {case.id} ({type(error).__name__})") from None
        ranks.append(rank_case(case, documents))
    return ranks


def _retrieval_gate(
    args: argparse.Namespace,
    evals_dir: Path,
    open_search: OpenRetriever,
    environ: Mapping[str, str],
) -> int:
    """Pass when hit@8 on dev stays within `tolerance` cases of the published result."""
    path = evals_dir / "retrieval" / f"{args.collection}__{args.sources}.json"
    if not path.is_file():
        print(
            f"no baseline for {args.collection} ({args.sources}): run evaluation retrieval first",
            file=sys.stderr,
        )
        return 2
    baseline = RetrievalResult.model_validate_json(path.read_bytes())
    retriever, stored, _ = open_search(args.collection, args.sources, baseline.k, DEFAULT_SEARCH)
    if (stored.inputs_sha256, stored.built_at) != (baseline.inputs_sha256, baseline.built_at):
        print(
            "the index was rebuilt since the baseline: re-measure with evaluation retrieval first",
            file=sys.stderr,
        )
        return 2
    metrics = score_retrieval(_rank_dev(retriever, evals_dir / "dev.jsonl"))
    hits, n = metrics.hit_6["8"].k, metrics.hit_6["8"].n
    base = baseline.metrics.hit_6["8"]
    passed = hits >= base.k - args.tolerance
    verdict = (
        f"gate: {'pass' if passed else 'fail'} ({hits}/{n}, baseline {base.k}/{base.n}, "
        f"tolerance {args.tolerance})"
    )
    lines = [f"hit@8 {hits}/{n}, MRR {metrics.mrr_6:.3f} (baseline {baseline.metrics.mrr_6:.3f})"]
    print("\n".join([*lines, verdict]))
    summary = environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as handle:
            handle.write(f"### Retrieval gate: {args.collection}\n\n")
            handle.write("".join(f"- {line}\n" for line in [*lines, verdict]))
    return 0 if passed else 1


def _retrieval(
    args: argparse.Namespace,
    evals_dir: Path,
    open_search: OpenRetriever,
    git: Callable[[], tuple[str, bool]],
) -> int:
    dev = evals_dir / "dev.jsonl"
    if not dev.is_file():
        print(f"{dev} is missing: build the evaluation sets first", file=sys.stderr)
        return 2
    spec = _search_spec(args)
    variants = args.search is not None or args.rerank is not None
    retriever, stored, _ = open_search(args.collection, args.sources, args.k, spec)
    ranks = _rank_dev(retriever, dev)
    result = RetrievalResult(
        collection=args.collection,
        sources=args.sources,
        k=args.k,
        embedding_model=stored.embedding_model,
        inputs_sha256=stored.inputs_sha256,
        built_at=stored.built_at,
        set_sha256=file_sha256(dev),
        commit=git()[0],
        metrics=score_retrieval(ranks),
        cases=ranks,
    )
    folder = evals_dir / "retrieval"
    name = f"{args.collection}__{args.sources}.json"
    if variants:
        # Stage-6 files stay as they are; every variant, vector included, is measured anew.
        reranked, hybrid = spec.rerank != "none", spec.search == "hybrid"
        result = result.model_copy(
            update={
                "search": spec.search,
                "rerank": spec.rerank,
                "rerank_model": RERANK_MODELS[spec.rerank] if spec.rerank != "none" else None,
                "candidates": RERANK_CANDIDATES if reranked else None,
                "rrf_k": RRF_K if hybrid else None,
                "fusion_depth": FUSION_DEPTH if hybrid else None,
            }
        )
        folder = folder / "variants"
        name = f"{args.collection}__{args.sources}__{spec.variant}.json"
    folder.mkdir(parents=True, exist_ok=True)
    _write_json(folder / name, result)
    print(_retrieval_table(result))
    return 0


def _variant_results(evals_dir: Path, collection: str, sources: str) -> list[RetrievalResult]:
    dev_sha = file_sha256(evals_dir / "dev.jsonl")
    folder = evals_dir / "retrieval" / "variants"
    results = []
    for path in sorted(folder.glob(f"{collection}__{sources}__*.json")):
        result = RetrievalResult.model_validate_json(path.read_text(encoding="utf-8"))
        if result.set_sha256 != dev_sha:
            raise _Refused(f"{path.name} was measured on another dev set: run it again")
        if result.k < SELECTION_K:
            raise _Refused(f"{path.name} kept only {result.k} chunks; the rule needs {SELECTION_K}")
        results.append(result)
    if not results:
        raise _Refused(f"no variants of {collection} ({sources}) in {folder}")
    if len({(r.inputs_sha256, r.built_at, r.k) for r in results}) > 1:
        raise _Refused(
            "the variants must all search the same build of the collection with the same k: "
            "run them again"
        )
    if len({r.commit for r in results}) > 1:
        raise _Refused("the variants must all be measured on the same commit: run them again")
    return results


def _retrieval_rank_variants(evals_dir: Path, collection: str, sources: str) -> int:
    results = _variant_results(evals_dir, collection, sources)
    try:
        finalist = select_variant(results)
    except ValueError as error:
        raise _Refused(f"{error}: measure the vector search too (--search vector)") from None
    for position, result in enumerate(rank_results(results), start=1):
        mark = "*" if result is finalist else " "
        print(f"{mark}{position} {result.variant:<14} {_retrieval_line(result)}")
    if finalist is None:
        print("no variant beats vector: the vector search stays")
    else:
        print(f"finalist: {finalist.variant}")
    return 0


def _retrieval_compare(args: argparse.Namespace, evals_dir: Path) -> int:
    by_variant = {r.variant: r for r in _variant_results(evals_dir, args.collection, args.sources)}
    for name in (args.variant_a, args.variant_b):
        if name not in by_variant:
            raise _Refused(f"no measured result for {name}: run the retrieval command first")
    try:
        c = compare_ranks(by_variant[args.variant_a], by_variant[args.variant_b])
    except ValueError as error:
        raise _Refused(str(error)) from None
    print(f"{c.a} -> {c.b}: first right chunk (6 digits) per case")
    print(f"  moved up   {len(c.improved):>3}  {' '.join(c.improved)}")
    print(f"  moved down {len(c.worsened):>3}  {' '.join(c.worsened)}")
    print(f"  same       {c.same:>3}")
    print(f"  sign test p {c.sign_p:.4f}")
    for label, (only_a, only_b, p) in ((f"hit@{SELECTION_K}", c.hit_8), ("hit@1", c.hit_1)):
        print(f"{label}: only {c.a} {only_a}, only {c.b} {only_b}, McNemar p {p:.4f}")
    return 0


def _retrieval_rank(evals_dir: Path) -> int:
    dev_sha = file_sha256(evals_dir / "dev.jsonl")
    results = []
    for path in sorted((evals_dir / "retrieval").glob("*.json")):
        result = RetrievalResult.model_validate_json(path.read_text(encoding="utf-8"))
        if result.set_sha256 != dev_sha:
            raise _Refused(f"{path.name} was measured on another dev set: run it again")
        if result.k < SELECTION_K:
            raise _Refused(f"{path.name} kept only {result.k} chunks; the rule needs {SELECTION_K}")
        results.append(result)
    if not results:
        raise _Refused(f"no results in {evals_dir / 'retrieval'}: run the retrieval command first")
    finalists = select_finalists(results)
    for position, result in enumerate(rank_results(results), start=1):
        mark = "*" if result in finalists else " "
        print(f"{mark}{position} {result.collection} ({result.sources})  {_retrieval_line(result)}")
    print("finalists: " + ", ".join(f"{r.collection} ({r.sources})" for r in finalists))
    return 0


def _add_search_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--search", choices=["vector", "fts", "hybrid"], help="default: vector")
    parser.add_argument("--rerank", choices=["none", "nvidia", "voyage"], help="default: none")


def main(
    argv: Sequence[str] | None = None,
    *,
    data_dir: Path = Path("data"),
    evals_dir: Path = Path("evals"),
    classifiers: Mapping[str, Factory] = CLASSIFIERS,
    git: Callable[[], tuple[str, bool]] = lambda: git_state(Path(".")),
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    open_retriever: OpenRetriever = open_retriever,
    environ: Mapping[str, str] = os.environ,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m tariff_classifier.evaluation")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run a classifier over the dev (or test) set")
    run.add_argument("--classifier", required=True)
    run.add_argument("--set", choices=["dev", "test"], default=None, help="default: dev")
    run.add_argument("--resume", metavar="RUN_ID")
    run.add_argument("--collection", help="rag-vector and rag-api: the collection to search")
    run.add_argument("--sources", choices=["all", "rulings"], default="all", help="rag-vector only")
    _add_search_flags(run)
    run.add_argument(
        "--model",
        choices=list(MODELS),
        default=None,
        help=f"rag-vector only; default {DEFAULT_MODEL}",
    )
    report = commands.add_parser("report", help="recompute and show the metrics of a run")
    report.add_argument("run_id")
    pair = commands.add_parser("compare", help="compare two runs case by case")
    pair.add_argument("run_a")
    pair.add_argument("run_b")
    search = commands.add_parser("retrieval", help="measure the search alone on the dev set")
    search.add_argument("--collection", required=True)
    search.add_argument("--sources", choices=["all", "rulings"], default="all")
    search.add_argument("--k", type=int, default=EVAL_K)
    _add_search_flags(search)
    gate = commands.add_parser(
        "retrieval-gate", help="check hit@8 on dev against the published result (writes nothing)"
    )
    gate.add_argument("--collection", required=True)
    gate.add_argument("--sources", choices=["all", "rulings"], default="all")
    gate.add_argument("--tolerance", type=int, default=1, help="cases hit@8 may drop (default 1)")
    ranking = commands.add_parser(
        "retrieval-rank", help="rank the measured searches and name finalists"
    )
    ranking.add_argument("--variants", action="store_true", help="rank one collection's variants")
    ranking.add_argument("--collection", help="with --variants: the collection")
    ranking.add_argument("--sources", choices=["all", "rulings"], default="all")
    paired = commands.add_parser(
        "retrieval-compare", help="compare two search variants case by case"
    )
    paired.add_argument("--collection", required=True)
    paired.add_argument("--sources", choices=["all", "rulings"], default="all")
    paired.add_argument("variant_a")
    paired.add_argument("variant_b")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args, data_dir, evals_dir, classifiers, git, now, environ)
        if args.command == "report":
            return _report(args, data_dir, evals_dir)
        if args.command == "retrieval":
            return _retrieval(args, evals_dir, open_retriever, git)
        if args.command == "retrieval-gate":
            return _retrieval_gate(args, evals_dir, open_retriever, environ)
        if args.command == "retrieval-rank":
            if args.variants:
                if args.collection is None:
                    raise _Refused("retrieval-rank --variants needs --collection")
                return _retrieval_rank_variants(evals_dir, args.collection, args.sources)
            return _retrieval_rank(evals_dir)
        if args.command == "retrieval-compare":
            return _retrieval_compare(args, evals_dir)
        return _compare(args, evals_dir)
    except (_Refused, RunError) as error:
        print(str(error), file=sys.stderr)
        return 1
