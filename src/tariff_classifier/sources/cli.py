"""Command line for stage 1: `python -m tariff_classifier.sources <command>`.

- fetch-hts: current HTS chapter 85 release and basic editions -> data/raw/hts, hts.json.
- collect-rulings: seeds and citation crawl -> data/raw/cross, then rebuild the manifest.
- coverage: rebuild rulings.csv and coverage.md from disk only (no network).
"""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from tariff_classifier.sources.collect import CollectConfig, collect
from tariff_classifier.sources.cross import RulingStore
from tariff_classifier.sources.hts import (
    BasicEditionSnapshot,
    HtsSnapshot,
    codes_valid_by_year,
    fetch_basic_edition,
    fetch_hts_chapter85,
    load_hts_codes,
    write_hts_manifest,
)
from tariff_classifier.sources.http import FetchError, PoliteClient
from tariff_classifier.sources.manifest import build_rows, write_coverage, write_rulings_csv


def _utc_now() -> datetime:
    return datetime.now(UTC)


class _Paths:
    def __init__(self, data_dir: Path) -> None:
        self.seeds = data_dir / "raw" / "cross_search"
        self.cross = data_dir / "raw" / "cross"
        self.hts = data_dir / "raw" / "hts"
        self.manifest = data_dir / "manifest"
        self.hts_manifest = self.manifest / "hts.json"
        self.rulings_csv = self.manifest / "rulings.csv"
        self.coverage = self.manifest / "coverage.md"


def _fetch_hts(paths: _Paths, config: CollectConfig, client: PoliteClient) -> int:
    current = fetch_hts_chapter85(client, paths.hts, now=_utc_now)
    years = range(config.min_date.year, current.release_start_date.year + 1)
    basic = [fetch_basic_edition(client, paths.hts, year, now=_utc_now) for year in years]
    write_hts_manifest(current, basic, paths.hts_manifest)
    print(f"HTS {current.release_name}: {current.n_rows} chapter 85 rows")
    for edition in basic:
        print(f"HTS basic edition {edition.year}: {edition.n_rows} rows")
    return 0


def _load_hts(paths: _Paths) -> tuple[frozenset[str], dict[int, frozenset[str]]] | None:
    """Current chapter codes and codes valid per year, or None if fetch-hts has not run."""
    try:
        data = json.loads(paths.hts_manifest.read_bytes())
        current = HtsSnapshot.model_validate(data["current"])
        basic = [BasicEditionSnapshot.model_validate(b) for b in data["basic_editions"]]
        codes = load_hts_codes(paths.hts / f"{current.release_name}_ch85.json")
        by_year = {b.year: load_hts_codes(paths.hts / f"hts_{b.year}_basic.json") for b in basic}
    except (OSError, ValueError, KeyError, TypeError, ValidationError):
        return None
    return codes, codes_valid_by_year(by_year, codes)


def _rebuild(paths: _Paths, config: CollectConfig) -> int:
    hts = _load_hts(paths)
    if hts is None:
        print("HTS files are missing or unreadable: run fetch-hts first", file=sys.stderr)
        return 2
    codes, by_year = hts
    rows = build_rows(RulingStore(paths.cross), config, codes, by_year)
    write_rulings_csv(rows, paths.rulings_csv)
    write_coverage(rows, paths.coverage, headings=sorted({c[:4] for c in codes}))
    kept = sum(1 for row in rows if row["kept"] == "true")
    print(f"manifest: {len(rows)} rulings, {kept} kept -> {paths.rulings_csv}, {paths.coverage}")
    return 0


def _collect(paths: _Paths, config: CollectConfig, client: PoliteClient) -> int:
    status = 0
    try:
        report = collect(client, RulingStore(paths.cross), config, now=_utc_now)
    except FetchError as exc:
        print(f"collection stopped: {exc}. Rerun to continue.", file=sys.stderr)
        status = 1
    else:
        print(" ".join(f"{key}={value}" for key, value in asdict(report).items()))
        if report.budget_exhausted:
            print("budget exhausted: rerun collect-rulings to continue from the cache")
    return _rebuild(paths, config) or status


def main(
    argv: Sequence[str] | None = None,
    *,
    client_factory: Callable[[], PoliteClient] = PoliteClient,
    data_dir: Path = Path("data"),
) -> int:
    parser = argparse.ArgumentParser(prog="python -m tariff_classifier.sources")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch-hts", help="download the HTS chapter 85 and basic editions")
    collect_parser = commands.add_parser("collect-rulings", help="fetch seeds and citations")
    collect_parser.add_argument("--budget", type=int, default=CollectConfig.budget)
    collect_parser.add_argument("--max-depth", type=int, default=CollectConfig.max_depth)
    commands.add_parser("coverage", help="rebuild the manifest from disk (no network)")
    args = parser.parse_args(argv)

    paths = _Paths(data_dir)
    config = CollectConfig(
        seeds_dir=paths.seeds,
        budget=getattr(args, "budget", CollectConfig.budget),
        max_depth=getattr(args, "max_depth", CollectConfig.max_depth),
    )
    if args.command == "coverage":
        return _rebuild(paths, config)
    if args.command == "collect-rulings" and _load_hts(paths) is None:
        print("HTS files are missing or unreadable: run fetch-hts first", file=sys.stderr)
        return 2
    with client_factory() as client:
        if args.command == "fetch-hts":
            return _fetch_hts(paths, config, client)
        return _collect(paths, config, client)
