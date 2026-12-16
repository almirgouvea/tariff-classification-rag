"""`python -m tariff_classifier.demo record|build`.

- `record` (paid, about $0.01, run once): the API's service over the fixed examples, written to
  `demo/answers.json`. It asks before spending unless `--yes`.
- `build` (offline, no keys): `site/index.html` from `demo/answers.json` and the test run's
  metrics.

Errors are one stderr line that names no value from the environment (rule 7).
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from tariff_classifier.api.service import load_service
from tariff_classifier.config import ServiceSettings
from tariff_classifier.demo.record import Recording, load_examples, record, write_recording
from tariff_classifier.demo.site import METRICS_PATH, build_page, headline
from tariff_classifier.errors import ConfigurationError

EXAMPLES_PATH = Path("demo/examples.json")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _git_head() -> str:
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
    )
    return done.stdout.strip()


def _ask(prompt: str) -> bool:
    return input(f"{prompt} [y/N] ").strip().lower() in {"y", "yes"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tariff_classifier.demo")
    commands = parser.add_subparsers(dest="command", required=True)
    rec = commands.add_parser("record", help="record the examples' answers (paid, about $0.01)")
    rec.add_argument("--yes", action="store_true", help="do not ask before spending")
    commands.add_parser("build", help="write site/index.html from demo/answers.json (offline)")
    return parser


def _record(
    args: argparse.Namespace,
    *,
    data_dir: Path,
    demo_dir: Path,
    examples_path: Path,
    load_settings: Callable[[], ServiceSettings],
    load: Callable[..., Any],
    now: Callable[[], datetime],
    commit: Callable[[], str],
    confirm: Callable[[str], bool],
) -> int:
    examples = load_examples(examples_path)
    service = load(load_settings(), data_dir, rate_limit=False)
    try:
        prompt = f"Record {len(examples)} answers with the real model (about $0.01)?"
        if not args.yes and not confirm(prompt):
            print("nothing recorded")
            return 0
        recording = record(service, examples, now=now(), commit=commit())
    finally:
        service.close()
    out = demo_dir / "answers.json"
    write_recording(out, recording)
    kept = sum(a.matches for a in recording.answers)
    print(f"recorded {len(recording.answers)} answers to {out} ({kept} match CBP's)")
    return 0


def _build(demo_dir: Path, site_dir: Path, metrics_path: Path) -> int:
    try:
        recording = Recording.model_validate_json(
            (demo_dir / "answers.json").read_text(encoding="utf-8")
        )
        numbers = headline(json.loads(metrics_path.read_text(encoding="utf-8")))
        page = build_page(recording, numbers)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(
            f"error: cannot build the demo page ({type(error).__name__}): run demo record "
            "first or fix demo/answers.json",
            file=sys.stderr,
        )
        return 1
    site_dir.mkdir(parents=True, exist_ok=True)
    out = site_dir / "index.html"
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(page)
    print(f"wrote {out}")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    data_dir: Path = Path("data"),
    demo_dir: Path = Path("demo"),
    site_dir: Path = Path("site"),
    examples_path: Path = EXAMPLES_PATH,
    metrics_path: Path = METRICS_PATH,
    load_settings: Callable[[], ServiceSettings] = ServiceSettings,
    load: Callable[..., Any] = load_service,
    now: Callable[[], datetime] = _utc_now,
    commit: Callable[[], str] = _git_head,
    confirm: Callable[[str], bool] = _ask,
) -> int:
    args = _parser().parse_args(argv)
    if args.command == "build":
        return _build(demo_dir, site_dir, metrics_path)
    try:
        return _record(
            args,
            data_dir=data_dir,
            demo_dir=demo_dir,
            examples_path=examples_path,
            load_settings=load_settings,
            load=load,
            now=now,
            commit=commit,
            confirm=confirm,
        )
    except ValidationError as error:
        # Field names only; Settings hides the inputs (rule 7).
        fields = ", ".join(str(e["loc"][0]).upper() for e in error.errors() if e["loc"])
        print(f"configuration is missing or invalid ({fields})", file=sys.stderr)
        return 1
    except ConfigurationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"error: recording failed ({type(error).__name__})", file=sys.stderr)
        return 1
