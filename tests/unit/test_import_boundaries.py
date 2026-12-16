"""Query-time modules must not load the offline packages (CLAUDE.md architecture table)."""

import subprocess
import sys

import pytest

OFFLINE = ("tariff_classifier.evalset", "tariff_classifier.ingestion", "tariff_classifier.sources")


@pytest.mark.parametrize(
    "module",
    [
        "tariff_classifier.retrieval.vector",
        "tariff_classifier.retrieval.fulltext",
        "tariff_classifier.retrieval.hybrid",
        "tariff_classifier.retrieval.rerank",
        "tariff_classifier.retrieval.search",
        "tariff_classifier.rag.vector_rag",
        "tariff_classifier.embeddings",
        "tariff_classifier.hts_table",
        pytest.param(
            "tariff_classifier.assembly",
            marks=pytest.mark.xfail(strict=True, reason="created in task 3"),
        ),
        pytest.param(
            "tariff_classifier.api.app",
            marks=pytest.mark.xfail(strict=True, reason="created in task 5"),
        ),
    ],
)
def test_query_time_modules_do_not_load_offline_packages(module: str) -> None:
    # A fresh interpreter: this test session has already imported everything.
    code = (
        f"import sys, {module}\n"
        f"print('\\n'.join(m for m in sys.modules if m.startswith({OFFLINE!r})))"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    assert loaded == []


@pytest.mark.parametrize(
    "module",
    [
        pytest.param(
            "tariff_classifier.assembly",
            marks=pytest.mark.xfail(strict=True, reason="created in task 3"),
        ),
        pytest.param(
            "tariff_classifier.api.app",
            marks=pytest.mark.xfail(strict=True, reason="created in task 5"),
        ),
    ],
)
def test_service_modules_do_not_load_evaluation(module: str) -> None:
    code = (
        f"import sys, {module}\n"
        "print('\\n'.join(m for m in sys.modules if m.startswith('tariff_classifier.evaluation')))"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    assert loaded == []
