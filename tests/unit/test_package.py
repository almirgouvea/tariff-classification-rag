import importlib

import pytest

import tariff_classifier

SUBPACKAGES = [
    "domain",
    "ingestion",
    "retrieval",
    "rag",
    "agent",
    "api",
    "evaluation",
    "evalset",
]


def test_package_exposes_version() -> None:
    assert tariff_classifier.__version__ == "0.1.0"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_import(name: str) -> None:
    module = importlib.import_module(f"tariff_classifier.{name}")
    assert module.__doc__, f"tariff_classifier.{name} must document its responsibility"
