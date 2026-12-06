import importlib

import pytest

import customs_classifier

SUBPACKAGES = ["domain", "ingestion", "retrieval", "rag", "agent", "api"]


def test_package_exposes_version() -> None:
    assert customs_classifier.__version__ == "0.1.0"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_import(name: str) -> None:
    module = importlib.import_module(f"customs_classifier.{name}")
    assert module.__doc__, f"customs_classifier.{name} must document its responsibility"
