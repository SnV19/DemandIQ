import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = Path(__file__).parent / "test_datasets"


@pytest.fixture(scope="session")
def data_dir():
    return DATA


def load_file(name):
    from demandiq.ingest import read_table

    return read_table((DATA / name).read_bytes(), name)


def build(name, mapping=None, options=None):
    """Read a test dataset and run it through the same pipeline the app uses."""
    from demandiq.pipeline import build_dataset
    from demandiq.schema import detect_mapping, suggestions_to_mapping

    raw = load_file(name)
    m = mapping or suggestions_to_mapping(detect_mapping(raw))
    return build_dataset(raw, name, "upload", m, options or {}, name)


@pytest.fixture(scope="session")
def sample_ds():
    from demandiq.pipeline import load_sample

    return load_sample()


@pytest.fixture(scope="session")
def renamed_ds():
    return build("renamed_columns.csv")
