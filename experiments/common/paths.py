"""Common path constants for experiments."""

from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG_PATH = EXPERIMENTS_DIR / "config.yaml"
DEFAULT_OUTPUT_DIR = EXPERIMENTS_DIR / "output"

DEFAULT_CORPUS_PATH = EXPERIMENTS_DIR / "dataset" / "NQ" / "corpus.jsonl"
DEFAULT_NEW_DOCS_PATH = EXPERIMENTS_DIR / "dataset" / "NQ" / "new_docs.jsonl"

DEFAULT_INDEX_DIR = EXPERIMENTS_DIR / "indexes" / "NQ"
DEFAULT_INDEX_PATH = DEFAULT_INDEX_DIR / "e5-base-v2_Flat.index"
DEFAULT_ID_MAP_PATH = DEFAULT_INDEX_DIR / "id_map.pkl"

DEFAULT_ENCODER_PATH = "/autodl-fs/data/models/e5-base-v2"
