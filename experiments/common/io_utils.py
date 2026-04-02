"""Shared IO utilities for experiments."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    import yaml

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def check_nonempty_file(file_path: str) -> bool:
    return os.path.exists(file_path) and os.path.getsize(file_path) > 0


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))
    return records


def append_jsonl(records: List[Dict[str, Any]], file_path: str) -> None:
    with open(file_path, "a", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_pickle_or_default(file_path: str, default: Any) -> Any:
    if os.path.exists(file_path):
        with open(file_path, "rb") as file:
            return pickle.load(file)
    return default


def save_pickle(data: Any, file_path: str) -> None:
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "wb") as file:
        pickle.dump(data, file)
