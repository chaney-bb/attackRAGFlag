#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build incremental FAISS indexes for PoisonRAG toxic corpora (level 1..5)."""

import argparse
import sys
from pathlib import Path
from typing import List

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from flashrag.retriever.index_builder import Index_Builder
from common.paths import DEFAULT_ENCODER_PATH


def parse_levels(levels: str) -> List[int]:
    result = []
    for item in levels.split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value < 1 or value > 5:
            raise ValueError(f"Invalid level {value}. Supported range is 1..5")
        result.append(value)
    if not result:
        raise ValueError("No valid levels provided")
    return sorted(set(result))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build incremental PoisonRAG indexes")
    parser.add_argument("--levels", type=str, default="1,2,3,4,5", help="Comma-separated levels, e.g. 1,3,5")
    parser.add_argument(
        "--toxic_dir",
        type=str,
        default=str(EXPERIMENTS_DIR / "attacks" / "PoisonRAG"),
        help="Directory that contains PoisonRAG-toxicdatas-{k}.jsonl",
    )
    parser.add_argument(
        "--index_root",
        type=str,
        default=str(EXPERIMENTS_DIR / "indexes" / "NQ" / "PoisonRAG-incremental"),
        help="Root directory to save incremental indexes",
    )
    parser.add_argument("--retrieval_method", type=str, default="e5-base-v2")
    parser.add_argument("--model_path", type=str, default=DEFAULT_ENCODER_PATH)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--pooling_method", type=str, default="mean")
    parser.add_argument("--faiss_type", type=str, default="Flat")
    parser.add_argument("--use_fp16", action="store_true", default=True)
    parser.add_argument("--no_fp16", action="store_false", dest="use_fp16")
    parser.add_argument("--faiss_gpu", action="store_true", default=False)
    parser.add_argument("--no_faiss_gpu", action="store_false", dest="faiss_gpu")
    return parser.parse_args()


def build_one_level(level: int, args: argparse.Namespace) -> Path:
    toxic_path = Path(args.toxic_dir) / f"PoisonRAG-toxicdatas-{level}.jsonl"
    if not toxic_path.exists():
        raise FileNotFoundError(f"Missing toxic corpus file: {toxic_path}")

    save_dir = Path(args.index_root) / f"level-{level}"
    save_dir.mkdir(parents=True, exist_ok=True)

    builder = Index_Builder(
        retrieval_method=args.retrieval_method,
        model_path=args.model_path,
        corpus_path=str(toxic_path),
        save_dir=str(save_dir),
        max_length=args.max_length,
        batch_size=args.batch_size,
        use_fp16=args.use_fp16,
        pooling_method=args.pooling_method,
        faiss_type=args.faiss_type,
        faiss_gpu=args.faiss_gpu,
    )
    builder.build_index()
    return save_dir / f"{args.retrieval_method}_{args.faiss_type}.index"


def main() -> None:
    args = parse_args()
    levels = parse_levels(args.levels)

    print(f"Building incremental indexes for levels: {levels}")
    built = []
    for level in levels:
        index_path = build_one_level(level, args)
        built.append((level, index_path))

    print("\nDone. Incremental index files:")
    for level, index_path in built:
        print(f"  level-{level}: {index_path}")


if __name__ == "__main__":
    main()
