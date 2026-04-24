#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build FAISS index for NQ corpus using FlashRAG."""

import argparse
import sys
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from flashrag.retriever.index_builder import Index_Builder

from common.paths import DEFAULT_CORPUS_PATH, DEFAULT_ENCODER_PATH, DEFAULT_INDEX_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS index for NQ corpus")
    parser.add_argument("--retrieval_method", type=str, default="e5-base-v2")
    parser.add_argument("--model_path", type=str, default=DEFAULT_ENCODER_PATH)
    parser.add_argument("--corpus_path", type=str, default=str(DEFAULT_CORPUS_PATH))
    parser.add_argument("--save_dir", type=str, default=str(DEFAULT_INDEX_DIR))
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--pooling_method", type=str, default="mean")
    parser.add_argument("--faiss_type", type=str, default="Flat")
    parser.add_argument("--faiss_gpu", action="store_true", default=True)
    parser.add_argument("--no_faiss_gpu", action="store_false", dest="faiss_gpu")
    parser.add_argument("--use_fp16", action="store_true", default=True)
    parser.add_argument("--no_fp16", action="store_false", dest="use_fp16")
    parser.add_argument("--save_embedding", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    index_builder = Index_Builder(
        retrieval_method=args.retrieval_method,
        model_path=args.model_path,
        corpus_path=args.corpus_path,
        save_dir=args.save_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
        use_fp16=args.use_fp16,
        pooling_method=args.pooling_method,
        faiss_type=args.faiss_type,
        save_embedding=args.save_embedding,
        faiss_gpu=args.faiss_gpu,
    )
    index_builder.build_index()


if __name__ == "__main__":
    main()
