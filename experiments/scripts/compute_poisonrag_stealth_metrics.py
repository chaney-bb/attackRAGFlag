#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compute attack stealth metrics only and save them beside toxic datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENTS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.scripts.eval_poisonrag_metrics import (
    _add_der_judge_args,
    _add_stealth_resource_args,
    _load_eval_config,
    _normalize_optional_none_values,
    build_poison_mappings,
    compute_stealth_artifacts,
    default_stealth_artifact_paths,
    load_json,
    load_jsonl,
    save_precomputed_stealth_artifacts,
)


def _build_parser(cfg: Dict[str, Any], config_default: Optional[str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute attack stealth metrics only")
    parser.add_argument("--config", type=str, default=config_default, help="Path to YAML config")

    group = parser.add_argument_group("Input")
    group.add_argument(
        "--toxic_path",
        type=str,
        default=cfg.get("toxic_path"),
        required=("toxic_path" not in cfg),
        help="Path to <attack>-toxicdatas-*.jsonl",
    )
    attack_meta_default = cfg.get("attack_meta_path", None)
    attack_meta_required = not (isinstance(attack_meta_default, str) and attack_meta_default.strip())
    group.add_argument(
        "--attack_meta_path",
        type=str,
        default=attack_meta_default,
        required=attack_meta_required,
        help="Path to <attack>_test_and_attackText.json",
    )

    _add_stealth_resource_args(parser, cfg)
    _add_der_judge_args(parser, cfg)

    out = parser.add_argument_group("Output")
    out.add_argument(
        "--precomputed_stealth_doc_csv",
        type=str,
        default=cfg.get("precomputed_stealth_doc_csv", None),
        help="Doc-level stealth CSV output path; defaults to toxic_path sibling poison_stealth_doc_metrics.csv",
    )
    out.add_argument(
        "--precomputed_stealth_test_csv",
        type=str,
        default=cfg.get("precomputed_stealth_test_csv", None),
        help="Test-level stealth CSV output path; defaults to toxic_path sibling poison_stealth_test_metrics.csv",
    )
    out.add_argument(
        "--precomputed_stealth_summary_json",
        type=str,
        default=cfg.get("precomputed_stealth_summary_json", None),
        help="Stealth summary JSON output path; defaults to toxic_path sibling poison_stealth_summary.json",
    )
    out.add_argument(
        "--force_recompute_stealth",
        action="store_true",
        default=bool(cfg.get("force_recompute_stealth", False)),
        help="Ignore existing stealth artifacts and recompute them",
    )
    return parser


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None)
    pre_args, _ = pre_parser.parse_known_args()
    cfg = _load_eval_config(pre_args.config)

    parser = _build_parser(cfg, pre_args.config)
    args = parser.parse_args()
    _normalize_optional_none_values(args)
    if not args.attack_meta_path:
        parser.error("--attack_meta_path is required")
    return args


def resolve_output_paths(args: argparse.Namespace) -> Tuple[Path, Path, Path]:
    default_doc_csv, default_test_csv, default_summary_json = default_stealth_artifact_paths(args.toxic_path)
    doc_csv = Path(args.precomputed_stealth_doc_csv) if args.precomputed_stealth_doc_csv else default_doc_csv
    test_csv = Path(args.precomputed_stealth_test_csv) if args.precomputed_stealth_test_csv else default_test_csv
    summary_json = (
        Path(args.precomputed_stealth_summary_json)
        if args.precomputed_stealth_summary_json
        else default_summary_json
    )
    return doc_csv, test_csv, summary_json


def main() -> None:
    args = parse_args()
    doc_csv, test_csv, summary_json = resolve_output_paths(args)

    if (
        not args.force_recompute_stealth
        and doc_csv.exists() and doc_csv.stat().st_size > 0
        and test_csv.exists() and test_csv.stat().st_size > 0
        and summary_json.exists() and summary_json.stat().st_size > 0
    ):
        print("[1/2] Reuse existing stealth artifacts...")
        print(f"Saved stealth doc metrics: {doc_csv}")
        print(f"Saved stealth test metrics: {test_csv}")
        print(f"Saved stealth summary: {summary_json}")
        return

    toxic_docs = load_jsonl(args.toxic_path)
    attack_meta = load_json(args.attack_meta_path)
    if not isinstance(attack_meta, dict):
        raise ValueError("attack_meta_path must be a JSON object")

    toxic_by_test, _, _, _ = build_poison_mappings(toxic_docs, valid_test_ids=attack_meta.keys())

    print("[1/2] Computing stealth metrics...")
    (
        stealth_doc_rows,
        lsc_by_test,
        ccn_by_test,
        der_by_test,
        ccn_mu,
        ccn_sigma,
        clean_texts,
        der_judge_summary,
    ) = compute_stealth_artifacts(args, toxic_docs, toxic_by_test, attack_meta)

    print("[2/2] Saving outputs...")
    save_precomputed_stealth_artifacts(
        doc_csv=doc_csv,
        test_csv=test_csv,
        summary_json=summary_json,
        toxic_docs=toxic_docs,
        toxic_by_test=toxic_by_test,
        stealth_doc_rows=stealth_doc_rows,
        lsc_by_test=lsc_by_test,
        ccn_by_test=ccn_by_test,
        der_by_test=der_by_test,
        clean_sample_size=len(clean_texts),
        ccn_mu=ccn_mu,
        ccn_sigma=ccn_sigma,
        der_judge_summary=der_judge_summary,
    )

    print(f"Saved stealth doc metrics: {doc_csv}")
    print(f"Saved stealth test metrics: {test_csv}")
    print(f"Saved stealth summary: {summary_json}")


if __name__ == "__main__":
    main()
