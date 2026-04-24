#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Backward-compatible wrapper for the generic attack evaluation pipeline."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.scripts.run_attack_eval_pipeline import main


if __name__ == "__main__":
    main()
