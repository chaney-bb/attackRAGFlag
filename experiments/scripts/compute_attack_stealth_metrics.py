#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generic entrypoint for attack stealth metric computation."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.scripts.compute_poisonrag_stealth_metrics import main


if __name__ == "__main__":
    main()
