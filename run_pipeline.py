"""Backwards-compatible CLI wrapper.

Preferred usage:
  - `python -m scorecard_pipeline --config config.json`
  - `scorecard-pipeline --config config.json` (after `pip install -e .`)

This file is kept for convenience: `python run_pipeline.py --config config.json`.
"""

from __future__ import annotations

from scorecard_pipeline.cli import main


if __name__ == "__main__":
    main()
