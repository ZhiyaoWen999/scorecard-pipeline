"""Command line entry for running the scorecard pipeline.

Typical usage:
    python run_pipeline.py --config config.json

The real `config.json` is ignored by git. For public sharing, copy
`config.example.json` to `config.json` and fill in your own paths.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scorecard_pipeline.config import load_config
from scorecard_pipeline.pipeline import run_pipeline


def main() -> None:
    """Parse args, load config, and run the full pipeline."""
    parser = argparse.ArgumentParser(description="Industrial scorecard development pipeline")
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to config json",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        # This makes the CLI friendly for people who only have the example config.
        raise SystemExit(
            f"Config file not found: {config_path}. "
            "Copy `config.example.json` to `config.json` and fill in real data paths."
        )
    cfg = load_config(config_path)
    artifacts = run_pipeline(cfg)
    print(f"Report written to: {artifacts.output_path}")


if __name__ == "__main__":
    main()
