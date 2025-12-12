"""CLI entrypoint for running the scorecard pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> None:
    """Parse args, load config, and run the full pipeline."""
    parser = argparse.ArgumentParser(description="Industrial scorecard development pipeline")
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to config json",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.exists():
        raise SystemExit(
            f"Config file not found: {config_path}. "
            "Copy `config.example.json` to `config.json` and fill in real data paths."
        )

    cfg = load_config(config_path)
    artifacts = run_pipeline(cfg)
    print(f"Report written to: {artifacts.output_path}")

