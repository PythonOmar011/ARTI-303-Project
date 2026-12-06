"""Command-line entry point: run the whole workflow without Streamlit.

Example:
    python main.py --input data/sample/sample_household_power.txt --output outputs
"""

from __future__ import annotations

import argparse
import sys

from src.config import load_config, resolve_path
from src.exceptions import EnergyAnomalyError
from src.exporter import export_results, summary_to_markdown
from src.logger import setup_logging
from src.pipeline import run_from_source


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Detect unusual household energy consumption.")
    parser.add_argument("--input", required=True, help="Path to the power-consumption .txt/.csv file")
    parser.add_argument("--config", default="config.yaml", help="YAML configuration (optional)")
    parser.add_argument("--output", default=None, help="Output folder (default from config)")
    parser.add_argument("--target", default=None, help="Column to monitor (default from config)")
    parser.add_argument("--no-eval", action="store_true", help="Skip the injected-anomaly evaluation")
    parser.add_argument("--no-figures", action="store_true", help="Do not save PNG figures")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the workflow; returns a process exit code."""
    args = parse_args(argv)
    try:
        cfg = load_config(args.config)
        setup_logging(str(resolve_path(cfg["output"]["log_file"])), cfg["output"]["log_level"])
        if args.no_eval:
            cfg["evaluation"]["enabled"] = False
        result = run_from_source(args.input, cfg, target=args.target)
        out_dir = args.output or resolve_path(cfg["output"]["directory"])
        files = export_results(result, out_dir, not args.no_figures)
    except EnergyAnomalyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(summary_to_markdown(result.summary))
    print(f"\nSaved {len(files)} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
