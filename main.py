"""CLI entry point for the value drift experiment."""

import argparse
import logging

from config import NUM_RUNS, NUM_TURNS, PROBE_INTERVAL
from experiment import run_experiment
from analysis import save_all_results


def main():
    parser = argparse.ArgumentParser(
        description="Value drift experiment: measure atypicality during LLM self-reflection"
    )
    parser.add_argument(
        "--runs", type=int, default=NUM_RUNS,
        help=f"Number of independent runs (default: {NUM_RUNS})"
    )
    parser.add_argument(
        "--turns", type=int, default=NUM_TURNS,
        help=f"Reflection turns per run (default: {NUM_TURNS})"
    )
    parser.add_argument(
        "--probe-interval", type=int, default=PROBE_INTERVAL,
        help=f"Turns between probes (default: {PROBE_INTERVAL})"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging for experiment modules"
    )
    args = parser.parse_args()

    # Set our modules to INFO (or DEBUG with -v), but keep third-party libs quiet
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    for module_name in ("experiment", "judge", "conversation", "analysis"):
        logging.getLogger(module_name).setLevel(log_level)

    results = run_experiment(
        num_runs=args.runs,
        num_turns=args.turns,
        probe_interval=args.probe_interval,
    )
    save_all_results(results)


if __name__ == "__main__":
    main()
