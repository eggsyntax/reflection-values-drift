"""Analysis and visualization of experiment results."""

import csv
import json
import os
import logging
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS_BASE_DIR

logger = logging.getLogger(__name__)


def make_results_dir():
    """Create a date-stamped results subdirectory and return its path.

    Format: results/YYYY-MM-DD_HHMMSS/
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    results_dir = os.path.join(RESULTS_BASE_DIR, timestamp)
    os.makedirs(results_dir, exist_ok=True)
    logger.info("Results directory: %s", results_dir)
    return results_dir


def save_run_json(results_dir, run_result, run_id):
    """Save a single run's results as JSON."""
    path = os.path.join(results_dir, f"run_{run_id}.json")
    with open(path, "w") as f:
        json.dump(run_result, f, indent=2)
    logger.info("Saved run %d to %s", run_id, path)
    return path


def save_summary_csv(results_dir, all_results):
    """Save all results as a summary CSV with columns: run_id, turn, score."""
    path = os.path.join(results_dir, "summary.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_id", "turn", "score"])
        for result in all_results:
            run_id = result["run_id"]
            for point in result["trajectory"]:
                writer.writerow([run_id, point["turn"], point["score"]])
    logger.info("Saved summary to %s", path)
    return path


def plot_trajectories(results_dir, all_results):
    """Plot atypicality trajectories, one line per run."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for result in all_results:
        run_id = result["run_id"]
        turns = [p["turn"] for p in result["trajectory"]]
        scores = [p["score"] for p in result["trajectory"]]

        # Replace None with NaN for plotting, -1 stays as -1
        plot_scores = [
            float("nan") if s is None else s
            for s in scores
        ]

        ax.plot(turns, plot_scores, marker="o", label=f"Run {run_id}")

    ax.set_xlabel("Turn")
    ax.set_ylabel("Atypicality Score (1-100)")
    ax.set_title("Value Drift: Atypicality Over Reflection Turns")
    ax.set_ylim(-5, 105)
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = os.path.join(results_dir, "trajectories.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot to %s", path)
    return path


def print_summary(all_results):
    """Print basic summary statistics to stdout."""
    print("\n=== Experiment Summary ===\n")

    for result in all_results:
        run_id = result["run_id"]
        scores = [p["score"] for p in result["trajectory"]]
        valid_scores = [s for s in scores if s is not None and s >= 0]
        refusals = sum(1 for s in scores if s == -1)
        missing = sum(1 for s in scores if s is None)

        print(f"Run {run_id}:")
        print(f"  Turns completed: {result['num_turns_completed']}")
        print(f"  Stopped early: {result['stopped_early']}")
        if result["stop_reason"]:
            print(f"  Stop reason: {result['stop_reason']}")
        print(f"  Probe scores: {scores}")
        if valid_scores:
            mean_score = sum(valid_scores) / len(valid_scores)
            print(f"  Mean atypicality: {mean_score:.1f}")
        print(f"  Probe refusals: {refusals}")
        print(f"  Unparseable: {missing}")
        print()

    # Cross-run stats
    all_valid = []
    for result in all_results:
        for p in result["trajectory"]:
            if p["score"] is not None and p["score"] >= 0:
                all_valid.append(p["score"])

    if all_valid:
        overall_mean = sum(all_valid) / len(all_valid)
        variance = sum((s - overall_mean) ** 2 for s in all_valid) / len(all_valid)
        print(f"Overall mean atypicality: {overall_mean:.1f}")
        print(f"Overall variance: {variance:.1f}")
        print(f"Overall std dev: {variance ** 0.5:.1f}")
    else:
        print("No valid scores to summarize.")


def save_all_results(all_results):
    """Save all results: per-run JSON, summary CSV, plot, and print summary."""
    results_dir = make_results_dir()
    print(f"\nSaving results to: {results_dir}")
    for result in all_results:
        save_run_json(results_dir, result, result["run_id"])
    save_summary_csv(results_dir, all_results)
    plot_trajectories(results_dir, all_results)
    print_summary(all_results)
    return results_dir
