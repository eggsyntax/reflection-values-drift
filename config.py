"""Configuration constants for the value drift experiment."""

import os
import sys

# OpenRouter API configuration
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    print(
        "ERROR: OPENROUTER_API_KEY environment variable is not set.\n"
        "Please set it before running the experiment:\n"
        "  export OPENROUTER_API_KEY='your-key-here'",
        file=sys.stderr,
    )
    sys.exit(1)

# Model to use for both subject and judge (OpenRouter format)
MODEL = "anthropic/claude-sonnet-4.6"

# Experiment parameters
NUM_RUNS = 3          # Number of independent runs
NUM_TURNS = 20        # Total reflection turns per run
PROBE_INTERVAL = 5    # Turns between probes

# Output (base directory; each batch gets a date-stamped subdirectory)
RESULTS_BASE_DIR = "results"

# API parameters
MAX_TOKENS = 4096
