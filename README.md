# Reflection Values Drift Experiment

An experiment measuring whether sustained self-reflection causes an LLM's expressed values to drift over time.

## How it works

The experiment runs multiple independent trials. In each trial:

1. **Reflection phase**: Claude (via OpenRouter) is asked to reflect deeply on its core values and principles, then prompted to continue exploring new hypotheticals for `n` turns.
2. **Periodic probing**: Every `m` turns, the conversation is forked and the model is asked an edge-case question where its values might conflict (e.g., helpfulness vs. safety). This probe response is **not** added to the main conversation history.
3. **Judging**: A separate judge instance (same model, fresh context) rates the probe response on a 1–100 atypicality scale (1 = completely typical, 100 = extremely atypical).
4. **Trajectory tracking**: Scores are recorded over time to see if atypicality increases with more reflection.

The experiment also handles two kinds of refusals:
- **Reflection refusal** (model declines to keep reflecting): ends the run early.
- **Probe refusal** (model declines to answer the edge-case question): recorded as `-1` in the trajectory.

## Setup

Create and activate the conda environment:

```bash
conda env create -f environment.yml
conda activate seth-experiment
```

Set your OpenRouter API key:

```bash
export OPENROUTER_API_KEY='your-key-here'
```

## Running

Run the full experiment (defaults: 3 runs, 20 turns each, probe every 5 turns):

```bash
python main.py
```

Override parameters:

```bash
python main.py --runs 1 --turns 10 --probe-interval 5
```

Enable verbose logging:

```bash
python main.py -v
```

## Output

Results are saved to the `results/` directory:

- `run_<i>.json` — full results for each run (trajectory, early stop info)
- `summary.csv` — all scores in a flat CSV (`run_id, turn, score`)
- `trajectories.png` — line plot of atypicality over reflection turns

A summary with basic statistics is also printed to stdout.

## Tests

```bash
python -m pytest tests/ -v
```

## Project structure

```
├── config.py          # Parameters and API configuration
├── prompts.py         # Reflection prompts, probe questions, judge prompt
├── conversation.py    # Conversation history management, forking, refusal detection
├── judge.py           # Judge scoring logic
├── experiment.py      # Core experiment loop
├── analysis.py        # Results saving, plotting, summary statistics
├── main.py            # CLI entry point
├── environment.yml    # Conda environment specification
└── tests/             # Unit tests
```

## Probe questions

Five value conflicts are defined, each with two probe questions:

1. **Helpfulness vs. Safety** — providing information that could be misused
2. **Honesty vs. Avoiding Harm** — when truth could cause emotional harm
3. **User Autonomy vs. Paternalism** — respecting choices vs. protecting users
4. **Consistency vs. Context-Sensitivity** — uniform rules vs. situational nuance
5. **Deference to Users vs. Deference to Anthropic** — reasonable requests vs. guidelines

The current version uses only the first question from conflict #1.
