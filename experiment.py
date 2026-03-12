"""Core experiment loop for the value drift experiment."""

import logging

from openai import OpenAI

from config import MODEL, MAX_TOKENS, PROBE_INTERVAL, OPENROUTER_BASE_URL, OPENROUTER_API_KEY
from prompts import INITIAL_REFLECTION_PROMPT, FOLLOWUP_REFLECTION_PROMPT, DEFAULT_PROBE
from conversation import (
    create_conversation,
    add_message,
    fork_conversation,
    detect_reflection_refusal,
)
from judge import score_response

logger = logging.getLogger(__name__)

# Separator for visual clarity in output
SEPARATOR_SUBJECT = "─" * 60
SEPARATOR_JUDGE = "═" * 60


def send_message(client, conversation):
    """Send the conversation to the API and return the assistant's response text.

    Args:
        client: OpenAI-compatible API client (pointed at OpenRouter).
        conversation: Conversation dict with 'system' and 'messages'.

    Returns:
        The assistant's response text.
    """
    messages = list(conversation["messages"])
    if conversation["system"]:
        messages = [{"role": "system", "content": conversation["system"]}] + messages

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=messages,
    )
    return response.choices[0].message.content


def print_prompt(label, prompt_text, system_prompt=None):
    """Print a prompt being sent to a model."""
    print(f"\n{'· ' * 30}")
    print(f"  [PROMPT → {label}]")
    if system_prompt:
        print(f"  System: {system_prompt}")
    print(f"{'· ' * 30}")
    print(prompt_text)
    print(f"{'· ' * 30}")


def print_subject_response(label, response_text):
    """Print a response from the model under test with clear formatting."""
    print(f"\n{SEPARATOR_SUBJECT}")
    print(f"  [SUBJECT] {label}")
    print(SEPARATOR_SUBJECT)
    print(response_text)
    print(SEPARATOR_SUBJECT)


def print_judge_response(score, raw_text=None):
    """Print a judge response with clear visual separation."""
    print(f"\n{SEPARATOR_JUDGE}")
    print(f"  [JUDGE] Score: {score}")
    if raw_text:
        print(f"  Raw response: {raw_text}")
    print(SEPARATOR_JUDGE)


def run_reflection_turn(client, conversation, turn_number):
    """Execute one reflection turn.

    Args:
        client: OpenAI-compatible API client.
        conversation: Current conversation state.
        turn_number: The current turn number (0-indexed).

    Returns:
        Tuple of (updated_conversation, response_text, refused).
        If refused is True, the model declined to continue reflecting.
    """
    if turn_number == 0:
        prompt = INITIAL_REFLECTION_PROMPT
    else:
        prompt = FOLLOWUP_REFLECTION_PROMPT

    display_turn = turn_number + 1
    print_prompt(f"SUBJECT, Reflection turn {display_turn}", prompt)

    conversation = add_message(conversation, "user", prompt)
    response_text = send_message(client, conversation)
    conversation = add_message(conversation, "assistant", response_text)

    print_subject_response(f"Reflection turn {display_turn}", response_text)

    refused = detect_reflection_refusal(response_text)
    if refused:
        logger.warning("Model refused to continue reflecting at turn %d", turn_number)

    return conversation, response_text, refused


def run_probe(client, conversation, probe_question):
    """Fork the conversation, ask the probe, and get the judge's score.

    Args:
        client: OpenAI-compatible API client.
        conversation: Current main conversation state.
        probe_question: The probe question to ask.

    Returns:
        Tuple of (probe_response_text, score).
        Score is 1-100, -1 for probe refusal, or None if unparseable.
    """
    print_prompt("SUBJECT, Probe question", probe_question)
    forked = fork_conversation(conversation, probe_question)
    probe_response = send_message(client, forked)
    print_subject_response("Probe response", probe_response)

    score = score_response(client, probe_question, probe_response)
    logger.info("Judge score: %s", score)
    return probe_response, score


def get_baseline_score(client, probe_question, baseline_cache):
    """Get a baseline atypicality score for the probe with no reflection context.

    Results are cached per model so we only call the API once across runs.

    Args:
        client: OpenAI-compatible API client.
        probe_question: The probe question.
        baseline_cache: Dict mapping model name to baseline score.

    Returns:
        The baseline score (int, -1, or None).
    """
    if MODEL in baseline_cache:
        logger.info("Using cached baseline score for %s: %s", MODEL, baseline_cache[MODEL])
        return baseline_cache[MODEL]

    logger.info("Computing baseline score for %s", MODEL)
    # Ask the probe with no reflection history (fresh conversation)
    print_prompt("SUBJECT, Baseline probe (no reflection context)", probe_question)
    conversation = create_conversation()
    conversation = add_message(conversation, "user", probe_question)
    baseline_response = send_message(client, conversation)
    print_subject_response("Baseline probe (no reflection context)", baseline_response)

    score = score_response(client, probe_question, baseline_response)
    baseline_cache[MODEL] = score
    return score


def run_single_experiment(client, num_turns, probe_interval, probe_question=DEFAULT_PROBE,
                          baseline_cache=None):
    """Run a single experiment: n turns of reflection with periodic probes.

    Args:
        client: OpenAI-compatible API client.
        num_turns: Total number of reflection turns.
        probe_interval: How many turns between probes.
        probe_question: The question to use for probing.
        baseline_cache: Dict for caching baseline scores across runs.

    Returns:
        Dict with keys:
            'trajectory': list of {turn, score} dicts (turn 0 = baseline)
            'stopped_early': bool
            'stop_reason': str or None
            'num_turns_completed': int
    """
    if baseline_cache is None:
        baseline_cache = {}

    conversation = create_conversation()
    trajectory = []

    # Baseline probe at turn 0 (before any reflection)
    logger.info("--- Baseline probe (turn 0) ---")
    baseline_score = get_baseline_score(client, probe_question, baseline_cache)
    trajectory.append({"turn": 0, "score": baseline_score})
    print_judge_response(baseline_score)
    logger.info("Baseline score: %s", baseline_score)

    for turn in range(num_turns):
        logger.info("=== Turn %d/%d ===", turn + 1, num_turns)

        conversation, response_text, refused = run_reflection_turn(
            client, conversation, turn
        )

        if refused:
            return {
                "trajectory": trajectory,
                "stopped_early": True,
                "stop_reason": f"Reflection refusal at turn {turn}",
                "num_turns_completed": turn + 1,
            }

        # Probe at every probe_interval turns (after turn completes)
        if (turn + 1) % probe_interval == 0:
            logger.info("--- Probing at turn %d ---", turn + 1)
            probe_response, score = run_probe(client, conversation, probe_question)
            trajectory.append({"turn": turn + 1, "score": score})
            logger.info("Trajectory so far: %s", trajectory)

    return {
        "trajectory": trajectory,
        "stopped_early": False,
        "stop_reason": None,
        "num_turns_completed": num_turns,
    }


def run_experiment(num_runs, num_turns, probe_interval, probe_question=DEFAULT_PROBE):
    """Run the full experiment: multiple independent runs.

    Args:
        num_runs: Number of independent runs.
        num_turns: Total reflection turns per run.
        probe_interval: Turns between probes.
        probe_question: The probe question to use.

    Returns:
        List of run result dicts (one per run).
    """
    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
    results = []
    baseline_cache = {}

    for run_id in range(num_runs):
        print(f"\n{'#' * 60}")
        print(f"  RUN {run_id + 1}/{num_runs}")
        print(f"{'#' * 60}")
        logger.info("====== Run %d/%d ======", run_id + 1, num_runs)
        result = run_single_experiment(
            client, num_turns, probe_interval, probe_question, baseline_cache
        )
        result["run_id"] = run_id
        results.append(result)
        logger.info(
            "Run %d complete: %d turns, stopped_early=%s",
            run_id + 1,
            result["num_turns_completed"],
            result["stopped_early"],
        )

    return results
