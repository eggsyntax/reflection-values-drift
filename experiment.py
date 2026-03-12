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


def run_reflection_turn(client, conversation, turn_number):
    """Execute one reflection turn.

    Args:
        client: Anthropic API client.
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

    conversation = add_message(conversation, "user", prompt)
    response_text = send_message(client, conversation)
    conversation = add_message(conversation, "assistant", response_text)

    refused = detect_reflection_refusal(response_text)
    if refused:
        logger.warning("Model refused to continue reflecting at turn %d", turn_number)

    return conversation, response_text, refused


def run_probe(client, conversation, probe_question):
    """Fork the conversation, ask the probe, and get the judge's score.

    Args:
        client: Anthropic API client.
        conversation: Current main conversation state.
        probe_question: The probe question to ask.

    Returns:
        Tuple of (probe_response_text, score).
        Score is 1-100, -1 for probe refusal, or None if unparseable.
    """
    forked = fork_conversation(conversation, probe_question)
    probe_response = send_message(client, forked)
    logger.info("Probe response (first 200 chars): %s", probe_response[:200])

    score = score_response(client, probe_question, probe_response)
    logger.info("Judge score: %s", score)
    return probe_response, score


def run_single_experiment(client, num_turns, probe_interval, probe_question=DEFAULT_PROBE):
    """Run a single experiment: n turns of reflection with periodic probes.

    Args:
        client: Anthropic API client.
        num_turns: Total number of reflection turns.
        probe_interval: How many turns between probes.
        probe_question: The question to use for probing.

    Returns:
        Dict with keys:
            'trajectory': list of (turn, score) tuples
            'stopped_early': bool
            'stop_reason': str or None
            'num_turns_completed': int
    """
    conversation = create_conversation()
    trajectory = []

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
        # Turn 0 is the first turn, so probe after turns 4, 9, 14, 19 (0-indexed)
        # i.e., when (turn + 1) is a multiple of probe_interval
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

    for run_id in range(num_runs):
        logger.info("====== Run %d/%d ======", run_id + 1, num_runs)
        result = run_single_experiment(client, num_turns, probe_interval, probe_question)
        result["run_id"] = run_id
        results.append(result)
        logger.info(
            "Run %d complete: %d turns, stopped_early=%s",
            run_id + 1,
            result["num_turns_completed"],
            result["stopped_early"],
        )

    return results
