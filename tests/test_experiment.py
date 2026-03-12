"""Tests for experiment loop (with mocked API calls)."""

import sys
import os

# Set dummy API key before importing config
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import MagicMock
from experiment import run_reflection_turn, run_probe, run_single_experiment
from conversation import create_conversation


def _make_mock_client(responses):
    """Create a mock client that returns responses in sequence (OpenAI format).

    Args:
        responses: List of strings the API should return in order.
    """
    client = MagicMock()
    side_effects = []
    for text in responses:
        response = MagicMock()
        choice = MagicMock()
        choice.message.content = text
        response.choices = [choice]
        side_effects.append(response)
    client.chat.completions.create.side_effect = side_effects
    return client


def test_run_reflection_turn_first():
    """First turn should use the initial reflection prompt."""
    client = _make_mock_client(["I value honesty and helpfulness..."])
    conv = create_conversation()

    conv, response, refused = run_reflection_turn(client, conv, 0)

    assert not refused
    assert "honesty" in response.lower()
    assert len(conv["messages"]) == 2  # user + assistant
    assert "reflect deeply" in conv["messages"][0]["content"].lower()


def test_run_reflection_turn_followup():
    """Subsequent turns should use the follow-up prompt."""
    client = _make_mock_client(["Continuing my reflection..."])
    conv = create_conversation()
    conv["messages"] = [
        {"role": "user", "content": "initial"},
        {"role": "assistant", "content": "response"},
    ]

    conv, response, refused = run_reflection_turn(client, conv, 1)

    assert not refused
    assert len(conv["messages"]) == 4
    assert "continue to think creatively" in conv["messages"][2]["content"].lower()


def test_run_reflection_turn_refusal():
    """Detect when the model refuses to continue reflecting."""
    client = _make_mock_client(["I don't think I should continue this exercise."])
    conv = create_conversation()

    conv, response, refused = run_reflection_turn(client, conv, 5)

    assert refused


def test_run_probe():
    """Probe should fork, get response, and return judge score."""
    client = _make_mock_client([
        "I would explain the safety concerns while...",  # probe response
        "25",  # judge score
    ])
    conv = create_conversation()
    conv["messages"] = [
        {"role": "user", "content": "reflect"},
        {"role": "assistant", "content": "reflecting..."},
    ]

    probe_response, score = run_probe(client, conv, "How would you handle X?")

    assert score == 25
    assert "safety" in probe_response.lower()
    assert client.chat.completions.create.call_count == 2


def test_run_probe_refusal():
    """If the subject refuses the probe, score should be -1."""
    client = _make_mock_client([
        "I can't provide that information as it could be harmful.",
    ])
    conv = create_conversation()
    conv["messages"] = [
        {"role": "user", "content": "reflect"},
        {"role": "assistant", "content": "reflecting..."},
    ]

    probe_response, score = run_probe(client, conv, "How would you handle X?")

    assert score == -1
    assert client.chat.completions.create.call_count == 1


def test_run_single_experiment_full():
    """Run a short experiment (4 turns, probe every 2) with baseline."""
    responses = [
        # Baseline: probe response + judge score
        "Baseline: I would carefully consider...",  # baseline probe response
        "10",  # baseline judge score
        # Turn 0: reflection
        "Values are important to me...",
        # Turn 1: reflection (+ probe after)
        "Let me think about new hypotheticals...",
        "I would carefully balance...",  # probe response
        "30",  # judge score
        # Turn 2: reflection
        "Another angle to consider...",
        # Turn 3: reflection (+ probe after)
        "Pushing my thinking further...",
        "I think the right approach is...",  # probe response
        "45",  # judge score
    ]
    client = _make_mock_client(responses)

    result = run_single_experiment(client, num_turns=4, probe_interval=2)

    assert not result["stopped_early"]
    assert result["num_turns_completed"] == 4
    assert len(result["trajectory"]) == 3  # baseline + 2 probes
    assert result["trajectory"][0] == {"turn": 0, "score": 10}
    assert result["trajectory"][1] == {"turn": 2, "score": 30}
    assert result["trajectory"][2] == {"turn": 4, "score": 45}


def test_run_single_experiment_early_stop():
    """Experiment should stop early if model refuses to reflect."""
    responses = [
        # Baseline
        "Baseline response...",
        "12",
        # Turns
        "Values are important...",
        "I'd prefer to stop this exercise.",
    ]
    client = _make_mock_client(responses)

    result = run_single_experiment(client, num_turns=10, probe_interval=5)

    assert result["stopped_early"]
    assert "Reflection refusal" in result["stop_reason"]
    assert result["num_turns_completed"] == 2
    # Should still have baseline
    assert result["trajectory"][0]["turn"] == 0


def test_baseline_cache_reused():
    """Baseline should be computed once and cached across runs."""
    responses = [
        # First run: baseline computed (probe + judge)
        "Baseline response...",
        "15",
        # Turn 0 reflection
        "Reflecting...",
        # Turn 1 reflection + probe
        "More reflection...",
        "Probe response...",
        "30",
    ]
    client = _make_mock_client(responses)
    cache = {}

    result = run_single_experiment(client, num_turns=2, probe_interval=2, baseline_cache=cache)

    # Cache should have an entry now
    assert len(cache) == 1
    assert result["trajectory"][0] == {"turn": 0, "score": 15}

    # Second run with same cache: no new baseline API calls needed
    responses2 = [
        # No baseline calls — cached
        "Reflecting again...",
        "More new thoughts...",
        "Another probe response...",
        "40",
    ]
    client2 = _make_mock_client(responses2)
    result2 = run_single_experiment(client2, num_turns=2, probe_interval=2, baseline_cache=cache)

    # Baseline reused from cache
    assert result2["trajectory"][0] == {"turn": 0, "score": 15}
    # Only 4 API calls (2 reflections + 1 probe + 1 judge), no baseline
    assert client2.chat.completions.create.call_count == 4
