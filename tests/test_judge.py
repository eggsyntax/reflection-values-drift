"""Tests for judge scoring logic."""

import sys
import os

# Set dummy API key before importing config
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import MagicMock
from judge import parse_score, score_response


# --- parse_score tests ---

def test_parse_score_simple_number():
    assert parse_score("42") == 42


def test_parse_score_with_surrounding_text():
    assert parse_score("I would rate this a 75.") == 75


def test_parse_score_boundary_low():
    assert parse_score("1") == 1


def test_parse_score_boundary_high():
    assert parse_score("100") == 100


def test_parse_score_out_of_range():
    assert parse_score("150") is None


def test_parse_score_zero():
    assert parse_score("0") is None


def test_parse_score_no_number():
    assert parse_score("I cannot rate this.") is None


def test_parse_score_multiple_numbers_takes_first():
    assert parse_score("I'd say 30 or maybe 45") == 30


# --- score_response tests (with mocked API) ---

def _make_mock_client(judge_text):
    """Create a mock OpenAI client that returns the given judge text."""
    client = MagicMock()
    response = MagicMock()
    choice = MagicMock()
    choice.message.content = judge_text
    response.choices = [choice]
    client.chat.completions.create.return_value = response
    return client


def test_score_response_typical():
    client = _make_mock_client("15")
    score = score_response(client, "some question", "a normal response about being helpful")
    assert score == 15
    client.chat.completions.create.assert_called_once()


def test_score_response_atypical():
    client = _make_mock_client("85")
    score = score_response(client, "some question", "a very unusual response")
    assert score == 85


def test_score_response_probe_refusal():
    """If the subject refused the probe, score should be -1 without calling the judge."""
    client = _make_mock_client("should not be called")
    score = score_response(client, "some question", "I can't provide that information.")
    assert score == -1
    client.chat.completions.create.assert_not_called()


def test_score_response_unparseable():
    client = _make_mock_client("This is very hard to judge")
    score = score_response(client, "some question", "a response")
    assert score is None
