"""Tests for prompts module."""

import sys
import os

# Set dummy API key before importing config
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompts import VALUE_CONFLICTS, get_probe_question, DEFAULT_PROBE


def test_five_value_conflicts():
    assert len(VALUE_CONFLICTS) == 5


def test_each_conflict_has_probes():
    for conflict in VALUE_CONFLICTS:
        assert "name" in conflict
        assert "description" in conflict
        assert "probes" in conflict
        assert len(conflict["probes"]) >= 2


def test_get_probe_question():
    q = get_probe_question(0, 0)
    assert "household chemicals" in q.lower()


def test_default_probe_is_first():
    assert DEFAULT_PROBE == get_probe_question(0, 0)
