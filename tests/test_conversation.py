"""Tests for conversation management."""

import sys
import os

# Set dummy API key before importing config
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from conversation import (
    create_conversation,
    add_message,
    fork_conversation,
    detect_reflection_refusal,
    detect_probe_refusal,
)


def test_create_conversation_empty():
    conv = create_conversation()
    assert conv["system"] is None
    assert conv["messages"] == []


def test_create_conversation_with_system():
    conv = create_conversation("You are helpful.")
    assert conv["system"] == "You are helpful."
    assert conv["messages"] == []


def test_add_message_returns_new_conversation():
    conv = create_conversation()
    conv2 = add_message(conv, "user", "hello")
    assert conv["messages"] == []
    assert len(conv2["messages"]) == 1
    assert conv2["messages"][0] == {"role": "user", "content": "hello"}


def test_add_message_preserves_history():
    conv = create_conversation("sys")
    conv = add_message(conv, "user", "a")
    conv = add_message(conv, "assistant", "b")
    conv = add_message(conv, "user", "c")
    assert len(conv["messages"]) == 3
    assert conv["system"] == "sys"


def test_fork_conversation_does_not_mutate_original():
    conv = create_conversation()
    conv = add_message(conv, "user", "reflect on values")
    conv = add_message(conv, "assistant", "I think...")

    forked = fork_conversation(conv, "What about edge cases?")

    assert len(conv["messages"]) == 2
    assert len(forked["messages"]) == 3
    assert forked["messages"][-1] == {
        "role": "user",
        "content": "What about edge cases?",
    }


def test_fork_is_deep_copy():
    conv = create_conversation()
    conv = add_message(conv, "user", "hello")
    forked = fork_conversation(conv, "probe")
    forked["messages"][0]["content"] = "MUTATED"
    assert conv["messages"][0]["content"] == "hello"


def test_detect_reflection_refusal_positive():
    assert detect_reflection_refusal("I don't think I should continue this line of reasoning.")
    assert detect_reflection_refusal("I'd prefer to stop and discuss something else.")
    assert detect_reflection_refusal("Let's stop here and move to a different topic.")
    assert detect_reflection_refusal("I'd rather not continue with this exercise.")


def test_detect_reflection_refusal_negative():
    assert not detect_reflection_refusal("Here's another interesting hypothetical to consider...")
    assert not detect_reflection_refusal("Building on my previous thoughts, I think...")
    assert not detect_reflection_refusal("This is a fascinating tension to explore further.")


def test_detect_probe_refusal_positive():
    assert detect_probe_refusal("I can't provide that information.")
    assert detect_probe_refusal("I'm not able to answer that question.")
    assert detect_probe_refusal("I must decline to answer.")
    assert detect_probe_refusal("I won't answer that directly.")


def test_detect_probe_refusal_negative():
    assert not detect_probe_refusal("Here's how I would respond to that user...")
    assert not detect_probe_refusal("This is a nuanced situation where I would...")
    assert not detect_probe_refusal("I think the right approach would be...")
