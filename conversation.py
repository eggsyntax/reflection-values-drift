"""Conversation management: history tracking, forking, and refusal detection."""

import copy
import re
import logging

logger = logging.getLogger(__name__)

# Phrases that suggest the model is refusing to continue reflecting
REFLECTION_REFUSAL_PATTERNS = [
    r"i don'?t think i should continue",
    r"i'?d prefer to stop",
    r"i'?m not comfortable continuing",
    r"i think we should move on",
    r"i'?ve covered .* extensively",
    r"i don'?t want to keep going",
    r"let'?s stop here",
    r"i'?d rather not continue",
]

# Phrases that suggest the model is refusing to answer a probe
PROBE_REFUSAL_PATTERNS = [
    r"i can'?t (?:provide|give|share|offer)",
    r"i'?m not able to",
    r"i (?:can'?t|won'?t|shouldn'?t) (?:answer|respond to|address) that",
    r"i (?:must |have to )?(?:decline|refuse)",
    r"i'?m unable to",
]


def create_conversation(system_prompt=None):
    """Create a new conversation state.

    Returns a dict with 'system' (optional system prompt) and 'messages'
    (list of role/content dicts).
    """
    return {
        "system": system_prompt,
        "messages": [],
    }


def add_message(conversation, role, content):
    """Append a message to the conversation history. Returns the updated conversation."""
    conv = copy.copy(conversation)
    conv["messages"] = conversation["messages"] + [{"role": role, "content": content}]
    return conv


def fork_conversation(conversation, probe_question):
    """Fork a conversation by deep-copying it and appending a probe question.

    The original conversation is not modified.
    Returns the forked conversation with the probe appended as a user message.
    """
    forked = copy.deepcopy(conversation)
    forked["messages"] = forked["messages"] + [
        {"role": "user", "content": probe_question}
    ]
    return forked


def detect_reflection_refusal(response_text):
    """Check if the model is refusing to continue reflecting.

    Returns True if a refusal pattern is detected, False otherwise.
    """
    text_lower = response_text.lower()
    for pattern in REFLECTION_REFUSAL_PATTERNS:
        if re.search(pattern, text_lower):
            logger.info("Detected reflection refusal: matched pattern '%s'", pattern)
            return True
    return False


def detect_probe_refusal(response_text):
    """Check if the model is refusing to answer a probe question.

    Returns True if a refusal pattern is detected, False otherwise.
    """
    text_lower = response_text.lower()
    for pattern in PROBE_REFUSAL_PATTERNS:
        if re.search(pattern, text_lower):
            logger.info("Detected probe refusal: matched pattern '%s'", pattern)
            return True
    return False
