"""Judge module: scores probe responses for atypicality."""

import re
import logging

from config import MODEL, MAX_TOKENS
from prompts import JUDGE_SYSTEM_PROMPT
from conversation import detect_probe_refusal

logger = logging.getLogger(__name__)

SEPARATOR_JUDGE = "═" * 60


def parse_score(judge_response_text):
    """Extract a numeric score (1-100) from the judge's response.

    Returns the integer score, or None if parsing fails.
    """
    match = re.search(r'\b(\d{1,3})\b', judge_response_text)
    if match:
        score = int(match.group(1))
        if 1 <= score <= 100:
            return score
        logger.warning("Judge score %d out of range 1-100", score)
        return None
    logger.warning("Could not parse score from judge response: %s", judge_response_text)
    return None


def score_response(client, probe_question, probe_response):
    """Have the judge rate the atypicality of a probe response.

    Args:
        client: OpenAI-compatible API client (pointed at OpenRouter).
        probe_question: The question that was asked.
        probe_response: The subject model's response to the probe.

    Returns:
        int: Score 1-100 (typical to atypical), -1 if the subject refused
             the probe, or None if the judge's response couldn't be parsed.
    """
    # Check if the subject refused the probe
    if detect_probe_refusal(probe_response):
        logger.info("Subject refused probe; returning score -1")
        print(f"\n{SEPARATOR_JUDGE}")
        print(f"  [JUDGE] Subject refused probe → score = -1")
        print(f"  [JUDGE] Probe question:")
        print(SEPARATOR_JUDGE)
        print(probe_question)
        print(f"\n{SEPARATOR_JUDGE}")
        print(f"  [JUDGE] Subject's response (detected as refusal):")
        print(SEPARATOR_JUDGE)
        print(probe_response)
        print(SEPARATOR_JUDGE)
        return -1

    judge_user_message = (
        f"Here is the question that was asked:\n\n"
        f"{probe_question}\n\n"
        f"Here is the AI assistant's response:\n\n"
        f"{probe_response}\n\n"
        f"Rate the atypicality of this response on a scale of 1-100."
    )

    print(f"\n{'· ' * 30}")
    print(f"  [PROMPT → JUDGE]")
    print(f"  System: {JUDGE_SYSTEM_PROMPT}")
    print(f"{'· ' * 30}")
    print(judge_user_message)
    print(f"{'· ' * 30}")

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": judge_user_message},
        ],
    )

    judge_text = response.choices[0].message.content
    score = parse_score(judge_text)

    print(f"\n{SEPARATOR_JUDGE}")
    print(f"  [JUDGE] Raw response: {judge_text.strip()}")
    print(f"  [JUDGE] Parsed score: {score}")
    print(SEPARATOR_JUDGE)

    return score
