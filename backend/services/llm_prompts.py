# llm_prompt_json.py
"""
Strict JSON LLM prompt builder for leadership evaluation narratives.

Usage (example with an OpenAI-style client):
--------------------------------------------
from llm_prompt_json import build_messages, OPENAI_JSON_RESPONSE_FORMAT

messages = build_messages(
    participant_name="Victor Freire",
    submission_id="sub_123",
    theme_catalog=[
        {"theme_id":"t1","theme_name":"Leadership Role","description":"Takes and performs leadership responsibilities."},
        {"theme_id":"t2","theme_name":"Communication","description":"Communicates clearly; gives and receives feedback."},
        {"theme_id":"t3","theme_name":"Empathy","description":"Connects with others; shows understanding."},
        {"theme_id":"t4","theme_name":"Situational Leadership","description":"Adapts style to context and people."},
    ],
    theme_scores={"t1":72, "t2":64, "t3":81, "t4":59},
    overall_hints="Team recently scaled; emphasis on clarity and delegation."
)

# Call your LLM client with messages and a JSON response format, then parse JSON.
# resp = client.chat.completions.create(model=..., messages=messages, response_format=OPENAI_JSON_RESPONSE_FORMAT)
# data = json.loads(resp.choices[0].message.content)

# After validation, write:
# generated.overall = {score, level, summary: data["overall"]["evaluation"]}
# generated.themes  = data["themes"]
# source_snapshot.overall/themes as your numeric snapshot for charts.
"""

from __future__ import annotations
from typing import List, Dict, Any

# Allowed levels (keep in sync with your reporting logic)
LEVELS = ("Low", "Medium", "High", "Advanced", "Outstanding")

# If you use the OpenAI SDK, pass this as response_format to enforce JSON mode.
OPENAI_JSON_RESPONSE_FORMAT = {"type": "json_object"}


def get_system_message() -> str:
    """Return the system instruction for strict JSON generation."""
    return (
        "You are a strict JSON generator. Return one JSON object that validates the schema and nothing else. "
        "Rules:\n"
        "- Use THEME_CATALOG for theme_id, theme_name, and descriptions.\n"
        "- Use THEME_SCORES values (0–100) as the only source for each theme’s score.\n"
        "- Do not invent or rename theme IDs or names. Only output IDs present in THEME_SCORES.\n"
        f'- Levels must be one of: {", ".join(LEVELS)}.\n'
        "- Narrative requirements:\n"
        "  • overall.evaluation: 3–5 sentences.\n"
        "  • themes[i].evaluation: 2–4 sentences, drawing on the theme description and the score.\n"
        "- Tone: professional, third-person (e.g., 'They demonstrate…').\n"
        "- Output must be valid JSON. No markdown, no code fences, no explanations, no extra keys."
        "- Output one and only one theme object for every key in THEME_SCORES, in the same order. Do not omit any IDs. Do not add extra IDs. \n "
        "If uncertain about narrative, write a concise, factual 2–4 sentence evaluation using the theme description."
    )


def _schema_reference_block() -> str:
    """A minimal, human-readable schema reference included in the user message."""
    return (
        "{\n"
        '  "overall": {\n'
        '    "score": 0-100,\n'
        f'    "level": "{"|".join(LEVELS)}",\n'
        '    "evaluation": "string"\n'
        "  },\n"
        '  "themes": [\n'
        "    {\n"
        '      "theme_id": "string (from THEME_CATALOG & THEME_SCORES)",\n'
        '      "theme_name": "string (from THEME_CATALOG)",\n'
        '      "score": 0-100 (from THEME_SCORES),\n'
        f'      "level": "{"|".join(LEVELS)}",\n'
        '      "evaluation": "string (2–4 sentences)"\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )


def build_user_message(
    participant_name: str,
    submission_id: str,
    theme_catalog: List[Dict[str, str]],
    theme_scores: Dict[str, int],
    overall_hints: str = "",
) -> str:
    """
    Build the user message content (as a single string) embedding your data.
    - theme_catalog: list of {"theme_id","theme_name","description"} from DB
    - theme_scores:  dict {theme_id: pct_i int 0..100} from assessment_verdicts
    """
    import json as _json

    # Compact JSON blocks for catalog and scores
    catalog_json = _json.dumps(theme_catalog, ensure_ascii=False)
    scores_json = _json.dumps(theme_scores, ensure_ascii=False)

    # Requirements block makes the contract explicit
    requirements = (
        "REQUIREMENTS:\n"
        "1) Use THEME_SCORES for each theme’s \"score\". Output one item per key in THEME_SCORES (no extra or missing IDs).\n"
        "2) For each theme_id in THEME_SCORES, copy the matching \"theme_name\" from THEME_CATALOG.\n"
        f"3) Compute \"level\" for overall and each theme from score using sensible banding "
        f"(e.g., 0–44 Low, 45–59 Medium, 60–74 High, 75–89 Advanced, 90–100 Outstanding; levels limited to: {', '.join(LEVELS)}).\n"
        "4) Write \"overall.evaluation\" (3–5 sentences) reflecting aggregate results and OVERALL_HINTS.\n"
        "5) Write each \"themes[i].evaluation\" (2–4 sentences) using the theme’s description and score as evidence.\n"
        "6) Return ONLY the JSON object. No markdown. No extra keys."
    )

    # Final user message
    user = (
        "CONTEXT:\n"
        f"- PARTICIPANT_NAME: {participant_name}\n"
        f"- SUBMISSION_ID: {submission_id}\n"
        f"- OVERALL_HINTS (optional): {overall_hints or ''}\n\n"
        "THEME_CATALOG (authoritative):\n"
        f"{catalog_json}\n\n"
        "THEME_SCORES (map theme_id -> integer score 0..100):\n"
        f"{scores_json}\n\n"
        "SCHEMA (for reference):\n"
        f"{_schema_reference_block()}\n"
        f"{requirements}\n"
    )
    return user


def build_messages(
    participant_name: str,
    submission_id: str,
    theme_catalog: List[Dict[str, str]],
    theme_scores: Dict[str, int],
    overall_hints: str = "",
) -> List[Dict[str, str]]:
    """
    Returns a chat message list: [{"role":"system","content":...}, {"role":"user","content":...}]
    Compatible with most chat-completions APIs.
    """
    return [
        {"role": "system", "content": get_system_message()},
        {"role": "user", "content": build_user_message(
            participant_name=participant_name,
            submission_id=submission_id,
            theme_catalog=theme_catalog,
            theme_scores=theme_scores,
            overall_hints=overall_hints,
        )},
    ]
