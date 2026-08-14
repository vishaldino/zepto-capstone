"""
llm_client.py
-------------
OPTIONAL, ungraded extension. Only imported/used when MOCK_LLM=0. Wraps
calls to a real LLM (e.g. Groq's free tier, console.groq.com — no credit
card required) and validates output against AnswerResponse, retrying up to
2 additional times with a corrective instruction on schema-validation
failure before giving up.

Not required for the graded submission: the required baseline (MOCK_LLM
unset or 1) never imports this module.
"""
import os
import json
from pydantic import ValidationError
from schemas import AnswerResponse

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")


def _call_groq(prompt: str) -> str:
    from groq import Groq  # pip install groq
    client = Groq(api_key=GROQ_API_KEY)
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


def classify_intent_llm(query: str) -> str:
    prompt = (
        "Classify this customer support query as exactly one word: "
        "'policy_question' if it needs Zepto policy info (delivery, returns, "
        "membership, tracking, cancellation, gift cards, support hours), "
        f"otherwise 'general_question'.\nQuery: {query}\nAnswer with one word only:"
    )
    raw = _call_groq(prompt).strip().lower()
    return "policy_question" if "policy" in raw else "general_question"


def _validate_with_retry(raw_json_producer, sources, max_retries=2):
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            raw = raw_json_producer(corrective=last_error)
            data = json.loads(raw)
            data.setdefault("sources", sources)
            validated = AnswerResponse(**data)
            return validated.answer, validated.confidence
        except (ValidationError, json.JSONDecodeError) as e:
            last_error = str(e)
    return "Error: could not produce a schema-valid answer after retries.", 0.0


def generate_answer_llm(prompt: str, sources=None):
    sources = sources or []

    def producer(corrective=None):
        full_prompt = prompt
        if corrective:
            full_prompt += (
                f"\n\nYour previous output failed validation: {corrective}. "
                "Respond with ONLY valid JSON: {\"answer\": str, \"confidence\": float 0-1}."
            )
        else:
            full_prompt += "\n\nRespond with ONLY valid JSON: {\"answer\": str, \"confidence\": float 0-1}."
        return _call_groq(full_prompt)

    return _validate_with_retry(producer, sources)


def generate_direct_llm(query: str):
    def producer(corrective=None):
        base = (
            f"Answer this general (non-policy) question briefly: {query}\n"
            "Respond with ONLY valid JSON: {\"answer\": str, \"confidence\": float 0-1}."
        )
        if corrective:
            base += f"\nPrevious output failed validation: {corrective}."
        return _call_groq(base)

    return _validate_with_retry(producer, [])
