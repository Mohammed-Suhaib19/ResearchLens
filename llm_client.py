import json
import os
import re

from dotenv import load_dotenv
from ollama import Client


load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
if LLM_PROVIDER != "ollama":
    raise ValueError("ResearchLens currently supports the local Ollama provider only.")

MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen3:4b").strip() or "qwen3:4b"
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
try:
    REQUEST_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
except ValueError:
    REQUEST_TIMEOUT = 120.0
if REQUEST_TIMEOUT <= 0:
    REQUEST_TIMEOUT = 120.0

client = Client(host=BASE_URL, timeout=REQUEST_TIMEOUT)


def _chat(prompt, *, json_mode=False):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("The LLM prompt must be a non-empty string.")
    options = {
        "temperature": 0.2 if json_mode else 0.1,
        "num_predict": 320 if json_mode else 768,
    }
    response = client.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        format="json" if json_mode else "",
        options=options,
    )
    content = getattr(getattr(response, "message", None), "content", None)
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Ollama returned an empty response.")
    return content.strip()


def generate_text(prompt):
    return _chat(prompt)


def generate_json(prompt):
    content = _chat(prompt, json_mode=True)
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        # Some model versions wrap otherwise valid JSON in a Markdown fence.
        fenced = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", content, re.I | re.S)
        if not fenced:
            raise ValueError("Ollama returned invalid JSON.")
        value = json.loads(fenced.group(1))
    if not isinstance(value, dict):
        raise ValueError("Ollama JSON responses must be JSON objects.")
    return value
