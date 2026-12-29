import json
import os
import re
import urllib.error
import urllib.request

from dotenv import load_dotenv


load_dotenv()


def _config_value(name, default=""):
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        return str(st.secrets.get(name, default))
    except Exception:
        return default


LLM_PROVIDER = _config_value("LLM_PROVIDER", "ollama").strip().lower()
MODEL_NAME = (
    _config_value("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if LLM_PROVIDER == "gemini"
    else _config_value("OLLAMA_MODEL", "qwen3:4b").strip()
)
BASE_URL = _config_value("OLLAMA_BASE_URL", "http://localhost:11434").strip()
GEMINI_API_KEY = _config_value("GEMINI_API_KEY").strip()

try:
    REQUEST_TIMEOUT = float(_config_value("LLM_TIMEOUT", "180"))
except ValueError:
    REQUEST_TIMEOUT = 180.0
if REQUEST_TIMEOUT <= 0:
    REQUEST_TIMEOUT = 180.0

_ollama_client = None
if LLM_PROVIDER == "ollama":
    from ollama import Client

    _ollama_client = Client(host=BASE_URL, timeout=REQUEST_TIMEOUT)
elif LLM_PROVIDER != "gemini":
    raise ValueError("LLM_PROVIDER must be either 'ollama' or 'gemini'.")


def _chat_ollama(prompt, *, json_mode=False):
    options = {
        "temperature": 0.2 if json_mode else 0.1,
        "num_predict": 320 if json_mode else 768,
    }
    response = _ollama_client.chat(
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


def _chat_gemini(prompt, *, json_mode=False):
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "Gemini is selected, but GEMINI_API_KEY is not configured in app secrets."
        )

    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{MODEL_NAME}:generateContent"
    )
    generation_config = {
        "temperature": 0.2 if json_mode else 0.1,
        "maxOutputTokens": 320 if json_mode else 768,
    }
    if json_mode:
        generation_config["responseMimeType"] = "application/json"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": generation_config,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        try:
            details = json.loads(error.read().decode("utf-8"))
            message = details.get("error", {}).get("message", "request rejected")
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            message = "request rejected"
        raise RuntimeError(f"Gemini API error ({error.code}): {message}") from None
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError(f"Could not reach Gemini API: {error}") from None

    candidates = result.get("candidates", [])
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    content = "".join(
        part.get("text", "") for part in parts if isinstance(part, dict)
    ).strip()
    if not content:
        feedback = result.get("promptFeedback", {}).get("blockReason")
        if feedback:
            raise RuntimeError(f"Gemini blocked the request: {feedback}")
        raise RuntimeError("Gemini returned an empty response.")
    return content


def _chat(prompt, *, json_mode=False):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("The LLM prompt must be a non-empty string.")
    if LLM_PROVIDER == "gemini":
        return _chat_gemini(prompt, json_mode=json_mode)
    return _chat_ollama(prompt, json_mode=json_mode)


def generate_text(prompt):
    return _chat(prompt)


def generate_json(prompt):
    content = _chat(prompt, json_mode=True)
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        fenced = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", content, re.I | re.S)
        if not fenced:
            raise ValueError(f"{LLM_PROVIDER} returned invalid JSON.")
        value = json.loads(fenced.group(1))
    if not isinstance(value, dict):
        raise ValueError(f"{LLM_PROVIDER} JSON responses must be JSON objects.")
    return value
