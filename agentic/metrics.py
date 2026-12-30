"""Mesure des appels de génération réels, y compris Text-to-SQL."""
from contextvars import ContextVar
from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter
from langchain_ollama import ChatOllama
from agentic.config import MODEL_NAME, NUM_CTX, NUM_PREDICT, LLM_TIMEOUT, KEEP_ALIVE

_current = ContextVar("llm_metrics", default=None)


@contextmanager
def measure():
    data = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
            "missing_usage_calls": 0, "llm_duration_s": 0.0}
    token = _current.set(data)
    try:
        yield data
    finally:
        _current.reset(token)


def start_call():
    data = _current.get()
    if data is not None:
        data["llm_calls"] += 1
        data["missing_usage_calls"] += 1


def record_usage(input_tokens, output_tokens):
    data = _current.get()
    if data is not None and input_tokens is not None and output_tokens is not None:
        data["input_tokens"] += int(input_tokens)
        data["output_tokens"] += int(output_tokens)
        data["missing_usage_calls"] -= 1


def record_duration(elapsed):
    data = _current.get()
    if data is not None:
        data["llm_duration_s"] += elapsed


@lru_cache(maxsize=4)
def get_model(json_mode, max_tokens):
    options = {"model": MODEL_NAME, "temperature": 0, "num_ctx": NUM_CTX,
               "num_predict": max_tokens, "keep_alive": KEEP_ALIVE,
               "client_kwargs": {"timeout": LLM_TIMEOUT}}
    if json_mode:
        options["format"] = "json"
    return ChatOllama(**options)


def call_llm(prompt, json_mode=False, max_tokens=NUM_PREDICT):
    """Réutilise les clients Ollama ; borne la longueur de génération."""
    start_call()
    started = perf_counter()
    try:
        response = get_model(json_mode, max_tokens).invoke(prompt)
        usage = response.usage_metadata or {}
        meta = response.response_metadata or {}
        record_usage(usage.get("input_tokens", meta.get("prompt_eval_count")),
                     usage.get("output_tokens", meta.get("eval_count")))
        if not isinstance(response.content, str):
            raise ValueError("Réponse LLM non textuelle.")
        return response.content.strip()
    finally:
        record_duration(perf_counter() - started)


def summary(data):
    missing = data["missing_usage_calls"]
    return {**data, "llm_duration_s": round(data["llm_duration_s"], 3),
            "total_tokens": (data["input_tokens"] + data["output_tokens"]
                             if not missing else None),
            "usage_complete": missing == 0}
