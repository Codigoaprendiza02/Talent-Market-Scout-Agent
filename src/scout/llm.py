"""LLM factory and structured-output invocation with retry and fallback."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable, TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from scout.config import (
    BRIEF_MODEL,
    EXTRACTION_MODEL,
    FALLBACK_MODEL,
    LLM_MAX_VALIDATION_RETRIES,
)

T = TypeVar("T", bound=BaseModel)

# Models using fixed sampling defaults emit a UserWarning if temperature is passed.
_FIXED_SAMPLING_PREFIXES = ("gemini-3.5-flash-lite", "gemini-3.8-flash")


def _supports_temperature(model_name: str) -> bool:
    short = model_name.split(":", 1)[-1].lower()
    return not any(short.startswith(prefix) for prefix in _FIXED_SAMPLING_PREFIXES)


@lru_cache(maxsize=16)
def _cached_chat_model(model_name: str, temperature: float | None) -> BaseChatModel:
    kwargs: dict[str, Any] = {}
    if temperature is not None and _supports_temperature(model_name):
        kwargs["temperature"] = temperature
    return init_chat_model(model_name, **kwargs)


def get_chat_model(
    model_name: str = EXTRACTION_MODEL,
    *,
    temperature: float | None = 0.0,
) -> BaseChatModel:
    """Return a cached chat model via LangChain's init_chat_model."""
    return _cached_chat_model(model_name, temperature)


def _invoke_once(
    model: Any,
    schema: type[T],
    messages: list[BaseMessage],
) -> T:
    if callable(model) and not hasattr(model, "with_structured_output"):
        result = model(messages, schema)
    else:
        structured = model.with_structured_output(schema)
        result = structured.invoke(messages)

    if isinstance(result, schema):
        return result
    return schema.model_validate(result)


def invoke_structured(
    schema: type[T],
    messages: list[BaseMessage],
    *,
    primary_model: str = EXTRACTION_MODEL,
    fallback_model: str = FALLBACK_MODEL,
    max_retries: int = LLM_MAX_VALIDATION_RETRIES,
    llm: Any | None = None,
    fallback_llm: Any | None = None,
    validator: Callable[[T], None] | None = None,
) -> T:
    """Call a structured-output LLM with validation retries and model fallback."""
    primary = llm if llm is not None else get_chat_model(primary_model)
    current_messages = list(messages)
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            parsed = _invoke_once(primary, schema, current_messages)
            if validator is not None:
                validator(parsed)
            return parsed
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                current_messages = current_messages + [
                    HumanMessage(
                        content=(
                            f"Your previous output failed validation ({exc}). "
                            f"Return valid JSON strictly matching the {schema.__name__} schema."
                        )
                    )
                ]

    effective_fallback = (
        EXTRACTION_MODEL
        if fallback_model == primary_model and primary_model != EXTRACTION_MODEL
        else fallback_model
    )
    # Try fallback model if distinct from primary or explicitly supplied.
    if fallback_llm is not None or (llm is None and effective_fallback and effective_fallback != primary_model):
        secondary = (
            fallback_llm if fallback_llm is not None else get_chat_model(effective_fallback)
        )
        try:
            parsed = _invoke_once(secondary, schema, list(messages))
            if validator is not None:
                validator(parsed)
            return parsed
        except Exception as exc:
            last_error = exc

    assert last_error is not None
    raise last_error


def get_brief_model() -> BaseChatModel:
    """Return the stronger configured model for narrative brief synthesis."""
    return get_chat_model(BRIEF_MODEL)
