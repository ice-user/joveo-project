"""Chat model construction, fallback wiring and structured output with retry."""

import logging
import time

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from .config import ConfigError, Settings

log = logging.getLogger("talent_scout.llm")


class LLMError(RuntimeError):
    """The primary and fallback models both failed. Callers fall back to deterministic behaviour."""


def get_llm(settings: Settings, model: str) -> BaseChatModel:
    """Build a chat model for the configured provider.

    Temperature is only sent when LLM_TEMPERATURE is set: Claude 5.x rejects non-default values.
    """
    options = {"model": model, "api_key": settings.llm_api_key, "timeout": 120, "max_retries": 2}
    if settings.llm_temperature is not None:
        options["temperature"] = settings.llm_temperature
    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(max_tokens=16000, **options)
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(**options)
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(**options)


class LLMClient:
    """The only two things the graph asks of a model: structured output and tool calls."""

    def __init__(self, primary: BaseChatModel, fallback: BaseChatModel | None = None, debug: bool = False):
        self.primary = primary
        self.fallback = fallback
        self.debug = debug

    def structured(self, schema: type[BaseModel], messages: list[BaseMessage]) -> BaseModel:
        """Return a validated instance of schema: 2 tries on the primary, then 2 on the fallback.

        method="json_schema" uses the provider's native structured output. Forced tool choice, the
        LangChain default for Anthropic, is rejected by Claude Sonnet 5.5.
        """

        def require_instance(value):
            if not isinstance(value, schema):
                raise ValueError("model did not return the requested structure")
            return value

        def chain(model):
            runnable = model.with_structured_output(schema, method="json_schema") | RunnableLambda(require_instance)
            return runnable.with_retry(stop_after_attempt=2, wait_exponential_jitter=False)

        runnable = chain(self.primary)
        if self.fallback is not None:
            runnable = runnable.with_fallbacks([chain(self.fallback)])
        return self._invoke(runnable, messages, schema.__name__)

    def with_tools(self, tools: list, messages: list[BaseMessage]) -> AIMessage:
        """One tool-calling turn, with the fallback model if the primary fails."""
        runnable = self.primary.bind_tools(tools).with_retry(stop_after_attempt=2, wait_exponential_jitter=False)
        if self.fallback is not None:
            runnable = runnable.with_fallbacks([self.fallback.bind_tools(tools).with_retry(stop_after_attempt=2, wait_exponential_jitter=False)])
        return self._invoke(runnable, messages, "tool_call")

    def _invoke(self, runnable, messages, label):
        started = time.monotonic()
        if self.debug:
            log.info("prompt for %s: %s", label, [m.content for m in messages])
        try:
            result = runnable.invoke(messages)
        except Exception as exc:  # provider SDKs raise many types; all mean "no usable answer"
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            if status in (401, 403, 404):
                # A setup mistake: degrading quietly would only produce confusing output.
                raise ConfigError(
                    f"The LLM provider rejected the request (HTTP {status}). "
                    "Check the API key and model name in .env."
                ) from exc
            log.warning("llm call %s failed: %s", label, type(exc).__name__)
            raise LLMError(f"{label}: {type(exc).__name__}") from exc
        log.info("llm call %s took %.1fs", label, time.monotonic() - started)
        return result


def build_llm_client(settings: Settings) -> LLMClient:
    fallback = get_llm(settings, settings.llm_fallback_model) if settings.llm_fallback_model else None
    return LLMClient(get_llm(settings, settings.llm_model), fallback, settings.debug)
