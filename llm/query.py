import logging
import os
import re
import threading
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global LLM call serialisation lock (configurable)
# ---------------------------------------------------------------------------
# When using a locally-deployed model (single GPU), concurrent requests
# from the evolution main thread and the background web-search thread
# can overload the model, causing empty / truncated responses.
# This RLock serialises all LLM calls so only one thread talks to the
# model at a time.  It is re-entrant so nested query() calls from the
# same thread will not deadlock.
#
# Configurable via:
#   - task config yaml → llm.serialize_calls: true/false
#   - Programmatically: set_serialize_llm_calls(True/False)
#
# Default: enabled (safe for local models; disable for cloud APIs that
# support concurrent requests).
_llm_call_lock = threading.RLock()
_serialize_llm_calls: bool = True  # will be updated from config below


def set_serialize_llm_calls(enabled: bool) -> None:
    """Enable or disable the global LLM call serialisation lock.

    When *enabled* (default), all ``query()`` calls are serialised via
    a global ``threading.RLock`` to prevent concurrent requests from
    overloading a locally-deployed model.

    When *disabled*, ``query()`` calls are not serialised — suitable
    for cloud-hosted LLM APIs that handle concurrent requests natively.

    This can also be set via the task config yaml::

        llm:
          serialize_calls: true   # or false
    """
    global _serialize_llm_calls
    _serialize_llm_calls = enabled
    logger.info(
        "[LLM] Call serialisation %s",
        "ENABLED" if enabled else "DISABLED",
    )


class LLMEmptyResponseError(Exception):
    """Raised when the LLM returns an empty or truncated response.

    This is distinct from network-level errors: the HTTP request
    succeeded, but the response body contains no usable content.
    This is often caused by transient network instability (e.g.
    connection reset mid-stream) or server-side load shedding,
    and should be retried with a cooldown.
    """
    pass


class LLMOutputLimitError(RuntimeError):
    """The provider stopped before completing the response."""


def _check_finish_reason(finish_reason: Optional[str], max_tokens: int) -> None:
    if finish_reason == "length":
        raise LLMOutputLimitError(
            f"LLM output reached its token limit (max_tokens={max_tokens}); "
            "the partial response was rejected. Increase OPENAI_MAX_TOKENS "
            "or llm.max_tokens within the provider's supported limits."
        )

# ---------------------------------------------------------------------------
# LLM endpoint defaults
# ---------------------------------------------------------------------------
# Credentials are read from the environment so that no secret ever lives in
# the repository:
#
#   export OPENAI_BASE_URL="https://your-endpoint/v1"
#   export OPENAI_API_KEY="sk-..."
#   export OPENAI_MODEL="your-model"
#   export OPENAI_MAX_TOKENS="81920"        # optional
#
# Non-secret settings (model, max_tokens, serialize_calls) may also come from
# the task config yaml ``llm:`` section via ``configure_from_config()``.
# Environment variables always win over the config file.
_DEFAULT_MAX_TOKENS_FALLBACK = 10000


def _env_int(name: str, fallback: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return fallback
    try:
        return int(raw)
    except ValueError:
        logger.warning("[LLM] Ignoring non-integer %s=%r", name, raw)
        return fallback


DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "").strip()
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "").strip()
DEFAULT_MAX_TOKENS = _env_int("OPENAI_MAX_TOKENS", _DEFAULT_MAX_TOKENS_FALLBACK)


def resolve_model_config(cli_models, config_models=None, llm_cfg=None):
    """Resolve evolution models and the default for Wiki/search queries.

    Main models: CLI list > YAML list > OPENAI_MODEL > llm.model.
    Auxiliary queries: OPENAI_MODEL > llm.model > first main model.
    No provider-specific model is selected implicitly.
    """
    if llm_cfg is not None and not isinstance(llm_cfg, dict):
        raise ValueError("llm must be a mapping")
    cfg = dict(llm_cfg or {})
    auxiliary_model = cfg.get("model") or ""
    if not isinstance(auxiliary_model, str):
        raise ValueError("llm.model must be a model ID string")
    auxiliary_model = auxiliary_model.strip()
    env_model = os.environ.get("OPENAI_MODEL", "").strip()
    selected = cli_models if cli_models is not None else (config_models or [])
    if not isinstance(selected, (list, tuple)) or any(
        not isinstance(model, str) or not model.strip() for model in selected
    ):
        raise ValueError("llm_models must be a list of non-empty model ID strings")
    models = [model.strip() for model in selected]
    if not models and (env_model or auxiliary_model):
        models = [env_model or auxiliary_model]
    cfg["model"] = auxiliary_model or (models[0] if models else "")
    return models, cfg


def configure_from_config(llm_cfg: Optional[dict], default_model: str = "") -> None:
    """Apply the task config ``llm:`` section to the module defaults.

    API endpoints and credentials are intentionally accepted only through
    environment variables.  This prevents a local secret from being copied
    into a task config and committed accidentally.

    Recognised keys: ``model``, ``max_tokens``, ``serialize_calls``.
    """
    global DEFAULT_BASE_URL, DEFAULT_API_KEY, DEFAULT_MODEL, DEFAULT_MAX_TOKENS

    cfg = llm_cfg or {}

    DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "").strip()
    DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
    DEFAULT_MODEL = (
        os.environ.get("OPENAI_MODEL", "").strip()
        or str(cfg.get("model") or "").strip()
        or default_model.strip()
    )
    if not os.environ.get("OPENAI_MAX_TOKENS", "").strip() and cfg.get("max_tokens"):
        DEFAULT_MAX_TOKENS = int(cfg["max_tokens"])

    if "serialize_calls" in cfg:
        set_serialize_llm_calls(bool(cfg["serialize_calls"]))

    logger.info(
        "[LLM] Endpoint configured: base_url=%s, api_key=%s, max_tokens=%d",
        "<set>" if DEFAULT_BASE_URL else "<unset>",
        "<set>" if DEFAULT_API_KEY else "<unset>",
        DEFAULT_MAX_TOKENS,
    )


def endpoint_is_configured() -> bool:
    """Whether ``query`` has both halves of an endpoint to call.

    Mirrors the check inside :func:`query` so callers can fail early
    instead of discovering the missing credentials one request at a time.
    """
    return bool(DEFAULT_BASE_URL and DEFAULT_API_KEY)

# Module-level flag: once the OpenAI SDK is known to be broken (import
# failure or Pydantic serialisation bug), skip it for all future calls
# to avoid wasting time on a doomed attempt every single query.
_openai_sdk_usable: bool = True

def _clean_reasoning_tokens(content: str) -> str:
    """Remove reasoning/thinking tokens from LLM response.

    Handles Qwen3/Phi model patterns like:
    - <|end|><|start|>assistant<|channel|>final<|message|>
    - </think> tags
    """
    if not content:
        return content

    # Pattern 1: Extract content after reasoning delimiter
    delimiter_pattern = re.compile(
        r"<\|end\|>\s*<\|start\|>\s*assistant\s*<\|channel\|>\s*final\s*<\|message\|>"
    )
    delimiter_match = delimiter_pattern.search(content)
    if delimiter_match:
        final_content = content[delimiter_match.end():].strip()
        if final_content:
            logger.debug("Extracted final content after reasoning delimiter")
            return final_content

    # Pattern 2: Extract content after </think> tag
    think_end_match = re.search(r"</think>\s*", content)
    if think_end_match:
        final_content = content[think_end_match.end():].strip()
        if final_content:
            logger.debug("Extracted final content after </think> tag")
            return final_content

    # Pattern 3: Remove special tokens as fallback
    special_token_pattern = re.compile(r"<\|[a-zA-Z_]+\|>")
    if special_token_pattern.search(content):
        cleaned = special_token_pattern.sub("", content).strip()
        if cleaned:
            logger.debug("Removed special tokens from content")
            return cleaned

    return content


def _query_via_openai_sdk(
    messages: list,
    base_url: str,
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> tuple:
    """Call LLM via openai SDK. Returns (raw_content, input_tokens, output_tokens).

    Only passes model, messages, stream, max_tokens — no extra parameters.
    Raises TypeError if SDK has Pydantic serialisation issues.
    """
    import openai

    client = openai.Client(base_url=base_url, api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        stream=True,
        max_tokens=max_tokens,
    )

    collected_content = ""
    input_tokens = 0
    output_tokens = 0
    finish_reason = None
    for chunk in response:
        if chunk.choices:
            delta_content = chunk.choices[0].delta.content
            if delta_content:
                collected_content += delta_content
            finish_reason = getattr(chunk.choices[0], "finish_reason", None) or finish_reason
        if chunk.usage:
            input_tokens = getattr(chunk.usage, 'prompt_tokens', 0) or getattr(chunk.usage, 'input_tokens', 0) or 0
            output_tokens = getattr(chunk.usage, 'completion_tokens', 0) or getattr(chunk.usage, 'output_tokens', 0) or 0

    _check_finish_reason(finish_reason, max_tokens)
    return collected_content, input_tokens, output_tokens


_HTTPX_MAX_RETRIES = 3
_HTTPX_RETRY_BASE_DELAY = 5  # seconds


def _query_via_httpx(
    messages: list,
    base_url: str,
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> tuple:
    """Call LLM via raw HTTP (httpx). Returns (raw_content, input_tokens, output_tokens).

    Fallback when openai SDK is unavailable or has serialisation issues.
    Automatically retries on transient network errors (connection reset,
    connect timeout, etc.) with exponential back-off.
    """
    import time
    import httpx

    request_body = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "max_tokens": max_tokens,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_exception = None
    for attempt in range(1, _HTTPX_MAX_RETRIES + 1):
        try:
            collected_content = ""
            input_tokens = 0
            output_tokens = 0
            finish_reason = None

            with httpx.stream(
                "POST",
                f"{base_url}/chat/completions",
                json=request_body,
                headers=headers,
                timeout=600.0,
            ) as http_response:
                http_response.raise_for_status()
                for line in http_response.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[len("data: "):]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        import json as _json
                        chunk = _json.loads(data_str)
                    except (ValueError, TypeError):
                        continue

                    # Accumulate content tokens
                    choices = chunk.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        token_content = delta.get("content", "")
                        if token_content:
                            collected_content += token_content
                        finish_reason = choices[0].get("finish_reason") or finish_reason

                    # Capture usage from the final chunk (if provided)
                    usage_data = chunk.get("usage")
                    if usage_data:
                        input_tokens = usage_data.get("prompt_tokens", 0) or usage_data.get("input_tokens", 0)
                        output_tokens = usage_data.get("completion_tokens", 0) or usage_data.get("output_tokens", 0)

            _check_finish_reason(finish_reason, max_tokens)
            return collected_content, input_tokens, output_tokens

        except (httpx.ReadError, httpx.ConnectError, httpx.RemoteProtocolError,
                httpx.ConnectTimeout, ConnectionResetError, OSError) as net_err:
            last_exception = net_err
            if attempt < _HTTPX_MAX_RETRIES:
                delay = _HTTPX_RETRY_BASE_DELAY * (2 ** (attempt - 1))
                logger.warning(
                    "[LLM] Network error on attempt %d/%d: %s — "
                    "retrying in %ds",
                    attempt, _HTTPX_MAX_RETRIES, net_err, delay,
                )
                time.sleep(delay)
            else:
                logger.error(
                    "[LLM] Network error on attempt %d/%d: %s — "
                    "no more retries",
                    attempt, _HTTPX_MAX_RETRIES, net_err,
                )

    raise last_exception  # type: ignore[misc]


def query(
    model_name: str = "",
    msg: str = "",
    system_msg: str = "",
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    **kwargs,
) -> str:
    """Query an LLM using an OpenAI-compatible API.

    The endpoint is taken from the ``OPENAI_BASE_URL`` / ``OPENAI_API_KEY``
    environment variables unless overridden by the arguments below.
    Only model, messages, stream and max_tokens are sent to the API —
    no extra parameters are supported.

    Args:
        model_name: The model name to use (default: ``DEFAULT_MODEL``).
        msg: The user message.
        system_msg: The system message.
        temperature: Unused (kept for API compatibility).
        max_tokens: Response token budget (default: ``DEFAULT_MAX_TOKENS``).
        base_url: API base URL (default: ``OPENAI_BASE_URL``).
        api_key: API key (default: ``OPENAI_API_KEY``).
        **kwargs: Ignored (kept for API compatibility).

    Returns:
        The LLM response content as a string.

    Raises:
        RuntimeError: If no endpoint/model is configured, or if both the
            openai SDK and httpx are unavailable.
        Exception: If the API call fails.
    """
    actual_base_url = base_url or DEFAULT_BASE_URL
    actual_api_key = api_key or DEFAULT_API_KEY

    if not actual_base_url or not actual_api_key:
        raise RuntimeError(
            "No LLM endpoint configured. Set the OPENAI_BASE_URL and "
            "OPENAI_API_KEY environment variables before running evolution."
        )

    # Build messages
    messages = []
    if system_msg:
        messages.append({"role": "system", "content": system_msg})
    if msg:
        messages.append({"role": "user", "content": msg})

    actual_model = (model_name or DEFAULT_MODEL).strip()
    if not actual_model:
        raise RuntimeError(
            "No LLM model configured. Set OPENAI_MODEL, llm.model, "
            "or --llm_models before running evolution."
        )
    actual_max_tokens = max_tokens or DEFAULT_MAX_TOKENS

    logger.info(
        f"[LLM Query] model={actual_model}, "
        f"max_tokens={actual_max_tokens}, "
        "base_url=<set>, "
        f"system_msg_len={len(system_msg)}, "
        f"user_msg_len={len(msg)}"
    )

    # Optionally acquire global lock to prevent concurrent LLM calls.
    # For locally-deployed models (single GPU), concurrent requests
    # cause resource contention → empty/truncated responses.
    # Disable via the task config yaml → llm.serialize_calls: false
    # or programmatically via set_serialize_llm_calls(False).
    if _serialize_llm_calls:
        with _llm_call_lock:
            return _query_locked(
                messages, actual_model, actual_max_tokens,
                actual_base_url, actual_api_key,
            )
    else:
        return _query_locked(
            messages, actual_model, actual_max_tokens,
            actual_base_url, actual_api_key,
        )


def _query_locked(
    messages: list,
    actual_model: str,
    actual_max_tokens: int,
    actual_base_url: str,
    actual_api_key: str,
) -> str:
    """Execute the LLM query (must be called under ``_llm_call_lock``).

    Separated from ``query()`` to keep the lock scope clear.
    """
    try:
        raw_content: str = ""
        input_tokens: int = 0
        output_tokens: int = 0

        # Strategy: try openai SDK first, fall back to httpx on
        # ImportError (SDK not installed) or TypeError (Pydantic
        # serialisation mismatch, e.g. by_alias / PyBool issue).
        # Once the SDK is known to be broken, skip it permanently
        # to avoid wasting time on every subsequent call.
        global _openai_sdk_usable

        if _openai_sdk_usable:
            try:
                raw_content, input_tokens, output_tokens = _query_via_openai_sdk(
                    messages, actual_base_url, actual_api_key,
                    model_name=actual_model, max_tokens=actual_max_tokens,
                )
            except ImportError:
                _openai_sdk_usable = False
                logger.info(
                    "[LLM] openai package not installed — "
                    "permanently switching to httpx"
                )
                raw_content, input_tokens, output_tokens = _query_via_httpx(
                    messages, actual_base_url, actual_api_key,
                    model_name=actual_model, max_tokens=actual_max_tokens,
                )
            except TypeError as sdk_err:
                _openai_sdk_usable = False
                logger.info(
                    "[LLM] OpenAI SDK serialisation issue (%s) — "
                    "permanently switching to httpx",
                    sdk_err,
                )
                raw_content, input_tokens, output_tokens = _query_via_httpx(
                    messages, actual_base_url, actual_api_key,
                    model_name=actual_model, max_tokens=actual_max_tokens,
                )
        else:
            raw_content, input_tokens, output_tokens = _query_via_httpx(
                messages, actual_base_url, actual_api_key,
                model_name=actual_model, max_tokens=actual_max_tokens,
            )

        logger.info(
            f"[LLM Response] input_tokens={input_tokens}, "
            f"output_tokens={output_tokens}, "
            f"raw_len={len(raw_content)}"
        )

        # Detect empty / truncated responses — likely caused by
        # transient network issues (connection reset mid-stream,
        # server-side load shedding, etc.).
        if not raw_content or not raw_content.strip():
            raise LLMEmptyResponseError(
                f"LLM returned empty response "
                f"(input_tokens={input_tokens}, "
                f"output_tokens={output_tokens})"
            )

        # Clean reasoning tokens from response
        content = _clean_reasoning_tokens(raw_content)

        # Post-cleaning empty check: if raw_content was non-empty but
        # consisted entirely of reasoning/thinking tokens (e.g.
        #  with no final answer), treat it as an
        # empty response — the LLM likely failed to produce output.
        if not content or not content.strip():
            raise LLMEmptyResponseError(
                f"LLM response was empty after cleaning reasoning "
                f"tokens (raw_len={len(raw_content)}, "
                f"input_tokens={input_tokens}, "
                f"output_tokens={output_tokens})"
            )

        if content:
            preview = content[:200].replace("\n", "\\n")
            logger.debug(f"[LLM Response Preview] {preview}...")

        return content

    except LLMEmptyResponseError:
        # Re-raise without wrapping — caller needs to distinguish this
        raise
    except Exception as e:
        logger.error(f"[LLM Error] Query failed: {e}", exc_info=True)
        raise
