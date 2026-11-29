import re
from typing import Any

from langchain_anthropic import ChatAnthropic

from .base_client import BaseLLMClient, normalize_content
from .validators import validate_model

_PASSTHROUGH_KWARGS = (
    "timeout", "max_retries", "api_key", "max_tokens", "temperature",
    "callbacks", "http_client", "http_async_client", "effort",
)

# Anthropic's extended-thinking ``effort`` parameter is accepted by Opus 4.5+,
# Sonnet 4.6+, Haiku 5.5+, and the Claude 5 family (Sonnet 5, Opus 5.5, Fable 5).
# Sonnet 4.5 and Haiku 4.5 400 with ``"This model does not support the effort
# parameter"`` (#831). Haiku 5.5 takes effort and defaults it to ``medium``. Versions may be dotted (``opus-4-8``) or single-number (``sonnet-5``,
# ``fable-5``), and a snapshot carries its date (``sonnet-4-20250514``), which is
# not a minor version; the per-family minimum below is forward-compatible.
_EFFORT_EXACT = {
    "claude-mythos-preview",  # non-standard preview name; effort-capable
    "claude-mythos-5",        # Fable 5 twin (Project Glasswing); effort-capable
}
_EFFORT_MODEL = re.compile(r"^claude-(opus|sonnet|haiku|fable)-(\d+)(?:-(\d{1,2}))?(?:-\d{8})?$")
_EFFORT_MIN_VERSION = {"opus": (4, 5), "sonnet": (4, 6), "haiku": (5, 5), "fable": (5, 0)}


# Models that reject forced ``tool_choice`` (``any`` / ``tool``), which is how
# langchain-anthropic's default ``with_structured_output(method="function_calling")``
# binds: the Fable/Mythos family (thinking always on) and Opus/Sonnet 5.5+.
# Bind them with the native structured-outputs API (``method="json_schema"``).
#
# langchain-anthropic >= 1.7.6 no longer 400s on opus-5-5 / sonnet-5-5; it
# quietly rebinds with ``tool_choice="auto"``. That lets the model answer in
# prose, and ``invoke_structured`` then pays for a free-text retry, so the
# Trader / Research Manager / Portfolio Manager can still degrade. json_schema
# is constrained decoding, which cannot. Haiku 5.5 accepts forced tool_choice
# (the reply skips thinking), so it keeps the default.
_ALWAYS_ON_THINKING = re.compile(r"^claude-(fable|mythos)-")
_NO_FORCED_TOOL_MIN_VERSION = {"opus": (5, 5), "sonnet": (5, 5)}


def requires_json_schema_structured_output(model: str) -> bool:
    """Whether structured output must use ``method="json_schema"`` for this model."""
    model_lc = model.lower()
    if _ALWAYS_ON_THINKING.match(model_lc):
        return True
    match = _EFFORT_MODEL.match(model_lc)
    if not match or match.group(1) not in _NO_FORCED_TOOL_MIN_VERSION:
        return False
    version = (int(match.group(2)), int(match.group(3)) if match.group(3) else 0)
    return version >= _NO_FORCED_TOOL_MIN_VERSION[match.group(1)]


def _supports_effort(model: str) -> bool:
    """Whether Anthropic accepts the ``effort`` parameter for this model."""
    model_lc = model.lower()
    if model_lc in _EFFORT_EXACT:
        return True
    match = _EFFORT_MODEL.match(model_lc)
    if not match:
        return False
    family = match.group(1)
    major = int(match.group(2))
    minor = int(match.group(3)) if match.group(3) else 0
    return (major, minor) >= _EFFORT_MIN_VERSION[family]


class NormalizedChatAnthropic(ChatAnthropic):
    """ChatAnthropic with normalized content output.

    Claude models with extended thinking or tool use return content as a
    list of typed blocks. This normalizes to string for consistent
    downstream handling.
    """

    def invoke(self, input, config=None, **kwargs):
        return normalize_content(super().invoke(input, config, **kwargs))


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic Claude models."""

    def __init__(self, model: str, base_url: str | None = None, **kwargs):
        super().__init__(model, base_url, **kwargs)

    def get_llm(self) -> Any:
        """Return configured ChatAnthropic instance."""
        self.warn_if_unknown_model()
        llm_kwargs = {"model": self.model}

        if self.base_url:
            llm_kwargs["base_url"] = self.base_url

        for key in _PASSTHROUGH_KWARGS:
            if key not in self.kwargs:
                continue
            if key == "effort" and not _supports_effort(self.model):
                continue
            llm_kwargs[key] = self.kwargs[key]

        # Opt-in Anthropic prompt caching: the top-level auto-cache request
        # param caches the last cacheable block of every request. Reads bill
        # at 0.1x, writes at 1.25x — so this pays off when prompts share a
        # growing prefix (analyst tool loops, multi-round debates at
        # depth >= 2) and is roughly a wash for single-shot calls at depth 1.
        if self.kwargs.get("prompt_caching"):
            llm_kwargs["model_kwargs"] = {"cache_control": {"type": "ephemeral"}}

        return NormalizedChatAnthropic(**llm_kwargs)

    def validate_model(self) -> bool:
        """Validate model for Anthropic."""
        return validate_model("anthropic", self.model)
