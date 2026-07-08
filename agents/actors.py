"""Actor selection — pick the LLM backend by name (the provider setting).

One place to choose between GeminiActor and OpenAIActor. Resolution order for
both provider and model: explicit argument > environment variable > default.

  AGENT_PROVIDER = gemini | openai      (default: gemini)
  AGENT_MODEL    = <model id>           (default: the provider's own default)

Importing this module does NOT import the openai/google SDKs' heavy parts or
require any API key — only instantiating the chosen actor does.
"""
from __future__ import annotations

import os

from .gemini import DEFAULT_MODEL as GEMINI_DEFAULT_MODEL
from .gemini import GeminiActor
from .openai_actor import DEFAULT_MODEL as OPENAI_DEFAULT_MODEL
from .openai_actor import OpenAIActor

# provider name -> (actor class, its default model)
PROVIDERS: dict[str, tuple[type, str]] = {
    "gemini": (GeminiActor, GEMINI_DEFAULT_MODEL),
    "openai": (OpenAIActor, OPENAI_DEFAULT_MODEL),
}

DEFAULT_PROVIDER = "openai"


def resolve(provider: str | None = None, model: str | None = None) -> tuple[str, str]:
    """Resolve the provider name and model id from arg > env > default.

    Args:
        provider: Explicit provider name, or None to read AGENT_PROVIDER / default.
        model: Explicit model id, or None to read AGENT_MODEL / provider default.

    Returns:
        (provider, model) — both lowercased/normalized.

    Raises:
        ValueError: If the resolved provider is not a known backend.
    """
    provider = (provider or os.environ.get("AGENT_PROVIDER") or DEFAULT_PROVIDER).lower()
    if provider not in PROVIDERS:
        raise ValueError(
            f"unknown provider {provider!r}; choose from {sorted(PROVIDERS)}"
        )
    _cls, default_model = PROVIDERS[provider]
    model = model or os.environ.get("AGENT_MODEL") or default_model
    return provider, model


def make_actor(provider: str | None = None, model: str | None = None):
    """Build the configured actor.

    Args:
        provider: Backend name; None -> AGENT_PROVIDER env or the default.
        model: Model id; None -> AGENT_MODEL env or the provider's default.

    Returns:
        A ready actor (GeminiActor or OpenAIActor) implementing the Actor
        protocol.
    """
    provider, model = resolve(provider, model)
    actor_cls, _default = PROVIDERS[provider]
    return actor_cls(model=model)
