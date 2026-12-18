from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    api_key_env: str | None
    model_key: str
    label: str


PROVIDERS = (
    ProviderSpec("googleai", "GOOGLE_STUDIO_API_KEY", "google_studio_model", "Google AI Studio"),
    ProviderSpec("openrouter", "OPENROUTER_API_KEY", "openrouter_base_model", "OpenRouter"),
    ProviderSpec("deepseek", "DEEPSEEK_API_KEY", "deepseek_model", "DeepSeek"),
    ProviderSpec("opencode", "OPENCODE_API_KEY", "opencode_model", "OpenCode"),
    ProviderSpec("commandcode", "COMMANDCODE_API_KEY", "commandcode_model", "Command Code"),
    ProviderSpec("meta", "META_AI_API_KEY", "meta_model", "Meta Model API"),
    ProviderSpec("custom", "CUSTOM_API_KEY", "custom_model", "custom endpoint (OpenAI/Anthropic compatible)"),
)
PROVIDERS_BY_NAME = {spec.name: spec for spec in PROVIDERS}
PROVIDER_KEYS = frozenset(PROVIDERS_BY_NAME)
