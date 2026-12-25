"""Configuration loading and local LLM server auto-detection (LM Studio / Ollama)."""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from sassess.data import AssessmentError

CONFIG_PATH = Path.home() / ".config" / "sassess" / "config.toml"
LOCAL_ENDPOINTS = (
  ("LM Studio", "http://localhost:1234/v1"),
  ("Ollama", "http://localhost:11434/v1"),
)
DEFAULT_TIMEOUT = 600.0


@dataclass(slots=True)
class LLMConfig:
  """Resolved OpenAI-compatible endpoint settings."""

  model: str | None = None
  base_url: str = "http://localhost:1234/v1"
  api_key: str = "local"
  temperature: float = 0.0
  max_steps: int = 12
  request_timeout: float = DEFAULT_TIMEOUT
  detected_provider: str | None = None


def load_user_config(path: Path | None = None) -> dict[str, Any]:
  """Read ~/.config/sassess/config.toml if present."""
  target = path or CONFIG_PATH
  if not target.is_file():
    return {}
  try:
    with target.open("rb") as fh:
      data = tomllib.load(fh)
    return data if isinstance(data, dict) else {}
  except Exception:
    return {}


def _probe_models(
  base_url: str,
  *,
  api_key: str = "local",
  timeout: float = 1.5,
  transport: httpx.BaseTransport | None = None,
) -> list[str]:
  """Query /models on an OpenAI-compatible server; return model IDs or []."""
  try:
    with httpx.Client(
      base_url=base_url.rstrip("/"),
      headers={"Authorization": f"Bearer {api_key}"},
      timeout=timeout,
      transport=transport,
    ) as client:
      resp = client.get("/models")
      resp.raise_for_status()
      body = resp.json()
  except Exception:
    return []
  items = body.get("data") if isinstance(body, dict) else None
  if not isinstance(items, list):
    return []
  ids: list[str] = []
  for entry in items:
    if isinstance(entry, dict) and isinstance(entry.get("id"), str):
      model_id = entry["id"].strip()
      if model_id and "embed" not in model_id.lower():
        ids.append(model_id)
  return ids


def detect_local_llm(
  *,
  base_url: str | None = None,
  api_key: str = "local",
  timeout: float = 1.5,
  transport: httpx.BaseTransport | None = None,
) -> tuple[str | None, str | None, str | None]:
  """Probe local LLM servers for a loaded chat model.

  Returns ``(base_url, model_id, provider_name)`` or ``(None, None, None)``.
  """
  if base_url:
    models = _probe_models(
      base_url, api_key=api_key, timeout=timeout, transport=transport
    )
    if models:
      return base_url.rstrip("/"), models[0], "OpenAI-compatible server"
    return None, None, None

  for provider, endpoint in LOCAL_ENDPOINTS:
    models = _probe_models(
      endpoint, api_key=api_key, timeout=timeout, transport=transport
    )
    if models:
      return endpoint, models[0], provider
  return None, None, None


def resolve_llm_config(
  *,
  model: str | None = None,
  base_url: str | None = None,
  api_key: str | None = None,
  temperature: float | None = None,
  max_steps: int | None = None,
  request_timeout: float | None = None,
  no_llm: bool = False,
  auto_detect: bool = True,
  config_path: Path | None = None,
  transport: httpx.BaseTransport | None = None,
) -> LLMConfig:
  """Resolve LLM settings from CLI args -> env vars -> config.toml -> auto-detect."""
  if no_llm:
    return LLMConfig(model=None)

  file_cfg = load_user_config(config_path)
  raw_llm = file_cfg.get("llm")
  llm_section: dict[str, Any] = raw_llm if isinstance(raw_llm, dict) else {}

  resolved_url = (
    base_url
    or os.environ.get("SASSESS_BASE_URL")
    or os.environ.get("OPENAI_BASE_URL")
    or (str(llm_section["base_url"]) if llm_section.get("base_url") else None)
  )
  resolved_key = (
    api_key
    or os.environ.get("SASSESS_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or (str(llm_section["api_key"]) if llm_section.get("api_key") else "local")
  )
  resolved_model = (
    model
    or os.environ.get("SASSESS_MODEL")
    or (str(llm_section["model"]) if llm_section.get("model") else None)
  )

  def _parse_float(raw: Any, label: str, fallback: float) -> float:
    if raw is None or raw == "":
      return fallback
    try:
      val = float(raw)
    except (TypeError, ValueError):
      raise AssessmentError(f"Invalid {label}: {raw!r} (expected a number).") from None
    if not math.isfinite(val):
      raise AssessmentError(f"Invalid {label}: {raw!r} (must be finite).")
    return val

  def _parse_int(raw: Any, label: str, fallback: int) -> int:
    if raw is None or raw == "":
      return fallback
    try:
      return int(raw)
    except (TypeError, ValueError):
      raise AssessmentError(
        f"Invalid {label}: {raw!r} (expected an integer)."
      ) from None

  resolved_temp = (
    float(temperature)
    if temperature is not None
    else _parse_float(llm_section.get("temperature"), "llm.temperature", 0.0)
  )
  if not math.isfinite(resolved_temp) or resolved_temp < 0:
    raise AssessmentError(
      f"Invalid temperature: {resolved_temp!r} (must be a finite number >= 0)."
    )
  resolved_steps = (
    int(max_steps)
    if max_steps is not None
    else _parse_int(llm_section.get("max_steps"), "llm.max_steps", 12)
  )
  if resolved_steps < 1:
    raise AssessmentError(f"Invalid max_steps: {resolved_steps} (must be at least 1).")
  resolved_timeout = (
    float(request_timeout)
    if request_timeout is not None
    else _parse_float(
      os.environ.get("SASSESS_TIMEOUT") or llm_section.get("request_timeout"),
      "SASSESS_TIMEOUT / llm.request_timeout",
      DEFAULT_TIMEOUT,
    )
  )
  if not math.isfinite(resolved_timeout) or resolved_timeout <= 0:
    raise AssessmentError(
      f"Invalid timeout: {resolved_timeout:g} (must be greater than 0)."
    )

  detected_provider: str | None = None
  if resolved_model is None and auto_detect:
    found_url, found_model, provider = detect_local_llm(
      base_url=resolved_url, api_key=resolved_key, transport=transport
    )
    if found_model:
      resolved_model = found_model
      resolved_url = found_url or resolved_url
      detected_provider = provider

  return LLMConfig(
    model=resolved_model,
    base_url=(resolved_url or "http://localhost:1234/v1").rstrip("/"),
    api_key=resolved_key,
    temperature=resolved_temp,
    max_steps=max(1, resolved_steps),
    request_timeout=resolved_timeout,
    detected_provider=detected_provider,
  )


def resolve_default_option(
  key: str,
  cli_value: Any,
  *,
  env_var: str | None = None,
  default: Any = None,
  config_path: Path | None = None,
) -> Any:
  """Resolve a general CLI option with precedence: CLI -> env -> config.toml -> default."""
  if cli_value is not None:
    return cli_value
  if env_var and os.environ.get(env_var) is not None:
    return os.environ[env_var]
  file_cfg = load_user_config(config_path)
  if key in file_cfg and file_cfg[key] is not None:
    return file_cfg[key]
  return default
