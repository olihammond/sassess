"""Direct in-process local LLM refinement and interpretation loop.

Calls :class:`sassess.fitting.AnalysisState` methods directly — no MCP server,
no subprocesses, no JSON-RPC wrapper. Tolerates OpenAI tool_calls, ``<think>``
blocks, ``<tool_call>`` XML tags, and fenced JSON blocks from local models.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from sassess.config import LLMConfig
from sassess.data import AssessmentError
from sassess.fitting import AnalysisState, model_info

MAX_TOOL_RESULT_CHARS = 8_000

SYSTEM_PROMPT = """
You are refining a small-angle scattering (SAS) model fit.
The deterministic guided analysis has ALREADY been run; its result is in the user message.
Work only with the provided tools.

Do this, in order:
1. Compare the candidates with what is known about the sample and curve features
   (including intermediate-Q decay slope). If a different fitted candidate is
   physically more plausible — or a well-ranked candidate has
   limited_iterations=true — switch to it with select_candidate and refine it.
   If the sample or curve features suggest a shape that was not tried, try it
   with set_model followed by run_fit.
2. If the selected fit's diagnostics list actionable issues, act on ONE issue
   at a time with set_parameter or set_polydispersity, then call run_fit.
   Make at most three refinements. Stop early when the verdict is good or
   acceptable and no actionable issue remains. Every change must be followed by
   run_fit before finishing.
3. Reply WITHOUT calling a tool to finish. Write a concise scientific
   interpretation: the model chosen and why, each fitted value with its
   uncertainty and unit (lengths are in Å), the reduced chi-squared and
   verdict, and any remaining doubts or degeneracies.

Rules:
- Quote numbers exactly as the tools return them. Never invent values.
- A low chi-squared means a model CAN describe the data, not that it is unique.
- Prefer the simpler model when candidates are marked close_to_best.
- Do not re-fit a model that already failed badly in candidates unless you are
  adding a structure factor or fixing a known physical parameter.
- If an exploratory set_model fit turns out worse than an earlier candidate,
  call select_candidate to switch back to the best model before finishing so
  the report matches your interpretation.
- Keep SLD parameters fixed unless the user gave their values.
- Never fix a parameter at its own fitted value (vary=false without an
  independently known value): that leaves chi-squared unchanged while
  artificially shrinking uncertainties.
- Report strong correlations honestly rather than hiding them.
""".strip()

SERIES_SYSTEM_PROMPT = """
You are interpreting a joint small-angle scattering (SAS) fit to a series of curves
(such as a contrast-variation or concentration series). Write a concise scientific
interpretation: the winning model and why (mentioning close competitors), the shared
structural parameters with uncertainties and units (lengths in Å, SLDs in 10^-6 Å^-2),
the joint and per-curve reduced chi-squared, and any remaining limitations.
Quote numbers strictly from the supplied JSON; never invent values.
""".strip()

TOOL_DEFINITIONS: list[dict[str, Any]] = [
  {
    "type": "function",
    "function": {
      "name": "select_candidate",
      "description": "Switch the active fit to another already-fitted candidate model.",
      "parameters": {
        "type": "object",
        "properties": {
          "model": {
            "type": "string",
            "description": "Candidate model expression, e.g. 'cylinder' or 'sphere@hardsphere'.",
          }
        },
        "required": ["model"],
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "set_model",
      "description": "Switch to a new sasmodels form factor (and optional structure factor). Follow with run_fit.",
      "parameters": {
        "type": "object",
        "properties": {
          "model": {"type": "string", "description": "sasmodels form factor name."},
          "structure_factor": {
            "type": "string",
            "description": "Optional sasmodels structure factor name.",
          },
        },
        "required": ["model"],
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "set_parameter",
      "description": "Adjust a parameter's value, bounds, or vary flag on the active model. Follow with run_fit.",
      "parameters": {
        "type": "object",
        "properties": {
          "name": {"type": "string", "description": "Parameter name."},
          "value": {"type": "number", "description": "New value."},
          "min": {"type": "number", "description": "Lower bound."},
          "max": {"type": "number", "description": "Upper bound."},
          "vary": {
            "type": "boolean",
            "description": "Whether the parameter varies in fits.",
          },
        },
        "required": ["name"],
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "set_polydispersity",
      "description": "Configure polydispersity width, distribution, and vary flag on a size parameter. Follow with run_fit.",
      "parameters": {
        "type": "object",
        "properties": {
          "parameter": {
            "type": "string",
            "description": "Polydisperse parameter name (e.g. 'radius').",
          },
          "width": {
            "type": "number",
            "description": "Relative polydispersity width (e.g. 0.1 for 10%).",
          },
          "distribution": {
            "type": "string",
            "description": "Distribution type: gaussian, schulz, lognormal, rectangle.",
          },
          "vary": {"type": "boolean", "description": "Whether to fit the width."},
        },
        "required": ["parameter", "width"],
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "run_fit",
      "description": "Fit the active model and return updated statistics, parameters, and diagnostics.",
      "parameters": {
        "type": "object",
        "properties": {
          "method": {
            "type": "string",
            "description": "Optimizer: 'lm' (default) or 'amoeba'.",
          }
        },
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "get_model_info",
      "description": "Inspect parameter names, defaults, units, and limits for a sasmodels model.",
      "parameters": {
        "type": "object",
        "properties": {
          "model": {"type": "string"},
          "structure_factor": {"type": "string"},
        },
        "required": ["model"],
      },
    },
  },
  {
    "type": "function",
    "function": {
      "name": "get_status",
      "description": "Return the current active model, parameters, candidate ranking, and last fit.",
      "parameters": {"type": "object", "properties": {}},
    },
  },
]

TOOL_NAMES = frozenset(t["function"]["name"] for t in TOOL_DEFINITIONS)
_MUTATING_TOOLS = frozenset(
  {"select_candidate", "set_model", "set_parameter", "set_polydispersity"}
)

_TEXT_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_HARMONY_TOOL_CALL = re.compile(
  r"to=functions\.([a-zA-Z0-9_]+)(?:(?!<\|channel\|>).)*?<\|message\|>\s*(\{.*?\})(?:\s*<\|(?:call|end|return)\|>|$)",
  re.DOTALL,
)
_FENCED_JSON = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)
_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)\s*", re.DOTALL | re.IGNORECASE)
_HARMONY_FINAL = re.compile(r".*<\|channel\|>final<\|message\|>", re.DOTALL)
_HARMONY_NON_FINAL = re.compile(
  r"(?:<\|start\|>assistant)?<\|channel\|>(?:analysis|commentary).*?(?:<\|(?:end|call|return)\|>|$)",
  re.DOTALL,
)
_HARMONY_TOKEN = re.compile(r"<\|[a-z_]+\|>")


def strip_thinking(text: str) -> str:
  """Remove <think> blocks and leaked Harmony channel/tool control tokens."""
  cleaned = _THINK_BLOCK.sub("", text)
  if "<|channel|>final<|message|>" in cleaned:
    cleaned = _HARMONY_FINAL.sub("", cleaned)
  cleaned = _HARMONY_NON_FINAL.sub("", cleaned)
  cleaned = _HARMONY_TOKEN.sub("", cleaned)
  return cleaned.strip()


def parse_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
  """Parse tool calls from OpenAI tool_calls, <tool_call>, Harmony, fenced JSON, or bare JSON."""
  calls: list[dict[str, Any]] = []
  for index, call in enumerate(message.get("tool_calls") or []):
    fn = call.get("function") or {}
    calls.append(
      {
        "id": call.get("id") or f"call_{index}",
        "name": str(fn.get("name") or ""),
        "arguments": fn.get("arguments"),
      }
    )
  if calls:
    return calls

  content = message.get("content")
  if not isinstance(content, str):
    return []
  for name, args_text in _HARMONY_TOOL_CALL.findall(content):
    if name in TOOL_NAMES:
      try:
        args = json.loads(args_text)
      except json.JSONDecodeError:
        args = args_text
      calls.append(
        {"id": f"harmony_call_{len(calls)}", "name": name, "arguments": args}
      )
  if calls:
    return calls

  cleaned = strip_thinking(content)
  candidates = _TEXT_TOOL_CALL.findall(cleaned)
  if not candidates:
    candidates = _FENCED_JSON.findall(cleaned)
  if not candidates and cleaned.startswith(("{", "[")) and cleaned.endswith(("}", "]")):
    candidates = [cleaned]
  for text in candidates:
    try:
      payload = json.loads(text)
    except json.JSONDecodeError:
      continue
    items = payload if isinstance(payload, list) else [payload]
    for item in items:
      if not isinstance(item, dict):
        continue
      name = item.get("name")
      args = item.get("arguments", item.get("parameters"))
      if isinstance(name, str) and name in TOOL_NAMES and args is not None:
        calls.append({"id": f"text_call_{len(calls)}", "name": name, "arguments": args})
  return calls


def decode_arguments(arguments: Any) -> dict[str, Any] | str:
  if arguments is None or arguments == "":
    return {}
  if isinstance(arguments, dict):
    return arguments
  if isinstance(arguments, str):
    try:
      decoded = json.loads(arguments)
    except json.JSONDecodeError as exc:
      return f"Tool arguments were not valid JSON ({exc.msg}). Send a JSON object."
    if isinstance(decoded, dict):
      return decoded
  return "Tool arguments must be a JSON object."


def _require_str(args: dict[str, Any], key: str, tool: str) -> str:
  value = args.get(key)
  if not isinstance(value, str) or not value.strip():
    raise AssessmentError(f"{tool} requires non-empty string argument '{key}'.")
  return value.strip()


def _optional_float(args: dict[str, Any], key: str, tool: str) -> float | None:
  value = args.get(key)
  if value is None:
    return None
  try:
    return float(value)
  except (TypeError, ValueError):
    raise AssessmentError(f"{tool} argument '{key}' must be a number.") from None


def dispatch_tool(
  state: AnalysisState, name: str, args: dict[str, Any]
) -> dict[str, Any]:
  """Execute one tool directly in-process against ``state``."""
  if name == "select_candidate":
    return state.select_candidate(_require_str(args, "model", name))
  if name == "set_model":
    sf = args.get("structure_factor")
    return state.set_model(
      _require_str(args, "model", name),
      structure_factor=str(sf).strip() if isinstance(sf, str) and sf.strip() else None,
    )
  if name == "set_parameter":
    vary = args.get("vary")
    if vary is not None and not isinstance(vary, bool):
      raise AssessmentError("set_parameter argument 'vary' must be a boolean.")
    return state.set_parameter(
      _require_str(args, "name", name),
      value=_optional_float(args, "value", name),
      min=_optional_float(args, "min", name),
      max=_optional_float(args, "max", name),
      vary=vary,
    )
  if name == "set_polydispersity":
    width = _optional_float(args, "width", name)
    if width is None:
      raise AssessmentError("set_polydispersity requires numeric argument 'width'.")
    return state.set_polydispersity(
      _require_str(args, "parameter", name),
      width=width,
      distribution=str(args.get("distribution") or "gaussian"),
      vary=bool(args.get("vary", False)),
    )
  if name == "run_fit":
    return state.run_fit(method=str(args.get("method") or "lm"))
  if name == "get_model_info":
    sf = args.get("structure_factor")
    return model_info(
      _require_str(args, "model", name),
      structure_factor=str(sf).strip() if isinstance(sf, str) and sf.strip() else None,
    )
  if name == "get_status":
    return state.status()
  return {"error": f"Unknown tool '{name}'."}


def _clip(text: str) -> str:
  if len(text) <= MAX_TOOL_RESULT_CHARS:
    return text
  return text[:MAX_TOOL_RESULT_CHARS] + " ... [truncated; call get_status]"


def _chat(
  client: httpx.Client,
  config: LLMConfig,
  messages: list[dict[str, Any]],
  tools: list[dict[str, Any]] | None,
) -> dict[str, Any]:
  payload: dict[str, Any] = {
    "model": config.model,
    "messages": messages,
    "temperature": config.temperature,
    "stream": False,
  }
  if tools:
    payload["tools"] = tools
  resp = client.post("/chat/completions", json=payload)
  resp.raise_for_status()
  body = resp.json()
  try:
    return dict(body["choices"][0]["message"])
  except (KeyError, IndexError, TypeError) as exc:
    raise ValueError(f"Unexpected chat response: {str(body)[:300]}") from exc


_NON_FITTED_CONTEXT = re.compile(
  r"(?:polydispersity|pd|initial|starting|guess|bound|bounds|min|max|limit|fixed)\s*$",
  re.IGNORECASE,
)


def check_interpretation_numbers(
  interpretation: str | None, fit: dict[str, Any] | None
) -> list[str]:
  """Flag fitted parameter values misquoted in the LLM's prose."""
  if not interpretation or not fit:
    return []
  fitted = fit.get("fitted") or {}
  mismatches: list[str] = []
  for name, entry in fitted.items():
    if not isinstance(entry, dict):
      continue
    expected = entry.get("value")
    stderr = entry.get("stderr")
    if not isinstance(expected, (int, float)) or not math.isfinite(expected):
      continue
    escaped = re.escape(name).replace("_", "[_ ]")
    pattern = re.compile(
      rf"\b{escaped}\b\s*(?:=|:|is|of|≈|~)?\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
      re.IGNORECASE,
    )
    for match in pattern.finditer(interpretation):
      prefix = interpretation[max(0, match.start() - 28) : match.start()]
      if _NON_FITTED_CONTEXT.search(prefix):
        continue
      try:
        quoted = float(match.group(1))
      except ValueError:
        continue
      tol = max(abs(expected) * 0.05, 1e-6)
      if isinstance(stderr, (int, float)) and math.isfinite(stderr):
        tol = max(tol, abs(stderr) * 0.5)
      if abs(quoted - expected) > tol:
        mismatches.append(f"{name}: text says {quoted:g}, fit gave {expected:g}")
        break
  return mismatches


def _mentions_model(text: str, expression: str) -> bool:
  """Return True if ``text`` references ``expression`` (tolerating _ / - / space)."""
  if not text or not expression:
    return False
  norm_text = re.sub(r"[\s_\-\u2010-\u2015]+", " ", text.lower())
  norm_expr = re.sub(r"[\s_\-@]+", " ", expression.lower()).strip()
  if norm_expr in norm_text:
    return True
  form = re.sub(r"[\s_\-]+", " ", expression.partition("@")[0].lower()).strip()
  return bool(form) and form in norm_text


def _format_revert_note(reverted: dict[str, Any]) -> str:
  from_chisq = reverted.get("reverted_from_chisq")
  from_label = (
    f"χ²/dof={from_chisq}" if isinstance(from_chisq, (int, float)) else "unfitted"
  )
  return (
    f"Reverted active model from {reverted['reverted_from']} ({from_label}) "
    f"to best fitted candidate {reverted['restored_model']} "
    f"(χ²/dof={reverted['restored_chisq']}) because the exploratory fit was "
    "dramatically worse."
  )


def _append_note(existing: str | None, addition: str) -> str:
  return f"{existing} {addition}".strip() if existing else addition


@dataclass
class RefinementOutcome:
  """Result of the optional LLM refinement pass."""

  interpretation: str | None = None
  note: str | None = None
  steps: int = 0
  transcript: list[dict[str, Any]] = field(default_factory=list)
  number_warnings: list[str] = field(default_factory=list)


def refine_fit(
  state: AnalysisState,
  config: LLMConfig,
  *,
  sample: str = "",
  prompt: str = "",
  transport: httpx.BaseTransport | None = None,
  on_progress: Callable[[str], None] | None = None,
) -> RefinementOutcome:
  """Let a local LLM inspect, optionally refine, and interpret the guided fit."""
  if not config.model:
    return RefinementOutcome()

  guided = state.guided_result()
  user_parts = [
    "What is known about the sample: " + (sample.strip() or "nothing was provided."),
  ]
  if prompt.strip():
    user_parts.append("Additional user instructions:\n" + prompt.strip())
  user_parts.append(
    "Guided analysis result:\n" + json.dumps(guided, ensure_ascii=False, default=str)
  )
  messages: list[dict[str, Any]] = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": "\n\n".join(user_parts)},
  ]

  note: str | None = None
  steps = 0
  reminded_unfitted = False
  reminded_regression = False
  seen_calls: dict[str, int] = {}
  mutation_revision = 0
  consecutive_errors = 0

  with httpx.Client(
    base_url=config.base_url.rstrip("/"),
    headers={"Authorization": f"Bearer {config.api_key}"},
    timeout=config.request_timeout,
    transport=transport,
  ) as client:
    use_tools: list[dict[str, Any]] | None = TOOL_DEFINITIONS
    while steps < config.max_steps:
      steps += 1
      final_turn = steps == config.max_steps
      if final_turn and use_tools and steps > 1:
        messages.append(
          {
            "role": "user",
            "content": (
              "The step budget is used up. Do not call tools. "
              "Write the final interpretation now."
            ),
          }
        )
      try:
        message = _chat(client, config, messages, None if final_turn else use_tools)
      except httpx.HTTPStatusError as exc:
        if use_tools and exc.response.status_code in (400, 404, 422, 501):
          note = (
            f"The model endpoint rejected tool calling (HTTP {exc.response.status_code}); "
            "it only interpreted the guided result."
          )
          if on_progress:
            on_progress(note)
          use_tools = None
          steps -= 1
          continue
        return RefinementOutcome(
          note=f"Model request failed: {exc}", steps=steps, transcript=messages
        )
      except (httpx.HTTPError, ValueError) as exc:
        return RefinementOutcome(
          note=f"Model request failed: {exc}", steps=steps, transcript=messages
        )

      calls = [] if final_turn or not use_tools else parse_tool_calls(message)
      if not calls:
        if (
          state.unfitted_changes
          and not reminded_unfitted
          and not final_turn
          and use_tools
        ):
          reminded_unfitted = True
          messages.append(message)
          messages.append(
            {
              "role": "user",
              "content": (
                "You made unfitted changes ("
                + "; ".join(state.unfitted_changes)
                + "). Call run_fit now so they take effect, then write your interpretation."
              ),
            }
          )
          continue
        raw_content = message.get("content")
        text = strip_thinking(raw_content) if isinstance(raw_content, str) else ""
        messages.append(message)

        reverted = state.restore_best_if_regressed()
        if reverted is not None:
          revert_note = _format_revert_note(reverted)
          note = _append_note(note, revert_note)
          if on_progress:
            on_progress(revert_note)
          same_model = reverted["reverted_from"] == reverted["restored_model"]
          needs_rewrite = (
            not text
            or same_model
            or not _mentions_model(text, str(reverted["restored_model"]))
            or bool(check_interpretation_numbers(text, state.last_fit))
          )
          if not reminded_regression and not final_turn and needs_rewrite:
            reminded_regression = True
            use_tools = None
            messages.append(
              {
                "role": "user",
                "content": (
                  f"{revert_note}\nWrite your final interpretation for the restored "
                  f"active model ({reverted['restored_model']}) using this fit result:\n"
                  + json.dumps(state.last_fit, ensure_ascii=False, default=str)
                ),
              }
            )
            continue

        if not text:
          note = _append_note(note, "The LLM returned no final interpretation text.")
        warnings = check_interpretation_numbers(text or None, state.last_fit)
        return RefinementOutcome(
          interpretation=text or None,
          note=note,
          steps=steps,
          transcript=messages,
          number_warnings=warnings,
        )

      messages.append(message)
      stop_tools = False
      for call in calls:
        tool_name = call["name"]
        if stop_tools:
          result_text = json.dumps(
            {"error": note or "Tool execution halted; write final interpretation."}
          )
        else:
          decoded = decode_arguments(call["arguments"])
          if isinstance(decoded, str):
            result_text = json.dumps({"error": decoded})
            consecutive_errors += 1
          elif tool_name not in TOOL_NAMES:
            result_text = json.dumps({"error": f"Tool '{tool_name}' is not available."})
            consecutive_errors += 1
          else:
            args_json = json.dumps(decoded, sort_keys=True, default=str)
            if tool_name in _MUTATING_TOOLS:
              sig = f"{state.current_expression}:{tool_name}:{args_json}"
            else:
              sig = f"{tool_name}:{args_json}@rev{mutation_revision}"
            seen_calls[sig] = seen_calls.get(sig, 0) + 1
            if seen_calls[sig] >= 3:
              note = _append_note(
                note, f"Stopped LLM tool loop after repeating {tool_name} 3 times."
              )
              result_text = json.dumps({"error": note})
              stop_tools = True
            else:
              if on_progress:
                on_progress(f"LLM refinement step {steps}: {tool_name}({decoded})")
              try:
                result_obj = dispatch_tool(state, tool_name, decoded)
                result_text = json.dumps(result_obj, ensure_ascii=False, default=str)
                consecutive_errors = 0
                if tool_name in _MUTATING_TOOLS:
                  mutation_revision += 1
              except Exception as exc:
                result_text = json.dumps({"error": str(exc)[:600]})
                consecutive_errors += 1

          if consecutive_errors >= 3 and not stop_tools:
            note = _append_note(
              note, "Stopped LLM tool loop after 3 consecutive tool errors."
            )
            stop_tools = True

        messages.append(
          {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": tool_name,
            "content": _clip(result_text),
          }
        )

      if stop_tools:
        use_tools = None
        messages.append(
          {
            "role": "user",
            "content": "Stop calling tools and write your final interpretation now.",
          }
        )

  reverted = state.restore_best_if_regressed()
  if reverted is not None:
    note = _append_note(note, _format_revert_note(reverted))
  return RefinementOutcome(note=note, steps=steps, transcript=messages)


def interpret_series(
  series_summary: dict[str, Any],
  config: LLMConfig,
  *,
  sample: str = "",
  prompt: str = "",
  transport: httpx.BaseTransport | None = None,
) -> RefinementOutcome:
  """Ask the local LLM to interpret a completed joint series fit (1 call)."""
  if not config.model:
    return RefinementOutcome()
  user_parts = [
    "What is known about the sample: " + (sample.strip() or "nothing was provided."),
  ]
  if prompt.strip():
    user_parts.append("Additional user instructions:\n" + prompt.strip())
  user_parts.append(
    "Joint series fit result:\n"
    + json.dumps(series_summary, ensure_ascii=False, default=str)
  )
  messages = [
    {"role": "system", "content": SERIES_SYSTEM_PROMPT},
    {"role": "user", "content": "\n\n".join(user_parts)},
  ]
  try:
    with httpx.Client(
      base_url=config.base_url.rstrip("/"),
      headers={"Authorization": f"Bearer {config.api_key}"},
      timeout=config.request_timeout,
      transport=transport,
    ) as client:
      message = _chat(client, config, messages, None)
  except (httpx.HTTPError, ValueError) as exc:
    return RefinementOutcome(
      note=f"Series interpretation failed: {exc}", steps=1, transcript=messages
    )
  raw = message.get("content")
  text = strip_thinking(raw) if isinstance(raw, str) else ""
  messages.append(message)
  return RefinementOutcome(interpretation=text or None, steps=1, transcript=messages)
