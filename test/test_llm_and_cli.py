"""Tests for config auto-detection, direct LLM refinement, reports, and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from sassess.cli import main
from sassess.config import LLMConfig, detect_local_llm, resolve_llm_config
from sassess.fitting import AnalysisState
from sassess.llm import (
  check_interpretation_numbers,
  parse_tool_calls,
  refine_fit,
  strip_thinking,
)


def _mock_transport(handler: Any) -> httpx.MockTransport:
  return httpx.MockTransport(handler)


def test_config_toml_and_auto_detect(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.delenv("SASSESS_MODEL", raising=False)
  monkeypatch.delenv("SASSESS_BASE_URL", raising=False)
  monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

  def models_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/models"):
      return httpx.Response(
        200,
        json={
          "data": [
            {"id": "text-embedding-nomic"},
            {"id": "openai/gpt-oss-20b"},
          ]
        },
      )
    return httpx.Response(404)

  url, model, provider = detect_local_llm(
    base_url="http://localhost:1234/v1",
    transport=_mock_transport(models_handler),
  )
  assert url == "http://localhost:1234/v1"
  assert model == "openai/gpt-oss-20b"
  assert provider is not None

  cfg_file = tmp_path / "config.toml"
  cfg_file.write_text(
    '[llm]\nmodel = "qwen3-14b"\nbase_url = "http://localhost:11434/v1"\n',
    encoding="utf-8",
  )
  resolved = resolve_llm_config(config_path=cfg_file, auto_detect=False)
  assert resolved.model == "qwen3-14b"
  assert resolved.base_url == "http://localhost:11434/v1"

  # CLI arg beats config file
  override = resolve_llm_config(
    model="custom-model", config_path=cfg_file, auto_detect=False
  )
  assert override.model == "custom-model"


def test_llm_parsing_and_number_check() -> None:
  assert strip_thinking("<think>scratchpad</think>\nFinal answer.") == "Final answer."
  assert (
    strip_thinking(
      '<|start|>assistant<|channel|>commentary to=functions.run_fit<|constrain|>json<|message|>{"method":"lm"}'
    )
    == ""
  )
  assert (
    strip_thinking(
      "<|channel|>analysis<|message|>thinking<|end|><|channel|>final<|message|>Clean summary.<|return|>"
    )
    == "Clean summary."
  )
  harmony_calls = parse_tool_calls(
    {
      "content": '<|start|>assistant<|channel|>commentary to=functions.run_fit<|constrain|>json<|message|>{"method":"lm"}'
    }
  )
  assert len(harmony_calls) == 1
  assert harmony_calls[0]["name"] == "run_fit"
  assert harmony_calls[0]["arguments"] == {"method": "lm"}
  calls = parse_tool_calls(
    {
      "content": '<think>hmm</think>\n```json\n{"name": "run_fit", "arguments": {"method": "lm"}}\n```'
    }
  )
  assert len(calls) == 1
  assert calls[0]["name"] == "run_fit"

  warnings = check_interpretation_numbers(
    "The fitted sphere radius is 999 Å with scale = 0.01.",
    {"fitted": {"radius": {"value": 500.0, "stderr": 5.0}}},
  )
  assert len(warnings) == 1
  assert "radius" in warnings[0]


def test_direct_in_process_llm_refinement_and_circuit_breaker(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("SASSESS_GUESS", "off")
  state = AnalysisState.from_example("sphere")
  state.run_guided(extra_models="sphere", max_candidates=1, workers=1)

  # 1. Normal tool call -> run_fit -> interpretation
  turns = [
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "c1",
          "type": "function",
          "function": {"name": "get_status", "arguments": "{}"},
        }
      ],
    },
    {
      "role": "assistant",
      "content": "<think>looks great</think>\nSphere model fits well with radius = 500 Å.",
    },
  ]

  seen_user_prompts: list[str] = []

  def chat_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if not seen_user_prompts:
      seen_user_prompts.append(body["messages"][1]["content"])
    return httpx.Response(200, json={"choices": [{"message": turns.pop(0)}]})

  outcome = refine_fit(
    state,
    LLMConfig(model="mock-llm", base_url="http://mock/v1"),
    sample="Dilute silica nanoparticles in D2O",
    prompt="Focus on whether radius polydispersity is physically reasonable.",
    transport=_mock_transport(chat_handler),
  )
  assert outcome.steps == 2
  assert "Dilute silica nanoparticles in D2O" in seen_user_prompts[0]
  assert "Additional user instructions:" in seen_user_prompts[0]
  assert (
    "Focus on whether radius polydispersity is physically reasonable."
    in seen_user_prompts[0]
  )
  assert outcome.interpretation is not None
  assert "Sphere model fits well" in outcome.interpretation
  assert "<think>" not in outcome.interpretation

  from sassess.report import write_single_report

  files = write_single_report(
    state, tmp_path / "rpt", refinement=outcome, llm_model="mock-llm"
  )
  html_text = files["report_html"].read_text(encoding="utf-8")
  assert (
    html_text.index("<h2>Fitted Parameters</h2>")
    < html_text.index("<h2>Interpretation</h2>")
    < html_text.index("<h2>Models Compared</h2>")
  )
  md_text = files["report_md"].read_text(encoding="utf-8")
  assert (
    md_text.index("## Fitted Parameters")
    < md_text.index("## Interpretation")
    < md_text.index("## Models Compared")
  )

  # 2. Circuit breaker stops after 3 repeated identical calls
  def loop_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if "tools" not in body:
      return httpx.Response(
        200, json={"choices": [{"message": {"role": "assistant", "content": "Done."}}]}
      )
    return httpx.Response(
      200,
      json={
        "choices": [
          {
            "message": {
              "role": "assistant",
              "tool_calls": [
                {
                  "id": "c_loop",
                  "type": "function",
                  "function": {"name": "get_status", "arguments": "{}"},
                }
              ],
            }
          }
        ]
      },
    )

  loop_out = refine_fit(
    state,
    LLMConfig(model="mock-llm", base_url="http://mock/v1", max_steps=8),
    transport=_mock_transport(loop_handler),
  )
  assert loop_out.note is not None
  assert "3 times" in loop_out.note
  assert loop_out.interpretation == "Done."

  # 3. Three legitimate refinements each followed by run_fit(lm) must NOT trip the circuit breaker
  refinement_turns = [
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "r1",
          "type": "function",
          "function": {
            "name": "set_polydispersity",
            "arguments": '{"parameter":"radius","width":0.05,"vary":true}',
          },
        }
      ],
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "r2",
          "type": "function",
          "function": {"name": "run_fit", "arguments": '{"method":"lm"}'},
        }
      ],
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "r3",
          "type": "function",
          "function": {
            "name": "set_model",
            "arguments": '{"model":"sphere","structure_factor":"hardsphere"}',
          },
        }
      ],
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "r4",
          "type": "function",
          "function": {"name": "run_fit", "arguments": '{"method":"lm"}'},
        }
      ],
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "r5",
          "type": "function",
          "function": {
            "name": "set_polydispersity",
            "arguments": '{"parameter":"radius","width":0.05,"vary":true}',
          },
        }
      ],
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "r6",
          "type": "function",
          "function": {"name": "run_fit", "arguments": '{"method":"lm"}'},
        }
      ],
    },
    {
      "role": "assistant",
      "content": "Three distinct refinements all completed cleanly.",
    },
  ]

  def multi_refine_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": refinement_turns.pop(0)}]})

  multi_out = refine_fit(
    state,
    LLMConfig(model="mock-llm", base_url="http://mock/v1", max_steps=12),
    transport=_mock_transport(multi_refine_handler),
  )
  assert multi_out.note is None
  assert multi_out.interpretation == "Three distinct refinements all completed cleanly."
  assert not state.unfitted_changes

  # 4. If tools are disabled (circuit breaker) with unfitted_changes still pending,
  # accept the final interpretation instead of demanding run_fit without tools.
  state.set_polydispersity("radius", width=0.08, vary=True)
  assert state.unfitted_changes
  stopped_calls = 0

  def stopped_with_unfitted_handler(request: httpx.Request) -> httpx.Response:
    nonlocal stopped_calls
    stopped_calls += 1
    body = json.loads(request.content)
    if "tools" not in body:
      return httpx.Response(
        200,
        json={
          "choices": [
            {
              "message": {
                "role": "assistant",
                "content": "Coherent final interpretation after stop.",
              }
            }
          ]
        },
      )
    return httpx.Response(
      200,
      json={
        "choices": [
          {
            "message": {
              "role": "assistant",
              "tool_calls": [
                {
                  "id": f"bad_{stopped_calls}",
                  "type": "function",
                  "function": {
                    "name": "set_parameter",
                    "arguments": '{"name":"nonexistent_param","value":1}',
                  },
                }
              ],
            }
          }
        ]
      },
    )

  stopped_out = refine_fit(
    state,
    LLMConfig(model="mock-llm", base_url="http://mock/v1", max_steps=8),
    transport=_mock_transport(stopped_with_unfitted_handler),
  )
  assert stopped_out.interpretation == "Coherent final interpretation after stop."
  assert not any(
    "Call run_fit now" in str(m.get("content") or "") for m in stopped_out.transcript
  )


def test_llm_regression_guard_reverts_exploded_exploratory_fit(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("SASSESS_GUESS", "off")
  # Synthetic elongated cylinder curve where sphere fits terribly
  q = np.geomspace(0.004, 0.4, 60)
  from iquana import IQuana
  from sasdata.dataloader.data_info import Data1D

  f = IQuana()
  f.set_data(Data1D(x=q, y=np.ones_like(q), dy=0.02 * np.ones_like(q)))
  f.set_model("cylinder")
  f.set_resolution("none")
  f.set_param("scale", value=0.05)
  f.set_param("background", value=0.05)
  f.set_param("radius", value=12.0)
  f.set_param("length", value=350.0)
  f.set_param("sld", value=1.0)
  f.set_param("sld_solvent", value=6.0)
  theory = np.asarray(f.calculate(), dtype=float)
  di = np.maximum(0.02 * theory, 1e-4)
  csv_path = tmp_path / "rod.csv"
  csv_path.write_text(
    "\n".join(
      ["Q,I,dI"]
      + [
        f"{qv:.6g},{iv:.6g},{dv:.6g}" for qv, iv, dv in zip(q, theory, di, strict=True)
      ]
    ),
    encoding="utf-8",
  )

  # Case A: LLM explores sphere (terrible fit), forgets select_candidate, but prose names cylinder
  state = AnalysisState.from_file(csv_path)
  state.run_guided(models="cylinder", sld=1.0, sld_solvent=6.0, workers=1)
  assert state.current_expression == "cylinder"

  turns_a = [
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "e1",
          "type": "function",
          "function": {"name": "set_model", "arguments": '{"model":"sphere"}'},
        }
      ],
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "e2",
          "type": "function",
          "function": {"name": "run_fit", "arguments": '{"method":"lm"}'},
        }
      ],
    },
    {
      "role": "assistant",
      "content": "Sphere failed badly, so the best fit remains cylinder with radius ~ 12 Å.",
    },
  ]

  out_a = refine_fit(
    state,
    LLMConfig(model="mock-llm", base_url="http://mock/v1", max_steps=8),
    transport=_mock_transport(
      lambda req: httpx.Response(200, json={"choices": [{"message": turns_a.pop(0)}]})
    ),
  )
  assert state.current_expression == "cylinder"
  assert out_a.note is not None and "Reverted active model from sphere" in out_a.note
  assert out_a.interpretation is not None and "cylinder" in out_a.interpretation
  assert (
    not turns_a
  )  # no extra LLM rewrite turn needed because prose already named cylinder

  # Case B: LLM explores sphere and only describes sphere -> guard reverts & requests one rewrite
  state_b = AnalysisState.from_file(csv_path)
  state_b.run_guided(models="cylinder", sld=1.0, sld_solvent=6.0, workers=1)
  turns_b = [
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "b1",
          "type": "function",
          "function": {"name": "set_model", "arguments": '{"model":"sphere"}'},
        }
      ],
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "b2",
          "type": "function",
          "function": {"name": "run_fit", "arguments": '{"method":"lm"}'},
        }
      ],
    },
    {
      "role": "assistant",
      "content": "Sphere gives a poor fit.",
    },
    {
      "role": "assistant",
      "content": "The restored cylinder fit gives radius 12 Å and length 350 Å.",
    },
  ]
  out_b = refine_fit(
    state_b,
    LLMConfig(model="mock-llm", base_url="http://mock/v1", max_steps=8),
    transport=_mock_transport(
      lambda req: httpx.Response(200, json={"choices": [{"message": turns_b.pop(0)}]})
    ),
  )
  assert state_b.current_expression == "cylinder"
  assert (
    out_b.interpretation is not None and "restored cylinder" in out_b.interpretation
  )
  assert not turns_b

  # Case C: an acceptable/good active fit is never overridden by the regression guard
  assert state_b.last_fit is not None
  state_b.current_expression = "ellipsoid"
  state_b.last_fit["verdict"] = "acceptable"
  state_b.last_fit["reduced_chisq"] = 4.0
  assert state_b.restore_best_if_regressed() is None


def _write_csv(path: Path, seed: int) -> Path:
  q = np.geomspace(0.005, 0.25, 45)
  r = 40.0 + seed * 5.0
  qr = q * r
  ff = 3.0 * (np.sin(qr) - qr * np.cos(qr)) / (qr**3)
  intensity = 5.0 * ff**2 + 0.02
  di = 0.05 * intensity
  lines = ["Q,I,dI"] + [
    f"{qv:.6g},{iv:.6g},{dv:.6g}" for qv, iv, dv in zip(q, intensity, di, strict=True)
  ]
  path.write_text("\n".join(lines), encoding="utf-8")
  return path


def test_cli_single_and_batch_reports(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv("SASSESS_GUESS", "off")

  # Single example run with compact offline PNG report and explicit --models / SLD / init / bounds
  single_out = tmp_path / "single"
  rc = main(
    [
      "--example",
      "sphere",
      "--no-llm",
      "--models",
      "sphere",
      "--sld",
      "1.0",
      "--sld-solvent",
      "6.36",
      "--init",
      "radius=480",
      "--bounds",
      "radius=200:800",
      "--workers",
      "1",
      "--quiet",
      "-o",
      str(single_out),
    ]
  )
  assert rc == 0
  html_path = single_out / "report.html"
  assert html_path.is_file()
  assert html_path.stat().st_size < 300_000  # kilobytes, not 4.9 MB
  html_text = html_path.read_text(encoding="utf-8")
  assert "data:image/png;base64," in html_text
  assert (single_out / "report.md").is_file()
  assert (single_out / "fit.png").is_file()
  assert (single_out / "analysis.json").is_file()
  assert not (single_out / "transcript.json").exists()

  # Reject --models and --extra-models together
  with pytest.raises(SystemExit):
    main(
      [
        "--example",
        "sphere",
        "--no-llm",
        "--models",
        "sphere",
        "--extra-models",
        "cylinder",
      ]
    )

  # Native batch run on 2 files -> index.html + summary.csv
  f1 = _write_csv(tmp_path / "sample_A.csv", seed=1)
  f2 = _write_csv(tmp_path / "sample_B.csv", seed=2)
  batch_out = tmp_path / "batch"
  rc = main(
    [
      str(f1),
      str(f2),
      "--no-llm",
      "--extra-models",
      "sphere",
      "--workers",
      "1",
      "--quiet",
      "-o",
      str(batch_out),
    ]
  )
  assert rc == 0
  assert (batch_out / "index.html").is_file()
  csv_path = batch_out / "summary.csv"
  assert csv_path.is_file()
  with csv_path.open(encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
  assert len(rows) == 2
  assert {r["sample"] for r in rows} == {"sample_A.csv", "sample_B.csv"}
  assert all(r["status"] == "ok" for r in rows)
  assert (batch_out / "sample_A" / "report.html").is_file()
  assert (batch_out / "sample_B" / "report.html").is_file()
