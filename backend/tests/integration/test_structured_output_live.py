"""LIVE: does the GitHub Models endpoint honour strict JSON-schema outputs? (P4)

Run this BEFORE setting ``llm.structured_output_method: json_schema`` in
config.yaml. It makes 2 small LLM calls (gpt-4o-mini quota).

    pytest backend/tests/integration/test_structured_output_live.py -v -s
"""

from __future__ import annotations

import os

import pytest
from app.agents.orchestrator import _make_llm
from app.api.schemas import VALID_INTENTS, IntentClassification, SolveVrpInput
from app.config import get_settings
from langchain_core.messages import HumanMessage

pytestmark = [
    pytest.mark.slow,
    pytest.mark.live_llm,
    pytest.mark.skipif(
        os.getenv("MOCK_LLM", "").lower() == "true" or not get_settings().github_token,
        reason="live LLM test: needs GITHUB_TOKEN and MOCK_LLM unset",
    ),
]


@pytest.mark.asyncio
async def test_strict_json_schema_intent() -> None:
    structured = _make_llm(max_tokens=300).with_structured_output(
        IntentClassification, method="json_schema", strict=True
    )
    result = await structured.ainvoke([HumanMessage("Classify: What can you do?")])
    assert isinstance(result, IntentClassification)
    assert result.intent in VALID_INTENTS


@pytest.mark.asyncio
async def test_strict_json_schema_nested_solver_params() -> None:
    structured = _make_llm(max_tokens=500).with_structured_output(
        SolveVrpInput, method="json_schema", strict=True
    )
    result = await structured.ainvoke(
        [
            HumanMessage(
                "Extract vehicle-routing parameters: depot (0,0) is location 0 with demand 0; "
                "stop A at (2,3) demand 40; 1 vehicle of capacity 60."
            )
        ]
    )
    assert isinstance(result, SolveVrpInput)
    assert result.vehicle_capacity == 60
