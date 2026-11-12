---
name: user-preferences
description: How this user wants reviews and fixes delivered (Test-First, never spend LLM quota without asking, factuality first)
metadata:
  type: user
---

- Chose Test-First delivery for the reliability work (2026-11-12).
- Chose "build, don't run" for anything that spends GitHub Models / Anthropic quota or needs human labelling: write and mock-test harnesses, let the user run them.
- Values factuality above everything for researched claims; wants sources with precise locators and fact-checking.
- Portfolio project deployed via an Azure pipeline; uses uv (`uv pip install` into `agentic-erp-dev`, never `uv sync`, which creates `.venv`).

**How to apply:** ask before any live LLM call; default to mocked verification plus a ready-to-run command.
