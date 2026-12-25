# GeoPlanner Agent

[![CI](https://github.com/2475575371/Geoplanner-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/2475575371/Geoplanner-agent/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![CityEngine V3](https://img.shields.io/badge/GIS%20Export-CityEngine%20V3-0f766e)](#cityengine-v3-handoff)

**GeoPlanner Agent** is a multi-agent procedural urban planning system that couples **LangGraph multi-agent orchestration** with **deterministic spatial geometry & hard topological guardrails**. Given a TILKI 1000m × 1000m terrain model and natural-language settlement intent, it produces terrain-routed road networks, road-defined lots, setback-compliant building footprints, validation reports, and an import-ready **Esri CityEngine V3** project package.

## Interactive Studio Preview

| 2D Multi-Layer Vector Plan | 2.5D Isometric Building Massing |
| :---: | :---: |
| ![2D Vector Plan](docs/screenshots/studio_2d_plan.png) | ![2.5D Massing](docs/screenshots/studio_25d_massing.png) |

---

## Why This Isn't a Prompt-Wrapper

- **Structured Multi-Agent Closed Loop (LangGraph + Pydantic v2)**: Separate roles for `World Planner`, `Road Planner`, `Independent Reviewer`, `Supervisor`, and `Revision`, all strictly schema-validated.
- **Deterministic Spatial Engine**:
  - **A\* Terrain-Cost Routing** on elevation & slope grids (`geometry.py`)
  - **Voronoi Planning Zone Partitioning** grounded to real terrain anchors
  - **Shapely Road-Defined Lot Subdivision** & setback-aware **Building Footprint Generation**
- **Non-Overridable Hard Guardrails**: `NetworkX` road connected-component check (`components == 1`), explicit hydrology/slope conflict sampling, road-lot intrusion check, and automatic deterministic geometry repair when upstream LLM seeds fail spatial constraints. Supervisor logic prevents an LLM from approving a plan that fails hard geometric checks.
- **Interactive 2D / 2.5D Studio**: Zero-CDN browser workbench featuring live multi-layer vector visualization, extruded 2.5D isometric building massing, hover lot/building inspector, async job progress tracking, and one-click CityEngine `.zip` download.
- **Free Offline Replay + Optional Live LLM**: Works out-of-the-box without an API key via recorded structured agent replay, or connects to any HTTPS OpenAI-compatible endpoint with SSRF protection.

---

## Architecture

```mermaid
flowchart LR
    A["TILKI Terrain + Natural Language"] --> B["Pre-flight Deterministic Input Gate"]
    B --> C["World Planner Agent"]
    C --> D["Road Planner Agent"]
    D --> E["Deterministic Geometry Engine\n(A* Routing + Voronoi + Lots + Buildings)"]
    E --> F["Hard Validator\n(NetworkX + Slope/Water/Intrusion)"]
    F --> G["Independent Reviewer Agent"]
    G --> H["Supervisor Agent\n(Hard-Guardrail Override)"]
    H -- "revise" --> I["Revision Agent"] --> E
    H -- "accept" --> J["2D / 2.5D Studio + CityEngine V3 .zip\n(SHP / CGA / Heightmap / OBJ / Import Script)"]
```

---

## Quick Start (Local)

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python web/server.py
```

Open `http://127.0.0.1:7860/` (override with `HOST=127.0.0.1 PORT=8765 python web/server.py`) and click **⚡ One-Click Demo** in the top bar.

### CLI Usage

```bash
# Offline deterministic replay
python src/run_geoplanner.py \
  --replay inputs/llm_real/v2_agent_replay.json \
  --output output/geoplanner_replay

# Run full automated test suite
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## One-Click Free Cloud Deployment

This repository includes a production-ready `Dockerfile` (UID-1000 compatible for Hugging Face Spaces) and `render.yaml` Blueprint:

- **Render (Free Web Service)**: [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/2475575371/Geoplanner-agent)
- **Hugging Face Spaces (Free 2 vCPU / 16 GB RAM)**: Create a new **Docker** Space and link/push this repository — it automatically serves on port `7860` with `/healthz` health checks.

---

## CityEngine V3 Handoff

Accepted runs can be downloaded directly from the web UI as a `.zip` archive containing:
- `data/CITYENGINE_V3_IMPORT.md` — step-by-step CityEngine terrain, SHP, and CGA import guide
- `data/*.shp` & `.prj` — local-metre road, lot, building, and zone shapefiles
- `rules/*.cga` — procedural CGA building/road/lot rules
- `maps/` — terrain heightmap, texture, and world files (`.pgw`)
- `data/ce_scene.obj` — static terrain/layout preview mesh
- `city_program.json` & `validation_report.json` — full reproducible audit trail

---

## Repository Layout

```text
.github/workflows/  GitHub Actions CI (automated unittest suite)
configs/            Terrain assumptions, scenario config, model policy
inputs/             TILKI terrain export and structured LLM replay data
prompts/            Role-specific agent system prompts
src/geoplanner/     LangGraph workflow, A* routing, Shapely geometry, validation, exporters
tests/              Unit and Web API integration tests
web/                Productionized HTTP studio server + 2D/2.5D interactive UI
Dockerfile          Multi-platform container image (HF Spaces / Render / Fly.io)
render.yaml         Render Blueprint for zero-config free deployment
```
