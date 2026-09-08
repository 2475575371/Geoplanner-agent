# GeoPlanner Agent

GeoPlanner is a thesis-facing prototype that combines TILKI terrain data with a natural-language settlement description to produce planning zones, road intents, road-defined lots, building parameters, validation reports, and a CityEngine handoff package.

It is a sequential multi-agent planning workflow rather than a chat assistant. LangGraph coordinates world planning, road planning, review, supervision, and revision. Deterministic geometry and validation convert the plans into inspectable spatial artifacts.

## Pipeline

```text
TILKI terrain + text
        |
world planner -> road planner -> deterministic geometry
        |                              |
        +------ reviewer <--------------+
                       |
                   supervisor
                 revise / accept
                       |
                 CityEngine handoff
```

## Requirements

- Python 3.11 or newer is recommended.
- Python packages in `requirements.txt`.
- CityEngine is optional and only needed for downstream import and CGA generation.
- A compatible LLM API key is required only for live generation. Replay mode works without one.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Web Interface

```powershell
python web/server.py
```

Open the local URL printed by the server, normally `http://127.0.0.1:8765/`.

The interface supports map selection, random-map prototyping, settlement description, footprint review, candidate generation, and output inspection. Enter live API settings in the page when needed; the API key is supplied at runtime and is not saved to project files.

## CLI

Live run:

```powershell
python src/run_geoplanner.py
```

Offline replay:

```powershell
python src/run_geoplanner.py `
  --replay inputs/llm_real/v2_agent_replay.json `
  --output output/geoplanner_replay
```

Every output directory must be new because the exporter refuses to overwrite an existing package.

## CityEngine Handoff

For an accepted run, read the generated `data/CITYENGINE_V3_IMPORT.md`. The package includes SHP, CSV, JSON, OBJ, heightmap, texture, coordinate manifests, and CGA rules.

`ce_scene.obj` is a static terrain/layout preview. It does not execute CGA and is not the final high-detail CityEngine render.

## Tests

The files under `tests/` are additional developer checks. They are not run automatically when the web page generates a package. Run them manually when you want to verify the workflow and export contracts:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

Tests cover structured planning, deterministic validation, road segmentation, coordinate contracts, replay generation, and CityEngine handoff files.


## Repository Layout

```text
configs/       Runtime, model, terrain, and supervisor configuration
inputs/        TILKI input data and structured LLM replay data
prompts/       Agent system prompts
src/           Core planning, geometry, validation, LLM, and export code
tests/         Automated tests
web/           Local web interface and server
output/        Generated candidate packages and run artifacts
```
