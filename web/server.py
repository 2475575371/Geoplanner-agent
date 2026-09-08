from __future__ import annotations

import json
import mimetypes
import copy
import math
import random
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from geoplanner.input_review import review_placement, review_with_llm  # noqa: E402
from geoplanner.ce_handoff_v3 import (  # noqa: E402
    PROJECT_OUTPUT_DIR,
    prepare_cityengine_project,
    write_cityengine_handoff_v3,
)
from geoplanner.llm import ChatAgentClient, ReplayAgentClient  # noqa: E402
from geoplanner.schemas import Point2D  # noqa: E402
from geoplanner.tilki import TilkiTerrain  # noqa: E402
from geoplanner.workflow import run_geoplanner  # noqa: E402

WEB_DIR = ROOT / "web"
DEFAULT_TILKI_EXPORT = ROOT / "inputs" / "tilki_real" / "noise_export_2026-07-01.json"
DEFAULT_TILKI_ASSUMPTIONS = ROOT / "configs" / "tilki_provisional_assumptions.json"
DEFAULT_CONFIG = ROOT / "configs" / "frontier_town.json"
DEFAULT_REPLAY = ROOT / "inputs" / "llm_real" / "v2_agent_replay.json"
TILKI_ASSUMPTIONS = json.loads(DEFAULT_TILKI_ASSUMPTIONS.read_text(encoding="utf-8"))
BASE_TILKI = json.loads(DEFAULT_TILKI_EXPORT.read_text(encoding="utf-8"))
SCENE_SIZE_M = 1000.0
DEFAULT_MAP_ID = "default_terrain_only"
DEFAULT_WEB_LLM_API_BASE = "https://lingsu.xyz"
DEFAULT_WEB_LLM_MODEL = "gpt-5.6-sol"
DEFAULT_WEB_LLM_PROTOCOL = "chat_completions"
WORKING_MAP_DIR = ROOT / "working_maps"
MAP_LOCK = threading.Lock()
MAPS: dict[str, dict[str, Any]] = {}
MAP_ORDER: list[str] = []
MAX_BODY_BYTES = 2_000_000


def _terrain_for(entry: dict[str, Any]) -> TilkiTerrain:
    return TilkiTerrain(entry["path"], entry["tilki"], TILKI_ASSUMPTIONS)


def _terrain_from_data(data: dict[str, Any]) -> TilkiTerrain:
    return TilkiTerrain(DEFAULT_TILKI_EXPORT, data, TILKI_ASSUMPTIONS)


def _json_safe_cluster(cluster) -> dict[str, Any]:
    return {
        "id": cluster.id,
        "poi_type": cluster.poi_type,
        "planning_role": cluster.role,
        "source_size": cluster.source_size,
        "sample_count": cluster.sample_count,
        "center": [cluster.center.x, cluster.center.y],
        "bounds": list(cluster.bounds),
    }


def _write_map_file(map_id: str, tilki: dict[str, Any]) -> Path:
    WORKING_MAP_DIR.mkdir(parents=True, exist_ok=True)
    path = WORKING_MAP_DIR / f"{map_id}.json"
    payload = copy.deepcopy(tilki)
    payload.pop("_source_path", None)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _terrain_only_tilki() -> dict[str, Any]:
    data = copy.deepcopy(BASE_TILKI)
    data["pointsOfInterest"] = []
    data["lakes"] = []
    data["rivers"] = []
    data["meta"] = {
        **(data.get("meta") or {}),
        "webMapMode": "terrain_only",
        "webMapNote": "真实 TILKI 地形导出；默认界面隐藏所有内置 POI。",
    }
    return data


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _random_land_point(tilki: dict[str, Any], rng: random.Random) -> tuple[float, float]:
    terrain = _terrain_from_data(tilki)
    for _ in range(200):
        point = (rng.uniform(0.08, 0.92), rng.uniform(0.08, 0.92))
        if not terrain.is_water(Point2D(x=point[0], y=point[1])):
            return point
    return (0.5, 0.5)


def _poi_group(center: tuple[float, float], size: int, rng: random.Random) -> dict[str, Any]:
    points = []
    for _ in range(max(12, min(size, 96))):
        x = _clamp01(center[0] + rng.uniform(-0.045, 0.045))
        y = _clamp01(center[1] + rng.uniform(-0.045, 0.045))
        points.append({"x": round(x * 100), "y": round(y * 100)})
    return {"groupingIndex": 0, "size": size, "coordinates": points}


def _ellipse_geometry(center: tuple[float, float], radius_x: float, radius_y: float) -> dict[str, Any]:
    points = []
    for index in range(33):
        angle = math.tau * index / 32
        points.append([
            _clamp01(center[0] + math.cos(angle) * radius_x),
            _clamp01(center[1] + math.sin(angle) * radius_y),
        ])
    return {"type": "Polygon", "coordinates": [points]}


def _random_tilki(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    data = copy.deepcopy(BASE_TILKI)
    values = []
    width, height = data["width"], data["height"]
    # Use a low-frequency random field so neighbouring cells change together.
    # Independent per-cell jitter creates isolated slope spikes and tiny holes
    # in the buildable overlay.
    jitter_grid_size = 9
    jitter_grid = [
        [rng.uniform(-0.025, 0.025) for _ in range(jitter_grid_size)]
        for _ in range(jitter_grid_size)
    ]

    def smooth_jitter(col: int, row: int) -> float:
        gx = col / max(1, width - 1) * (jitter_grid_size - 1)
        gy = row / max(1, height - 1) * (jitter_grid_size - 1)
        x0, y0 = math.floor(gx), math.floor(gy)
        x1, y1 = min(x0 + 1, jitter_grid_size - 1), min(y0 + 1, jitter_grid_size - 1)
        tx, ty = gx - x0, gy - y0
        top = jitter_grid[y0][x0] * (1 - tx) + jitter_grid[y0][x1] * tx
        bottom = jitter_grid[y1][x0] * (1 - tx) + jitter_grid[y1][x1] * tx
        return top * (1 - ty) + bottom * ty

    for row in range(height):
        for col in range(width):
            base = float(BASE_TILKI["values"][row * width + col])
            broad = 0.055 * math.sin(col / 11.0 + seed % 17) + 0.045 * math.cos(row / 13.0 + seed % 23)
            values.append(round(_clamp01(base + broad + smooth_jitter(col, row)), 5))
    data["values"] = values
    data["params"] = {**(data.get("params") or {}), "randomSeedTerrain": str(seed)}
    data["meta"] = {
        **(data.get("meta") or {}),
        "webMapMode": "random_fixture",
        "webMapSeed": seed,
        "webMapNote": "原型随机地图；不是新的 TILKI 官方导出。",
    }
    data["pointsOfInterest"] = []
    data["lakes"] = []
    data["rivers"] = []

    if rng.random() < 0.65:
        center = (rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8))
        data["lakes"].append({"type": "Feature", "properties": {"kind": "lake"}, "geometry": _ellipse_geometry(center, rng.uniform(0.06, 0.15), rng.uniform(0.04, 0.11))})
    if rng.random() < 0.55:
        y = rng.uniform(0.18, 0.82)
        data["rivers"].append({"type": "Feature", "properties": {"kind": "river"}, "geometry": {"type": "LineString", "coordinates": [[0.02, y], [0.24, _clamp01(y + rng.uniform(-0.18, 0.18))], [0.5, _clamp01(y + rng.uniform(-0.18, 0.18))], [0.76, _clamp01(y + rng.uniform(-0.18, 0.18))], [0.98, _clamp01(y + rng.uniform(-0.18, 0.18))]]}})

    poi_items = []
    if rng.random() < 0.65:
        town_groups = []
        for town_index in range(1 if rng.random() < 0.7 else 2):
            center = _random_land_point(data, rng)
            town_groups.append({
                **_poi_group(center, rng.randint(36, 92), rng),
                "groupingIndex": town_index,
            })
        poi_items.append({"name": "Towns", "enabled": True, "coordinates": town_groups})
    if rng.random() < 0.7:
        center = _random_land_point(data, rng)
        poi_items.append({"name": "Forests", "enabled": True, "coordinates": [_poi_group(center, rng.randint(24, 70), rng)]})
    if rng.random() < 0.7:
        center = _random_land_point(data, rng)
        poi_items.append({"name": "Mines", "enabled": True, "coordinates": [_poi_group(center, rng.randint(10, 32), rng)]})
    data["pointsOfInterest"] = poi_items
    return data


def _register_map(map_id: str, tilki: dict[str, Any], label: str, kind: str, seed: int | None = None) -> dict[str, Any]:
    path = _write_map_file(map_id, tilki)
    tilki["_source_path"] = str(path)
    entry = {"id": map_id, "label": label, "kind": kind, "seed": seed, "tilki": tilki, "path": path}
    with MAP_LOCK:
        MAPS[map_id] = entry
        if map_id not in MAP_ORDER:
            MAP_ORDER.append(map_id)
    return entry


_register_map(DEFAULT_MAP_ID, _terrain_only_tilki(), "默认地形（无内置 POI）", "real_terrain_only")


def _map_entry(map_id: str | None) -> dict[str, Any]:
    selected = str(map_id or DEFAULT_MAP_ID)
    with MAP_LOCK:
        entry = MAPS.get(selected)
    if entry is None:
        raise ValueError(f"找不到地图 {selected!r}，请重新切换地图。")
    return entry


def _map_catalog() -> list[dict[str, Any]]:
    with MAP_LOCK:
        entries = [MAPS[map_id] for map_id in MAP_ORDER]
    return [
        {
            "id": entry["id"],
            "label": entry["label"],
            "kind": entry["kind"],
            "seed": entry["seed"],
            "town_count": len(_terrain_for(entry).clusters_by_role("urban_anchor")),
            "lake_count": len(entry["tilki"].get("lakes", []) or []),
            "river_count": len(entry["tilki"].get("rivers", []) or []),
        }
        for entry in entries
    ]


def _map_payload(map_id: str | None = None) -> dict[str, Any]:
    entry = _map_entry(map_id)
    tilki = entry["tilki"]
    terrain = _terrain_for(entry)
    regions = tilki.get("terrainRegions", []) or []
    inferred_bands = sorted(terrain.inferred_water_band_indices())
    return {
        "id": entry["id"],
        "label": entry["label"],
        "kind": entry["kind"],
        "seed": entry["seed"],
        "width": tilki["width"],
        "height": tilki["height"],
        "values": tilki["values"],
        "terrain_regions": [
            {"height": region.get("height"), "color": region.get("color")}
            for region in regions
        ],
        "clusters": [_json_safe_cluster(item) for item in terrain.clusters],
        "lakes": tilki.get("lakes", []) or [],
        "rivers": tilki.get("rivers", []) or [],
        "world_extent_m": SCENE_SIZE_M,
        "water_band_indices": inferred_bands,
        "water_source": (
            "explicit_geometry_plus_inferred_blue_terrain_bands"
            if terrain.hydrology and inferred_bands
            else "explicit_geometry"
            if terrain.hydrology
            else "inferred_blue_terrain_bands"
            if inferred_bands
            else "none"
        ),
        "source": str(entry["path"].relative_to(ROOT)),
    }


def _public_llm_config(body: dict[str, Any]) -> dict[str, Any]:
    raw = body.get("llm") if isinstance(body.get("llm"), dict) else {}
    return {
        "api_base": str(raw.get("api_base") or DEFAULT_WEB_LLM_API_BASE).strip(),
        "api_protocol": str(raw.get("api_protocol") or DEFAULT_WEB_LLM_PROTOCOL).strip(),
        "model": str(raw.get("model") or DEFAULT_WEB_LLM_MODEL).strip(),
        "has_api_key": bool(str(raw.get("api_key") or "").strip()),
    }


def _llm_runtime_config(body: dict[str, Any]) -> dict[str, Any]:
    raw = body.get("llm") if isinstance(body.get("llm"), dict) else {}
    return {
        "api_base": str(raw.get("api_base") or DEFAULT_WEB_LLM_API_BASE).strip(),
        "api_key": str(raw.get("api_key") or "").strip(),
        "api_protocol": str(raw.get("api_protocol") or DEFAULT_WEB_LLM_PROTOCOL).strip(),
        "model": str(raw.get("model") or DEFAULT_WEB_LLM_MODEL).strip(),
        "timeout": 60,
        "retries": 1,
    }


def _layout_from(body: dict[str, Any]) -> dict[str, Any]:
    layout = body.get("layout") if isinstance(body.get("layout"), dict) else body
    return {
        "center": layout.get("center", [0.74, 0.49]),
        "width_m": layout.get("width_m", 320),
        "depth_m": layout.get("depth_m", 260),
        "near": layout.get("near", "main_town"),
        "max_slope": layout.get("max_slope", 0.36),
    }


def _review(body: dict[str, Any]) -> dict[str, Any]:
    entry = _map_entry(body.get("map_id"))
    layout = _layout_from(body)
    player_text = str(body.get("player_text") or "").strip()
    round_number = int(body.get("round") or 1)
    local = review_placement(entry["tilki"], layout, player_text)
    llm = {"status": "skipped", "message": "未提供 API key，已完成本地地形检查。"}
    runtime = _llm_runtime_config(body)
    if runtime["api_key"]:
        llm = review_with_llm(
            runtime["api_base"],
            runtime["api_key"],
            runtime["model"],
            player_text,
            local,
            round_number,
            runtime["api_protocol"],
            str(body.get("language") or "zh"),
        )
        if llm.get("status") == "ok" and llm.get("decision") == "revise":
            local["blocking_errors"].append({
                "code": "llm_requires_revision",
                "message": str(llm.get("message") or "LLM 建议修改本轮输入。"),
            })
            local["passed"] = False
    return {
        "map_id": entry["id"],
        "round": round_number,
        "passed": bool(local["passed"]),
        "local_review": local,
        "llm_review": llm,
        "llm_config": _public_llm_config(body),
        "next_action": "输入审查通过，可以生成候选包。" if local["passed"] else "请根据不可接受项修改输入后再次审查。",
    }


def _history_is_ready(history: Any, map_id: str | None = None) -> bool:
    if not isinstance(history, list) or len(history) < 1:
        return False
    item = history[-1]
    return (
        isinstance(item, dict)
        and bool(item.get("passed"))
        and not item.get("local_review", {}).get("blocking_errors")
        and (map_id is None or item.get("map_id") == map_id)
    )


def _generate(body: dict[str, Any]) -> dict[str, Any]:
    entry = _map_entry(body.get("map_id"))
    history = body.get("review_history")
    if not _history_is_ready(history, entry["id"]):
        raise ValueError("必须先完成至少一轮没有不可接受项的输入审查，才能生成候选包。")
    layout = _layout_from(body)
    player_text = str(body.get("player_text") or "").strip()
    if not player_text:
        raise ValueError("请先填写城镇描述。")
    runtime = _llm_runtime_config(body)
    live = bool(runtime["api_key"])
    output_name = "interactive_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = PROJECT_OUTPUT_DIR / output_name
    prepare_cityengine_project(output_dir)
    config = {
        **json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8")),
        "scenario": "interactive_player_settlement",
        "text_description": player_text,
        "layout": layout,
        "review_history": history[-1:],
        "map": {"id": entry["id"], "kind": entry["kind"], "seed": entry["seed"], "source": str(entry["path"].relative_to(ROOT))},
    }
    config_path = output_dir / "interactive_config.json"
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    trace_dir = output_dir / "agent_trace"
    client = (
        ChatAgentClient(
            ROOT / "configs" / "local_llm.json",
            ROOT / "configs" / "model_policy.json",
            trace_dir,
            runtime_config=runtime,
        )
        if live
        else ReplayAgentClient(DEFAULT_REPLAY, trace_dir)
    )
    result = run_geoplanner(
        client,
        config_path,
        entry["path"],
        output_dir,
        max_revisions=1,
        export_legacy=False,
    )
    program = result["city_program"]
    validation = result["validation"]
    geometry = result.get("geometry")
    if program["status"] == "accepted" and geometry is not None:
        write_cityengine_handoff_v3(
            output_dir / "data",
            result["terrain"],
            geometry,
        )
    summary = geometry.summary() if geometry is not None else {}
    generation_llm = {
        "mode": "llm-live" if live else "replay",
        "live_request": live,
        "model": runtime["model"] if live else "recorded_structured_output",
        "description": "本次生成调用实时 LLM。" if live else "本次生成使用项目内已记录的结构化 LLM 输出。",
    }
    files = sorted(
        str(path.relative_to(output_dir))
        for path in output_dir.rglob("*")
        if path.is_file()
    )
    cityengine_data = output_dir / "data"
    cityengine_maps = output_dir / "maps"
    handoff_ready = (cityengine_data / "HANDOFF_V3_STATUS.json").exists()
    counts = {
        "roads": summary.get("road_count", 0),
        "lots": summary.get("lot_count", 0),
        "planned_buildings": summary.get("planned_building_count", 0),
    }
    return {
        "map_id": entry["id"],
        "artifact_status": "candidate",
        "status": program["status"],
        "output_dir": str(output_dir),
        "cityengine_data_dir": str(cityengine_data) if handoff_ready else None,
        "cityengine_maps_dir": str(cityengine_maps) if handoff_ready else None,
        "files": files,
        "generation_llm": generation_llm,
        "validation": validation,
        "summary": {
            **counts,
            "scene_extent_m": summary.get("scene_extent_m", SCENE_SIZE_M),
            "validation_passed": validation.get("summary", {}).get("passed"),
        },
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "GeoPlannerWeb/1.0"

    def _send(self, status: int, payload: Any, content_type: str = "application/json; charset=utf-8") -> None:
        data = payload if isinstance(payload, bytes) else (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if content_type.startswith("application/json") else str(payload).encode("utf-8")
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/api/maps":
            self._send(200, {"maps": _map_catalog()})
            return
        if parsed.path == "/api/map":
            map_id = query.get("map_id", [DEFAULT_MAP_ID])[0]
            self._send(200, _map_payload(map_id))
            return
        path = "/index.html" if parsed.path in ("/", "") else parsed.path
        if path != "/index.html":
            self._send(404, {"error": "Not found"})
            return
        file_path = WEB_DIR / "index.html"
        self._send(200, file_path.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/random-map":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                seed = int(body.get("seed") or random.SystemRandom().randrange(1, 1_000_000_000))
                map_id = f"random_{seed}"
                entry = _register_map(map_id, _random_tilki(seed), f"随机地图 #{seed}", "random_fixture", seed)
                self._send(200, {"map": _map_payload(entry["id"]), "maps": _map_catalog()})
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self._send(400, {"error": str(error)})
            return
        if parsed.path not in ("/api/review", "/api/generate"):
            self._send(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY_BYTES:
                raise ValueError("请求过大。")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            result = _review(body) if parsed.path == "/api/review" else _generate(body)
            self._send(200, result)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._send(400, {"error": str(error)})
        except RuntimeError as error:
            message = str(error)
            if "LLM request failed" in message:
                self._send(502, {"error": f"上游 LLM 请求失败：{message}"})
            else:
                self._send(500, {"error": f"服务器处理失败：{message}"})
        except Exception as error:  # noqa: BLE001
            self._send(500, {"error": f"服务器处理失败：{error}"})

    def log_message(self, format: str, *args: Any) -> None:
        # Never log request bodies or authorization headers.
        super().log_message(format, *args)


if __name__ == "__main__":
    port = 8765
    print(f"GeoPlanner web: http://127.0.0.1:{port}/")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
