from __future__ import annotations

import base64
import copy
import io
import ipaddress
import json
import math
import os
import random
import re
import shutil
import socket
import sys
import threading
import time
import uuid
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from geoplanner.ce_handoff_v3 import (  # noqa: E402
    PROJECT_OUTPUT_DIR,
    prepare_cityengine_project,
    write_cityengine_handoff_v3,
)
from geoplanner.export import build_building_features  # noqa: E402
from geoplanner.geometry import GeometryResult  # noqa: E402
from geoplanner.input_review import review_placement, review_with_llm  # noqa: E402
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
DEFAULT_MAP_ID = "tilki_frontier_full"
TERRAIN_ONLY_MAP_ID = "default_terrain_only"
SHOWCASE_RANDOM_MAP_ID = "showcase_river_valley"
SHOWCASE_RANDOM_SEED = 447985201
BUILTIN_MAP_IDS = {DEFAULT_MAP_ID, TERRAIN_ONLY_MAP_ID, SHOWCASE_RANDOM_MAP_ID}

DEFAULT_WEB_LLM_API_BASE = os.environ.get("GEOPLANNER_DEFAULT_API_BASE", "https://api.openai.com/v1")
DEFAULT_WEB_LLM_MODEL = os.environ.get("GEOPLANNER_DEFAULT_MODEL", "gpt-4o-mini")
DEFAULT_WEB_LLM_PROTOCOL = os.environ.get("GEOPLANNER_DEFAULT_PROTOCOL", "chat_completions")

IS_SERVERLESS = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
WORKING_MAP_DIR = Path("/tmp/geoplanner_working_maps") if IS_SERVERLESS else (ROOT / "working_maps")
OUTPUT_BASE_DIR = Path("/tmp/geoplanner_output") if IS_SERVERLESS else PROJECT_OUTPUT_DIR
RANDOM_MAP_ID_RE = re.compile(r"^random_(\d{1,12})$")
MAP_LOCK = threading.Lock()
MAPS: dict[str, dict[str, Any]] = {}
MAP_ORDER: list[str] = []

MAX_BODY_BYTES = 2_000_000
MAX_RANDOM_MAPS = 10
MAX_OUTPUT_RUNS = 10
MAX_JOBS = 40
RATE_LIMIT_WINDOW_S = 60.0
RATE_LIMIT_MAX_REQUESTS = int(os.environ.get("GEOPLANNER_RATE_LIMIT_PER_MIN", "30"))
ALLOW_PRIVATE_API_BASE = os.environ.get("GEOPLANNER_ALLOW_PRIVATE_API_BASE", "").lower() in {
    "1",
    "true",
    "yes",
}

RUN_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{4,80}$")
RATE_LOCK = threading.Lock()
RATE_BUCKETS: dict[str, deque[float]] = {}

JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}
JOB_ORDER: deque[str] = deque()
JOB_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="geoplanner-job")

OUTPUT_CLEANUP_LOCK = threading.Lock()
STARTED_AT = time.time()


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


def _full_real_tilki() -> dict[str, Any]:
    data = copy.deepcopy(BASE_TILKI)
    data["meta"] = {
        **(data.get("meta") or {}),
        "webMapMode": "real_full",
        "webMapNote": "Real TILKI terrain export with original Towns, Forests, and Mines POIs.",
    }
    return data


def _terrain_only_tilki() -> dict[str, Any]:
    data = copy.deepcopy(BASE_TILKI)
    data["pointsOfInterest"] = []
    data["lakes"] = []
    data["rivers"] = []
    data["meta"] = {
        **(data.get("meta") or {}),
        "webMapMode": "terrain_only",
        "webMapNote": "Real TILKI terrain export without built-in POIs.",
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


def _random_tilki(seed: int, force_features: bool = False) -> dict[str, Any]:
    rng = random.Random(seed)
    data = copy.deepcopy(BASE_TILKI)
    values = []
    width, height = data["width"], data["height"]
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
        "webMapNote": "Prototype synthetic terrain with hydrology and POIs.",
    }
    data["pointsOfInterest"] = []
    data["lakes"] = []
    data["rivers"] = []

    if force_features or rng.random() < 0.65:
        center = (0.28, 0.34) if force_features else (rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8))
        data["lakes"].append(
            {
                "type": "Feature",
                "properties": {"kind": "lake"},
                "geometry": _ellipse_geometry(
                    center,
                    0.09 if force_features else rng.uniform(0.06, 0.15),
                    0.065 if force_features else rng.uniform(0.04, 0.11),
                ),
            }
        )
    if force_features or rng.random() < 0.55:
        y = 0.72 if force_features else rng.uniform(0.18, 0.82)
        data["rivers"].append(
            {
                "type": "Feature",
                "properties": {"kind": "river"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [0.02, y],
                        [0.24, _clamp01(y + rng.uniform(-0.14, 0.14))],
                        [0.5, _clamp01(y + rng.uniform(-0.14, 0.14))],
                        [0.76, _clamp01(y + rng.uniform(-0.14, 0.14))],
                        [0.98, _clamp01(y + rng.uniform(-0.14, 0.14))],
                    ],
                },
            }
        )

    poi_items = []
    if force_features or rng.random() < 0.65:
        town_groups = []
        count = 1 if force_features else (1 if rng.random() < 0.7 else 2)
        for town_index in range(count):
            center = (0.64, 0.48) if force_features else _random_land_point(data, rng)
            town_groups.append(
                {
                    **_poi_group(center, rng.randint(42, 86), rng),
                    "groupingIndex": town_index,
                }
            )
        poi_items.append({"name": "Towns", "enabled": True, "coordinates": town_groups})
    if force_features or rng.random() < 0.7:
        center = (0.45, 0.30) if force_features else _random_land_point(data, rng)
        poi_items.append({"name": "Forests", "enabled": True, "coordinates": [_poi_group(center, rng.randint(28, 66), rng)]})
    if force_features or rng.random() < 0.7:
        center = (0.80, 0.30) if force_features else _random_land_point(data, rng)
        poi_items.append({"name": "Mines", "enabled": True, "coordinates": [_poi_group(center, rng.randint(14, 28), rng)]})
    data["pointsOfInterest"] = poi_items
    return data


def _prune_random_maps_locked() -> None:
    custom_ids = [map_id for map_id in MAP_ORDER if map_id not in BUILTIN_MAP_IDS]
    while len(custom_ids) > MAX_RANDOM_MAPS:
        oldest = custom_ids.pop(0)
        entry = MAPS.pop(oldest, None)
        if oldest in MAP_ORDER:
            MAP_ORDER.remove(oldest)
        if entry and entry.get("path") and Path(entry["path"]).exists():
            try:
                Path(entry["path"]).unlink()
            except OSError:
                pass


def _register_map(map_id: str, tilki: dict[str, Any], label: str, kind: str, seed: int | None = None) -> dict[str, Any]:
    path = _write_map_file(map_id, tilki)
    tilki["_source_path"] = str(path)
    entry = {"id": map_id, "label": label, "kind": kind, "seed": seed, "tilki": tilki, "path": path}
    with MAP_LOCK:
        MAPS[map_id] = entry
        if map_id not in MAP_ORDER:
            MAP_ORDER.append(map_id)
        _prune_random_maps_locked()
    return entry


def _init_builtin_maps() -> None:
    _register_map(
        DEFAULT_MAP_ID,
        _full_real_tilki(),
        "TILKI Frontier (Real Export + POIs)",
        "real_full",
    )
    _register_map(
        TERRAIN_ONLY_MAP_ID,
        _terrain_only_tilki(),
        "TILKI Clean Terrain (No POIs)",
        "real_terrain_only",
    )
    _register_map(
        SHOWCASE_RANDOM_MAP_ID,
        _random_tilki(SHOWCASE_RANDOM_SEED, force_features=True),
        "River & Lake Valley (Hydrology Showcase)",
        "showcase_hydrology",
        SHOWCASE_RANDOM_SEED,
    )


_init_builtin_maps()


def _map_entry(map_id: str | None) -> dict[str, Any]:
    selected = str(map_id or DEFAULT_MAP_ID)
    with MAP_LOCK:
        entry = MAPS.get(selected)
    if entry is None:
        match = RANDOM_MAP_ID_RE.match(selected)
        if match:
            seed = int(match.group(1))
            return _register_map(
                selected,
                _random_tilki(seed),
                f"Random Terrain #{seed}",
                "random_fixture",
                seed,
            )
        raise ValueError(f"找不到地图 {selected!r}，请重新切换地图。")
    return entry


def _map_catalog() -> list[dict[str, Any]]:
    with MAP_LOCK:
        entries = [MAPS[map_id] for map_id in MAP_ORDER if map_id in MAPS]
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
        "source": (
            str(entry["path"].relative_to(ROOT)).replace("\\", "/")
            if ROOT in entry["path"].parents
            else f"working_maps/{entry['path'].name}"
        ),
    }


def validate_external_api_base(api_base: str) -> str:
    url = str(api_base or "").strip()
    if not url:
        raise ValueError("API base URL 不能为空。")
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http"):
        raise ValueError("API URL 仅支持 http/https 协议。")
    if parsed.scheme == "http" and not ALLOW_PRIVATE_API_BASE:
        raise ValueError("公网部署模式下，自定义 API URL 必须使用 https:// 协议。")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("API URL 缺少有效主机名。")
    if ALLOW_PRIVATE_API_BASE:
        return url
    if host in {"localhost", "0.0.0.0", "::1"} or host.endswith((".local", ".internal", ".localhost")):
        raise ValueError("出于安全限制，不允许将 API URL 指向本地或内网地址。")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        except socket.gaierror as error:
            raise ValueError(f"无法解析 API 主机名 {host}: {error}") from error
        for info in infos:
            resolved_ip = ipaddress.ip_address(info[4][0])
            if (
                resolved_ip.is_private
                or resolved_ip.is_loopback
                or resolved_ip.is_link_local
                or resolved_ip.is_multicast
                or resolved_ip.is_reserved
                or resolved_ip.is_unspecified
            ):
                raise ValueError("出于安全限制，API URL 解析到受限内网或保留 IP 地址。")
    else:
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError("出于安全限制，不允许将 API URL 指向内网或保留 IP 地址。")
    return url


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
    api_key = str(raw.get("api_key") or "").strip()
    api_base = str(raw.get("api_base") or DEFAULT_WEB_LLM_API_BASE).strip()
    if api_key:
        api_base = validate_external_api_base(api_base)
    return {
        "api_base": api_base,
        "api_key": api_key,
        "api_protocol": str(raw.get("api_protocol") or DEFAULT_WEB_LLM_PROTOCOL).strip(),
        "model": str(raw.get("model") or DEFAULT_WEB_LLM_MODEL).strip(),
        "timeout": 60,
        "retries": 1,
    }


def _layout_from(body: dict[str, Any]) -> dict[str, Any]:
    layout = body.get("layout") if isinstance(body.get("layout"), dict) else body
    return {
        "center": layout.get("center", [0.73, 0.50]),
        "width_m": layout.get("width_m", 320),
        "depth_m": layout.get("depth_m", 260),
        "near": layout.get("near", "none"),
        "max_slope": layout.get("max_slope", 0.36),
    }


def _round_coords(coords) -> list[list[float]]:
    return [[round(float(x), 5), round(float(y), 5)] for x, y in coords]


def _polygon_rings(polygon) -> list[list[list[float]]]:
    if polygon is None or polygon.is_empty:
        return []
    rings = [_round_coords(polygon.exterior.coords)]
    for interior in polygon.interiors:
        rings.append(_round_coords(interior.coords))
    return rings


def _serialize_geometry(geometry: GeometryResult | None) -> dict[str, Any] | None:
    if geometry is None:
        return None
    buildings = build_building_features(geometry)
    return {
        "scene_extent_m": geometry.scene_extent_m,
        "boundary": _polygon_rings(geometry.boundary),
        "zones": [
            {
                "id": zone.id,
                "zone_type": zone.zone_type,
                "source": zone.source,
                "priority": zone.priority,
                "rings": _polygon_rings(zone.polygon),
            }
            for zone in geometry.zones
        ],
        "roads": [
            {
                "id": road.id,
                "road_type": road.road_type,
                "source": road.source,
                "purpose": road.purpose,
                "width_m": road.width_m,
                "coords": _round_coords(road.line.coords),
            }
            for road in geometry.roads
        ],
        "lots": [
            {
                "id": lot.id,
                "zone_id": lot.zone_id,
                "zone_type": lot.zone_type,
                "zone_source": lot.zone_source,
                "floors": lot.floors,
                "height_m": lot.height_m,
                "building_type": lot.building_type,
                "slope": lot.slope,
                "terrain_band": lot.terrain_band,
                "road_distance_m": lot.road_distance_m,
                "block_area_m2": lot.block_area_m2,
                "planned_buildings": lot.planned_buildings,
                "buildable": lot.buildable,
                "rings": _polygon_rings(lot.polygon),
            }
            for lot in geometry.lots
        ],
        "buildings": [
            {
                "id": b.id,
                "lot_id": b.lot_id,
                "zone_id": b.zone_id,
                "zone_type": b.zone_type,
                "floors": b.floors,
                "height_m": b.height_m,
                "building_type": b.building_type,
                "rings": _polygon_rings(b.polygon),
            }
            for b in buildings
        ],
    }


def _sanitize_agent_calls(agent_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sanitized = []
    for call in agent_calls or []:
        sanitized.append(
            {
                "role": call.get("role"),
                "requested_model": call.get("requested_model"),
                "response_model": call.get("response_model"),
                "reasoning_effort": call.get("reasoning_effort"),
                "protocol": call.get("protocol"),
                "fallback_used": bool(call.get("fallback_used")),
                "fallback_reason": call.get("fallback_reason"),
            }
        )
    return sanitized


def _prune_old_outputs() -> None:
    with OUTPUT_CLEANUP_LOCK:
        if not OUTPUT_BASE_DIR.exists():
            return
        run_dirs = sorted(
            [
                path
                for path in OUTPUT_BASE_DIR.iterdir()
                if path.is_dir() and path.name.startswith("interactive_")
            ],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in run_dirs[MAX_OUTPUT_RUNS:]:
            shutil.rmtree(stale, ignore_errors=True)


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
            local["blocking_errors"].append(
                {
                    "code": "llm_requires_revision",
                    "message": str(llm.get("message") or "LLM 建议修改本轮输入。"),
                }
            )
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


def _generate(body: dict[str, Any], on_stage=None) -> dict[str, Any]:
    def set_stage(stage: str) -> None:
        if callable(on_stage):
            on_stage(stage)

    started = time.perf_counter()
    set_stage("preparing")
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
    run_id = "interactive_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
    output_dir = OUTPUT_BASE_DIR / run_id
    prepare_cityengine_project(output_dir)
    map_source = (
        str(entry["path"].relative_to(ROOT)).replace("\\", "/")
        if ROOT in entry["path"].parents
        else f"working_maps/{entry['path'].name}"
    )
    config = {
        **json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8")),
        "scenario": "interactive_player_settlement",
        "text_description": player_text,
        "layout": layout,
        "review_history": history[-1:],
        "map": {
            "id": entry["id"],
            "kind": entry["kind"],
            "seed": entry["seed"],
            "source": map_source,
        },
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

    set_stage("running_workflow")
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

    set_stage("exporting_cityengine")
    if program["status"] == "accepted" and geometry is not None:
        write_cityengine_handoff_v3(
            output_dir / "data",
            result["terrain"],
            geometry,
        )

    geometry_payload = _serialize_geometry(geometry)
    summary = geometry.summary() if geometry is not None else {}
    orchestration = program.get("orchestration") or {}
    sanitized_calls = _sanitize_agent_calls(orchestration.get("agent_calls") or [])
    used_repair = any(call.get("role") == "geometry_repair" for call in sanitized_calls)

    generation_llm = {
        "mode": "llm-live" if live else ("replay+repair" if used_repair else "replay"),
        "live_request": live,
        "geometry_repair_used": used_repair,
        "model": runtime["model"] if live else "recorded_structured_output",
        "description": "本次生成调用实时 LLM。" if live else "本次生成使用项目内已记录的结构化 LLM 输出。",
    }
    files = sorted(
        str(path.relative_to(output_dir)).replace("\\", "/")
        for path in output_dir.rglob("*")
        if path.is_file()
    )
    cityengine_data = output_dir / "data"
    handoff_ready = (cityengine_data / "HANDOFF_V3_STATUS.json").exists()
    building_footprints_count = len(geometry_payload["buildings"]) if geometry_payload else 0
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    bundle_zip_b64 = None
    try:
        zip_bytes = _build_run_zip_bytes(run_id)
        if len(zip_bytes) <= 2_500_000:
            bundle_zip_b64 = base64.b64encode(zip_bytes).decode("ascii")
    except Exception:  # noqa: BLE001
        bundle_zip_b64 = None

    _prune_old_outputs()

    return {
        "run_id": run_id,
        "map_id": entry["id"],
        "artifact_status": "candidate",
        "status": program["status"],
        "handoff_ready": handoff_ready,
        "elapsed_ms": elapsed_ms,
        "download_url": f"/api/download/{run_id}.zip",
        "bundle_zip_b64": bundle_zip_b64,
        "program_url": f"/api/runs/{run_id}/program",
        "files": files,
        "generation_llm": generation_llm,
        "orchestration": {
            "framework": orchestration.get("framework", "langgraph"),
            "pattern": orchestration.get("pattern", "supervisor_multi_agent"),
            "revision_count": orchestration.get("revision_count", 0),
            "agent_calls": sanitized_calls,
        },
        "world_plan": {
            "settlement_name": (program.get("world_plan") or {}).get("settlement_name"),
            "summary": (program.get("world_plan") or {}).get("summary"),
            "local_street_pattern": (program.get("world_plan") or {}).get("local_street_pattern"),
            "target_block_size_m": (program.get("world_plan") or {}).get("target_block_size_m"),
            "max_building_slope": (program.get("world_plan") or {}).get("max_building_slope"),
        },
        "review": program.get("independent_review"),
        "supervisor": program.get("supervisor_decision"),
        "revision_changes": program.get("revision_changes") or [],
        "validation": validation,
        "geometry": geometry_payload,
        "summary": {
            "roads": summary.get("road_count", 0),
            "agent_roads": summary.get("agent_road_count", 0),
            "local_roads": summary.get("automatic_local_road_count", 0),
            "lots": summary.get("lot_count", 0),
            "building_lots": summary.get("building_lot_count", 0),
            "planned_buildings": summary.get("planned_building_count", 0),
            "visual_buildings": building_footprints_count,
            "zone_counts": summary.get("zone_counts") or {},
            "scene_extent_m": summary.get("scene_extent_m", SCENE_SIZE_M),
            "validation_passed": validation.get("hard_passed"),
            "road_components": (validation.get("metrics") or {}).get("road_connected_components", 0),
        },
    }


def _submit_generate_job(body: dict[str, Any]) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    now = time.time()
    job = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "created_at": now,
        "updated_at": now,
        "elapsed_ms": 0,
        "result": None,
        "error": None,
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
        JOB_ORDER.append(job_id)
        while len(JOB_ORDER) > MAX_JOBS:
            old_id = JOB_ORDER.popleft()
            JOBS.pop(old_id, None)

    def _run() -> None:
        start = time.perf_counter()

        def on_stage(stage: str) -> None:
            with JOBS_LOCK:
                if job_id in JOBS:
                    JOBS[job_id]["status"] = "running"
                    JOBS[job_id]["stage"] = stage
                    JOBS[job_id]["updated_at"] = time.time()
                    JOBS[job_id]["elapsed_ms"] = int((time.perf_counter() - start) * 1000)

        try:
            res = _generate(body, on_stage=on_stage)
            with JOBS_LOCK:
                if job_id in JOBS:
                    JOBS[job_id]["status"] = "completed"
                    JOBS[job_id]["stage"] = "completed"
                    JOBS[job_id]["updated_at"] = time.time()
                    JOBS[job_id]["elapsed_ms"] = int((time.perf_counter() - start) * 1000)
                    JOBS[job_id]["result"] = res
        except Exception as error:  # noqa: BLE001
            with JOBS_LOCK:
                if job_id in JOBS:
                    JOBS[job_id]["status"] = "failed"
                    JOBS[job_id]["stage"] = "failed"
                    JOBS[job_id]["updated_at"] = time.time()
                    JOBS[job_id]["elapsed_ms"] = int((time.perf_counter() - start) * 1000)
                    JOBS[job_id]["error"] = str(error)

    JOB_EXECUTOR.submit(_run)
    return {"job_id": job_id, "status": "queued", "stage": "queued"}


def _get_job(job_id: str) -> dict[str, Any] | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return copy.deepcopy(job) if job else None


def _build_run_zip_bytes(run_id: str) -> bytes:
    if not RUN_ID_PATTERN.match(run_id):
        raise ValueError("非法的 run_id 格式。")
    run_dir = (OUTPUT_BASE_DIR / run_id).resolve()
    base_dir = OUTPUT_BASE_DIR.resolve()
    if base_dir not in run_dir.parents or not run_dir.is_dir():
        raise FileNotFoundError("找不到指定的生成包，可能已过期清理。")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in sorted(run_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(run_dir)
            # Do not leak raw upstream headers or server-local paths inside trace if unnecessary;
            # keep all CityEngine handoff, reports, configs, and parsed traces.
            archive.write(file_path, arcname=f"{run_id}/{rel.as_posix()}")
    return buffer.getvalue()


def _check_rate_limit(client_ip: str) -> bool:
    now = time.monotonic()
    with RATE_LOCK:
        bucket = RATE_BUCKETS.setdefault(client_ip, deque())
        while bucket and now - bucket[0] > RATE_LIMIT_WINDOW_S:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_MAX_REQUESTS:
            return False
        bucket.append(now)
        return True


def _content_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".html": "text/html; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".json": "application/json; charset=utf-8",
        ".ico": "image/x-icon",
    }.get(ext, "application/octet-stream")


class Handler(BaseHTTPRequestHandler):
    server_version = "GeoPlannerWeb/2.0"

    def _client_ip(self) -> str:
        forwarded = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        return forwarded or (self.client_address[0] if self.client_address else "unknown")

    def _send(
        self,
        status: int,
        payload: Any,
        content_type: str = "application/json; charset=utf-8",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        data = (
            payload
            if isinstance(payload, bytes)
            else (
                json.dumps(payload, ensure_ascii=False).encode("utf-8")
                if content_type.startswith("application/json")
                else str(payload).encode("utf-8")
            )
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        path = parsed.path

        if path == "/healthz":
            self._send(
                200,
                {
                    "status": "ok",
                    "service": "geoplanner-agent",
                    "uptime_seconds": int(time.time() - STARTED_AT),
                    "maps": len(MAPS),
                },
            )
            return

        if path == "/api/maps":
            self._send(200, {"maps": _map_catalog(), "default_map_id": DEFAULT_MAP_ID})
            return

        if path == "/api/map":
            map_id = query.get("map_id", [DEFAULT_MAP_ID])[0]
            try:
                self._send(200, _map_payload(map_id))
            except ValueError as error:
                self._send(404, {"error": str(error)})
            return

        if path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/") :].strip("/")
            job = _get_job(job_id)
            if job is None:
                self._send(404, {"error": "Job not found"})
                return
            self._send(200, job)
            return

        if path.startswith("/api/download/") and path.endswith(".zip"):
            run_id = path[len("/api/download/") : -4]
            try:
                archive_bytes = _build_run_zip_bytes(run_id)
                self._send(
                    200,
                    archive_bytes,
                    "application/zip",
                    {"Content-Disposition": f'attachment; filename="{run_id}_cityengine_v3.zip"'},
                )
            except ValueError as error:
                self._send(400, {"error": str(error)})
            except FileNotFoundError as error:
                self._send(404, {"error": str(error)})
            return

        if path.startswith("/api/runs/") and path.endswith("/program"):
            run_id = path[len("/api/runs/") : -len("/program")].strip("/")
            if not RUN_ID_PATTERN.match(run_id):
                self._send(400, {"error": "Invalid run_id"})
                return
            program_file = (OUTPUT_BASE_DIR / run_id / "city_program.json").resolve()
            if OUTPUT_BASE_DIR.resolve() not in program_file.parents or not program_file.is_file():
                self._send(404, {"error": "Program artifact not found"})
                return
            self._send(200, program_file.read_bytes(), "application/json; charset=utf-8")
            return

        static_rel = "index.html" if path in ("/", "") else path.lstrip("/")
        static_path = (WEB_DIR / static_rel).resolve()
        if (
            WEB_DIR.resolve() not in static_path.parents
            or not static_path.is_file()
            or static_path.suffix.lower() not in {".html", ".js", ".css", ".svg", ".png", ".ico"}
        ):
            self._send(404, {"error": "Not found"})
            return
        self._send(200, static_path.read_bytes(), _content_type_for(static_path))

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if not _check_rate_limit(self._client_ip()):
            self._send(429, {"error": "请求过于频繁，请稍后再试。"})
            return

        if parsed.path == "/api/random-map":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > MAX_BODY_BYTES:
                    raise ValueError("请求过大。")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                seed = int(body.get("seed") or random.SystemRandom().randrange(1, 1_000_000_000))
                map_id = f"random_{seed}"
                entry = _register_map(map_id, _random_tilki(seed), f"Random Terrain #{seed}", "random_fixture", seed)
                self._send(200, {"map": _map_payload(entry["id"]), "maps": _map_catalog()})
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self._send(400, {"error": str(error)})
            return

        if parsed.path not in ("/api/review", "/api/generate", "/api/jobs/generate"):
            self._send(404, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY_BYTES:
                raise ValueError("请求过大。")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if parsed.path == "/api/review":
                self._send(200, _review(body))
            elif parsed.path == "/api/jobs/generate":
                self._send(202, _submit_generate_job(body))
            else:
                self._send(200, _generate(body))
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


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    print(f"GeoPlanner Studio listening on http://{host}:{port}/", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
