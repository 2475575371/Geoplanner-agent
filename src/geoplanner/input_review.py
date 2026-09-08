from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from shapely.geometry import Point as ShapePoint

from .llm import (
    llm_api_url,
    llm_http_error_detail,
    llm_http_error_message,
    llm_response_text,
    normalize_llm_protocol,
    parse_llm_http_response,
)
from .schemas import Point2D
from .tilki import TilkiCluster, TilkiTerrain


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TILKI_EXPORT = ROOT / "inputs" / "tilki_real" / "noise_export_2026-07-01.json"
DEFAULT_ASSUMPTIONS = ROOT / "configs" / "tilki_provisional_assumptions.json"
SCENE_SIZE_M = 1000.0
DEFAULT_MAX_SLOPE = 0.36
NEAR_LABELS = {
    "main_town": "主城镇",
    "small_town": "小城镇",
    "nearest_mine": "最近的矿点",
    "forest_edge": "森林边缘",
    "water_edge": "水域边缘",
    "none": "不指定",
}


def _number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_layout(raw: dict[str, Any]) -> dict[str, Any]:
    center = raw.get("center") if isinstance(raw.get("center"), list) else []
    x = _number(center[0] if len(center) > 0 else raw.get("center_x"), 0.73)
    y = _number(center[1] if len(center) > 1 else raw.get("center_y"), 0.50)
    return {
        "center": [x, y],
        "width_m": _number(raw.get("width_m"), 320.0),
        "depth_m": _number(raw.get("depth_m"), 260.0),
        "near": str(raw.get("near") or "main_town"),
        "max_slope": _number(raw.get("max_slope"), DEFAULT_MAX_SLOPE),
    }


def _terrain_from_data(data: dict[str, Any]) -> TilkiTerrain:
    assumptions = json.loads(DEFAULT_ASSUMPTIONS.read_text(encoding="utf-8"))
    source_path = Path(str(data.get("_source_path") or DEFAULT_TILKI_EXPORT))
    return TilkiTerrain(source_path, data, assumptions)


def _footprint_samples(layout: dict[str, Any], resolution: int = 9) -> list[tuple[float, float]]:
    cx, cy = layout["center"]
    half_width = layout["width_m"] / SCENE_SIZE_M / 2
    half_depth = layout["depth_m"] / SCENE_SIZE_M / 2
    return [
        (
            cx + (col / (resolution - 1) * 2 - 1) * half_width,
            cy + (row / (resolution - 1) * 2 - 1) * half_depth,
        )
        for row in range(resolution)
        for col in range(resolution)
    ]


def _cluster_target(clusters: list[TilkiCluster], role: str, index: int = 0) -> TilkiCluster | None:
    matches = [item for item in clusters if item.role == role]
    if not matches or index >= len(matches):
        return None
    if role == "urban_anchor":
        matches.sort(key=lambda item: (item.source_size, item.sample_count), reverse=True)
    return matches[index]


def _explicit_water(terrain: TilkiTerrain, point: tuple[float, float]) -> bool:
    shape_point = ShapePoint(*point)
    return any(feature.covers(shape_point) for feature in terrain.hydrology)


def _nearest_water_edge(terrain: TilkiTerrain, center: tuple[float, float]) -> tuple[float, float] | None:
    candidates = [
        (col / 40, row / 40)
        for row in range(41)
        for col in range(41)
        if _explicit_water(terrain, (col / 40, row / 40))
    ]
    return min(candidates, key=lambda point: math.hypot(point[0] - center[0], point[1] - center[1])) if candidates else None


def _target_for_near(terrain: TilkiTerrain, layout: dict[str, Any]) -> tuple[float, float] | None:
    clusters = terrain.clusters
    near = layout["near"]
    if near == "main_town":
        cluster = _cluster_target(clusters, "urban_anchor", 0)
    elif near == "small_town":
        cluster = _cluster_target(clusters, "urban_anchor", 1)
    elif near == "nearest_mine":
        candidates = [item for item in clusters if item.role == "resource"]
        if not candidates:
            return None
        cluster = min(
            candidates,
            key=lambda item: math.hypot(
                item.center.x - layout["center"][0],
                item.center.y - layout["center"][1],
            ),
        )
    elif near == "forest_edge":
        cluster = _cluster_target(clusters, "conservation", 0)
    elif near == "water_edge":
        return _nearest_water_edge(terrain, tuple(layout["center"]))
    else:
        return None
    if cluster is None:
        return None
    anchor = cluster.planning_anchor or cluster.center
    return anchor.x, anchor.y


def review_placement(tilki: dict[str, Any], raw_layout: dict[str, Any], player_text: str = "") -> dict[str, Any]:
    terrain = _terrain_from_data(tilki)
    layout = normalize_layout(raw_layout)
    cx, cy = layout["center"]
    width_m, depth_m = layout["width_m"], layout["depth_m"]
    max_slope = layout["max_slope"]
    half_width = width_m / SCENE_SIZE_M / 2
    half_depth = depth_m / SCENE_SIZE_M / 2
    samples = _footprint_samples(layout)
    blocking: list[dict[str, str]] = []
    suggestions: list[str] = []

    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        blocking.append({"code": "center_outside_world", "message": "城镇中心必须位于 TILKI 世界的 [0,1] 坐标范围内。"})
    if cx - half_width < 0 or cx + half_width > 1 or cy - half_depth < 0 or cy + half_depth > 1:
        blocking.append({"code": "footprint_outside_world", "message": "城镇范围超出固定的 1000m × 1000m 世界。请缩小范围或移动中心。"})
    if not 100 <= width_m <= 900 or not 100 <= depth_m <= 900:
        blocking.append({"code": "invalid_size", "message": "城镇宽度和深度必须在 100m 到 900m 之间；这里的单位是现实米，不是 POI 点数量。"})

    water_points = [point for point in samples if _explicit_water(terrain, point)]
    inferred_water_band_indices = sorted(terrain.inferred_water_band_indices())
    inferred_water_points = [
        point
        for point in samples
        if terrain.band_at(Point2D(x=point[0], y=point[1]))[0] in inferred_water_band_indices
    ]
    steep_points = [
        point
        for point in samples
        if terrain.slope_at(Point2D(x=point[0], y=point[1])) > max_slope
    ]
    # Blue terrain bands are height classes only; explicit water and steepness
    # remain the placement constraints.
    restricted_points = water_points + [
        point for point in steep_points if point not in water_points
    ]
    buildable_ratio = round(1 - len(set(restricted_points)) / len(samples), 3)
    water_ratio = round(len(water_points) / len(samples), 3)
    inferred_water_ratio = round(len(inferred_water_points) / len(samples), 3)
    steep_ratio = round(len(steep_points) / len(samples), 3)
    center_point = Point2D(x=cx, y=cy)
    if _explicit_water(terrain, (cx, cy)):
        blocking.append({"code": "center_in_water", "message": "城镇中心落在导出的显式湖泊或河流上，不能直接建造。"})
    if water_ratio > 0.22:
        blocking.append({"code": "too_much_water", "message": f"当前范围约 {water_ratio:.0%} 与导出提供的显式湖泊或河流重叠，无法形成连续城镇。请缩小范围或换位置。"})
    if steep_ratio > 0.52:
        blocking.append({"code": "too_steep", "message": f"当前范围约 {steep_ratio:.0%} 的采样点超过坡度阈值 {max_slope:.2f}，不适合按这个规模建镇。"})
    if buildable_ratio < 0.45:
        blocking.append({"code": "insufficient_buildable_area", "message": f"当前范围可建地形约 {buildable_ratio:.0%}，不足以支撑请求的城镇规模。"})

    target = _target_for_near(terrain, layout)
    if layout["near"] == "nearest_mine" and target is None:
        blocking.append({"code": "missing_near_target", "message": "当前导出没有可用的 Mine POI，不能满足“靠近最近矿点”。"})
    if layout["near"] == "small_town" and target is None:
        blocking.append({"code": "missing_small_town", "message": "当前导出没有第二个 Towns 分组。"})
    if layout["near"] == "water_edge" and target is None:
        blocking.append({"code": "missing_water", "message": "当前导出没有湖泊或河流几何；蓝色地形分带不是水域。"})
    if target is not None and layout["near"] != "none":
        target_distance_m = math.hypot(cx - target[0], cy - target[1]) * SCENE_SIZE_M
        allowed_distance_m = max(width_m, depth_m) / 2 + 120
        if target_distance_m > allowed_distance_m:
            near_label = NEAR_LABELS.get(layout["near"], layout["near"])
            blocking.append({"code": "near_target_too_far", "message": f"城镇中心距离“{near_label}”约 {target_distance_m:.0f}m，超过建议上限 {allowed_distance_m:.0f}m。"})
    else:
        target_distance_m = None

    if 0.05 < water_ratio <= 0.22:
        suggestions.append("范围碰到了导出的显式水域；建议让湖泊/河流成为边界或公共开放空间，不要让住宅地块压在上面。")
    if inferred_water_ratio > 0:
        suggestions.append("范围包含蓝色低地形 band；它只表示较低高度，不是已确认的湖泊/河流，不会自动禁止建造。")
    if 0.18 < steep_ratio <= 0.52:
        suggestions.append("范围包含较多坡地；建议沿等高线缩短深度，或把住宅密度降为低。")
    if 0.45 <= buildable_ratio < 0.70:
        suggestions.append("可建地形不是连续矩形，生成时会按地形筛掉不可建点，最终城镇边界会是不规则的候选集合。")
    if width_m >= 450 or depth_m >= 450:
        suggestions.append("这是较大的城镇范围；建议先确认周围平地足够，再决定是否扩大，不要把整个 1000m 世界都当作城镇。")
    if layout["near"] == "none":
        suggestions.append("未指定邻近目标；系统会优先参考可建地形和现有 Towns，而不是任意移动城镇。")
    suggestions.append("城镇大小表示 settlement footprint 的米制范围；TILKI Towns 的 size 仍只是 House 模型点数量，不能直接换算成城镇面积。")

    if terrain.hydrology and inferred_water_band_indices:
        water_source = "explicit_geometry_plus_inferred_blue_terrain_bands"
    elif terrain.hydrology:
        water_source = "explicit_geometry"
    elif inferred_water_band_indices:
        water_source = "inferred_blue_terrain_bands"
    else:
        water_source = "none"
    explicit_lake_count = len(terrain.data.get("lakes", []) or [])
    explicit_river_count = len(terrain.data.get("rivers", []) or [])
    explicit_water_source = (
        f"显式湖泊/河流（Lake {explicit_lake_count}，River {explicit_river_count}）"
        if explicit_lake_count or explicit_river_count
        else "无"
    )
    blue_terrain_note = (
        "蓝色低地形仅作高度显示/提示"
        if inferred_water_band_indices
        else "未检测到蓝色低地形候选 band"
    )
    return {
        "layout": layout,
        "blocking_errors": blocking,
        "suggestions": suggestions,
        "passed": not blocking,
        "evidence": {
            "world_extent_m": SCENE_SIZE_M,
            "water_source": water_source,
            "inferred_water_band_indices": inferred_water_band_indices,
            "explicit_lake_count": explicit_lake_count,
            "explicit_river_count": explicit_river_count,
            "explicit_water_source": explicit_water_source,
            "blue_terrain_note": blue_terrain_note,
            "water_overlap_ratio": water_ratio,
            "inferred_water_overlap_ratio": inferred_water_ratio,
            "steep_overlap_ratio": steep_ratio,
            "buildable_ratio": buildable_ratio,
            "near_target_distance_m": round(target_distance_m, 1) if target_distance_m is not None else None,
            "town_count": sum(item.role == "urban_anchor" for item in terrain.clusters),
            "forest_count": sum(item.role == "conservation" for item in terrain.clusters),
            "mine_count": sum(item.role == "resource" for item in terrain.clusters),
        },
        "player_text": player_text,
    }


def review_with_llm(
    base_url: str,
    api_key: str,
    model: str,
    player_text: str,
    placement_review: dict[str, Any],
    round_number: int,
    api_protocol: str = "chat_completions",
    language: str = "zh",
) -> dict[str, Any]:
    if not api_key:
        return {"status": "skipped", "message": "未提供 API key，已完成本地地形检查。"}
    protocol = normalize_llm_protocol(api_protocol)
    url = llm_api_url(base_url, protocol)
    output_language = "English" if language == "en" else "Simplified Chinese"
    prompt = {
        "round": round_number,
        "player_text": player_text,
        "placement_review": placement_review,
        "instruction": f"只根据给出的地图证据判断；把 blocking_errors 当作不可接受条件，把 suggestions 当作建议。不要臆造湖泊、河流、POI或城镇边界。蓝色低地形 band 只是高度分带，不能作为禁建理由；只有显式湖泊/河流和实际 blocking_errors 才能要求 revise。返回 JSON：{{decision: accept|revise, message: string, suggestions: string[]}}。message 和 suggestions 必须使用 {output_language}。",
    }
    messages = [
        {"role": "system", "content": "你是 TILKI 地形约束审查器。输出严格 JSON，不要 markdown。"},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
    ]
    request_payload = (
        {"model": model, "stream": True, "input": messages}
        if protocol == "responses"
        else {
            "model": model,
            "temperature": 0,
            "stream": True,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }
    )
    request_body = json.dumps(request_payload, ensure_ascii=False)
    request = urllib.request.Request(
        url,
        data=request_body.encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = parse_llm_http_response(response.read().decode("utf-8"), protocol)
        content = llm_response_text(body)
        start, end = str(content).find("{"), str(content).rfind("}")
        parsed = json.loads(str(content)[start : end + 1]) if start >= 0 and end > start else {}
        if not isinstance(parsed, dict):
            raise ValueError("LLM JSON result is not an object")
        decision = parsed.get("decision") or parsed.get("verdict")
        message = (
            parsed.get("message")
            or parsed.get("rationale")
            or parsed.get("explanation")
            or parsed.get("reason")
        )
        if decision not in {"accept", "revise"}:
            raise ValueError("LLM result is missing decision=accept|revise")
        return {
            "status": "ok",
            "decision": decision,
            "message": str(message or ("LLM 建议修改当前输入。" if decision == "revise" else "LLM 接受当前输入。")),
            "suggestions": parsed.get("suggestions", []),
            "model": body.get("model", model),
        }
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        detail = llm_http_error_detail(body)
        return {
            "status": "error",
            "message": llm_http_error_message(error.code, detail, url) + " 本地地形检查仍有效。",
            "endpoint": url,
            "http_status": error.code,
        }
    except (urllib.error.URLError, TimeoutError) as error:
        return {
            "status": "error",
            "message": f"LLM 请求无法连接：{getattr(error, 'reason', error)}。本地地形检查仍有效。",
            "endpoint": url,
        }
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return {
            "status": "error",
            "message": f"LLM 返回格式无法解析：{error}。请确认该服务提供所选的 OpenAI-compatible 协议。",
            "endpoint": url,
        }
