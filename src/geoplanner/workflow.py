from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .export import export_run
from .geometry import GeometryResult, build_geometry, validate_geometry
from .llm import AgentClient
from .schemas import (
    Point2D,
    ReviewDecision,
    ReviewIssue,
    RevisionBundle,
    RoadIntent,
    RoadPlan,
    SupervisorDecision,
    WorldPlan,
    ZoneSeed,
)
from .tilki import TilkiTerrain


ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = ROOT / "prompts"
REQUIREMENTS_PATH = ROOT / "configs" / "supervisor_requirements.json"


class PlannerState(TypedDict, total=False):
    config_path: Path
    tilki_path: Path
    max_revisions: int
    config: dict
    requirements: dict
    terrain: TilkiTerrain
    tilki_context: dict
    world_plan: WorldPlan
    road_plan: RoadPlan
    geometry: GeometryResult | None
    geometry_error: str | None
    validation: dict
    review: ReviewDecision
    supervisor: SupervisorDecision
    revision_count: int
    revision_changes: list[str]
    agent_calls: list[dict]
    city_program: dict


def _prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def _unique_id(base: str, used: set[str]) -> str:
    candidate = base
    index = 2
    while candidate in used:
        candidate = f"{base}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def _ground_world_plan(
    plan: WorldPlan,
    terrain: TilkiTerrain,
    fallback_center: Point2D | None = None,
) -> WorldPlan:
    """Add missing TILKI evidence without replacing valid agent decisions."""
    zones = list(plan.zones)
    used = {zone.id for zone in zones}
    town_point = fallback_center or terrain.planning_center()
    if not any(math.hypot(zone.center.x - town_point.x, zone.center.y - town_point.y) < 0.10 for zone in zones):
        zones.append(
            ZoneSeed(
                id=_unique_id("tilki_town_mixed_use", used),
                zone_type="mixed_use",
                center=town_point,
                radius=0.10,
                min_floors=2,
                max_floors=5,
                priority=10,
                rationale="Primary enabled TILKI Towns planning anchor",
            )
        )
    nearby_forests = sorted(
        terrain.clusters_by_role("conservation"),
        key=lambda cluster: math.hypot(cluster.center.x - town_point.x, cluster.center.y - town_point.y),
    )
    for forest in nearby_forests[:2]:
        if math.hypot(forest.center.x - town_point.x, forest.center.y - town_point.y) > 0.42:
            continue
        if any(
            zone.zone_type == "green_space"
            and math.hypot(zone.center.x - forest.center.x, zone.center.y - forest.center.y) < forest.radius
            for zone in zones
        ):
            continue
        zones.append(
            ZoneSeed(
                id=_unique_id(f"{forest.id}_green", used),
                zone_type="green_space",
                center=forest.center,
                radius=forest.radius,
                min_floors=0,
                max_floors=0,
                priority=10,
                rationale=f"Preserve enabled TILKI {forest.id} cluster",
            )
        )
    return WorldPlan.model_validate({**plan.model_dump(mode="json"), "zones": zones})


def _fallback_metadata(role: str, error: Exception) -> dict[str, Any]:
    return {
        "role": role,
        "requested_model": "deterministic_fallback",
        "reasoning_effort": "none",
        "response_model": "deterministic_fallback",
        "protocol": "local",
        "stream": False,
        "fallback_used": True,
        "fallback_reason": str(error)[:500],
        "request_artifact": None,
        "raw_response_artifact": None,
        "parsed_artifact": None,
    }


def _fallback_world_plan(
    terrain: TilkiTerrain,
    layout: dict | None,
    player_text: str,
) -> WorldPlan:
    layout = layout or {}
    raw_center = layout.get("center")
    center = (
        Point2D.model_validate(raw_center)
        if isinstance(raw_center, (list, tuple)) and len(raw_center) == 2
        else terrain.planning_center()
    )
    width = max(100.0, float(layout.get("width_m", 320.0))) / 1000.0
    depth = max(100.0, float(layout.get("depth_m", 260.0))) / 1000.0
    offset_x = min(0.07, width * 0.22)
    offset_y = min(0.07, depth * 0.22)
    radius = max(0.03, min(0.075, min(width, depth) * 0.18))
    slope = min(0.60, max(0.08, float(layout.get("max_slope", 0.36))))
    zones = [
        ZoneSeed(id="fallback_mixed_use", zone_type="mixed_use", center=center, radius=radius, min_floors=2, max_floors=4, priority=10, rationale="Selected settlement centre and service core"),
        ZoneSeed(id="fallback_housing", zone_type="housing", center=Point2D(x=center.x - offset_x, y=center.y), radius=radius, min_floors=1, max_floors=3, priority=8, rationale="Housing inside the selected settlement footprint"),
        ZoneSeed(id="fallback_public", zone_type="public", center=Point2D(x=center.x + offset_x, y=center.y), radius=max(0.025, radius * 0.75), min_floors=1, max_floors=3, priority=8, rationale="Public buildings near the selected town centre"),
        ZoneSeed(id="fallback_green", zone_type="green_space", center=Point2D(x=center.x, y=center.y + offset_y), radius=max(0.025, radius * 0.8), min_floors=0, max_floors=0, priority=9, rationale="Protected open space within the selected footprint"),
    ]
    if "market" in player_text.lower() or "市场" in player_text:
        zones.append(ZoneSeed(id="fallback_market", zone_type="market", center=Point2D(x=center.x, y=center.y - offset_y), radius=max(0.025, radius * 0.7), min_floors=1, max_floors=2, priority=8, rationale="Market requested by the player"))
    return WorldPlan(
        settlement_name="Selected Terrain Settlement",
        summary="Terrain-aligned fallback plan derived from the player's selected rectangular footprint.",
        zones=zones,
        max_building_slope=slope,
        target_block_size_m=80,
        local_street_pattern="organic",
    )


def _fallback_road_plan(
    terrain: TilkiTerrain,
    world_plan: WorldPlan,
    layout: dict | None,
    player_text: str,
) -> RoadPlan:
    """Create a small terrain-routable road seed when the road LLM is unusable.

    The fallback deliberately derives its primary axis from the user's selected
    settlement footprint. It is only a seed: geometry.py still performs the
    terrain-cost routing and creates local streets.
    """
    layout = layout or {}
    raw_center = layout.get("center")
    if isinstance(raw_center, (list, tuple)) and len(raw_center) == 2:
        center = Point2D(x=float(raw_center[0]), y=float(raw_center[1]))
    else:
        center = terrain.planning_center()

    width_m = max(100.0, float(layout.get("width_m", 320.0)))
    depth_m = max(100.0, float(layout.get("depth_m", 260.0)))
    half_width = min(0.45, width_m / 2000.0)
    half_depth = min(0.45, depth_m / 2000.0)
    x_min = max(0.005, center.x - half_width)
    x_max = min(0.995, center.x + half_width)
    y_min = max(0.005, center.y - half_depth)
    y_max = min(0.995, center.y + half_depth)

    if width_m >= depth_m:
        primary_start = Point2D(x=x_min, y=center.y)
        primary_end = Point2D(x=x_max, y=center.y)
    else:
        primary_start = Point2D(x=center.x, y=y_min)
        primary_end = Point2D(x=center.x, y=y_max)

    roads = [
        RoadIntent(
            id="fallback_primary_axis",
            road_type="primary",
            start=primary_start,
            end=primary_end,
            purpose="Terrain-routed primary road across the selected settlement footprint",
        )
    ]

    # A mine connector is needed only when the request asks for one and the
    # export actually contains a resource target. Otherwise local streets are
    # intentionally left to the deterministic lot builder.
    asks_for_mine = ("mine" in player_text.lower()) or ("矿" in player_text)
    if asks_for_mine or layout.get("near") == "nearest_mine":
        resources = terrain.clusters_by_role("resource")
        if resources:
            target = min(
                resources,
                key=lambda cluster: math.hypot(
                    cluster.center.x - center.x, cluster.center.y - center.y
                ),
            )
            if math.hypot(target.center.x - center.x, target.center.y - center.y) >= 0.015:
                roads.append(
                    RoadIntent(
                        id="fallback_resource_connector",
                        road_type="secondary",
                        start=center,
                        end=target.center,
                        purpose="Connect the selected settlement to the nearest available mine",
                    )
                )

    return RoadPlan(
        roads=roads,
        target_block_size_m=world_plan.target_block_size_m,
        local_street_pattern=world_plan.local_street_pattern,
        rationale="Deterministic terrain-routed fallback based on the selected settlement footprint because the road planner response was not valid JSON.",
    )


def build_workflow(client: AgentClient):
    def load_context(state: PlannerState) -> dict[str, Any]:
        config = json.loads(state["config_path"].read_text(encoding="utf-8"))
        scene_scale = config.get("scene_scale", {})
        if scene_scale.get("extent_m", 0) <= 0 or not scene_scale.get("provenance"):
            raise ValueError("config.scene_scale requires a positive extent_m and provenance")
        assumptions_path = ROOT / config["tilki_assumptions"]
        tilki_assumptions = json.loads(assumptions_path.read_text(encoding="utf-8"))
        if tilki_assumptions["horizontal_scale"]["assumed_scene_extent_m"] != scene_scale["extent_m"]:
            raise ValueError("scene_scale.extent_m must match the confirmed TILKI assumptions")
        terrain = TilkiTerrain.load(state["tilki_path"], tilki_assumptions)
        requirements = json.loads(REQUIREMENTS_PATH.read_text(encoding="utf-8"))
        return {
            "config": config,
            "terrain": terrain,
            "tilki_context": {
                **terrain.context_for_agents(),
                "tilki_assumptions": tilki_assumptions,
            },
            "requirements": requirements,
            "revision_count": 0,
            "revision_changes": [],
            "agent_calls": [],
        }

    def world_planner(state: PlannerState) -> dict[str, Any]:
        try:
            plan, metadata = client.call_json(
                "world_planner",
                _prompt("v2_world_planner_system.txt"),
                {
                    "player_text": state["config"]["text_description"],
                    "scenario": state["config"].get("scenario"),
                    "selected_settlement_footprint": state["config"].get("layout"),
                    "tilki": state["tilki_context"],
                    "supervisor_requirements": state["requirements"],
                },
                WorldPlan,
            )
        except (RuntimeError, ValueError) as error:
            plan = _fallback_world_plan(
                state["terrain"],
                state["config"].get("layout"),
                state["config"]["text_description"],
            )
            metadata = _fallback_metadata("world_planner", error)
        return {
            "world_plan": _ground_world_plan(
                plan,
                state["terrain"],
                Point2D.model_validate(state["config"].get("layout", {}).get("center"))
                if isinstance(state["config"].get("layout", {}).get("center"), (list, tuple))
                else None,
            ),
            "agent_calls": [*state["agent_calls"], metadata],
        }

    def road_planner(state: PlannerState) -> dict[str, Any]:
        try:
            plan, metadata = client.call_json(
                "road_planner",
                _prompt("v2_road_planner_system.txt"),
                {
                    "player_text": state["config"]["text_description"],
                    "selected_settlement_footprint": state["config"].get("layout"),
                    "tilki": state["tilki_context"],
                    "world_plan": state["world_plan"].model_dump(mode="json"),
                    "supervisor_requirements": state["requirements"],
                },
                RoadPlan,
            )
        except (RuntimeError, ValueError) as error:
            plan = _fallback_road_plan(
                state["terrain"],
                state["world_plan"],
                state["config"].get("layout"),
                state["config"]["text_description"],
            )
            metadata = _fallback_metadata("road_planner", error)
        return {
            "road_plan": plan,
            "agent_calls": [*state["agent_calls"], metadata],
        }

    def geometry(state: PlannerState) -> dict[str, Any]:
        layout = state["config"].get("layout") or {}
        max_slope = layout.get("max_slope")
        try:
            world_plan = state["world_plan"]
            if max_slope is not None:
                # The web control is the user's deterministic terrain limit.
                # Do not silently tighten it because an LLM suggested a lower
                # planning value; that made valid selected areas fail routing.
                slope_limit = min(0.60, max(0.08, float(max_slope)))
                world_plan = world_plan.model_copy(
                    update={"max_building_slope": slope_limit}
                )
            result = build_geometry(
                state["terrain"],
                world_plan,
                state["road_plan"],
                float(state["config"]["scene_scale"]["extent_m"]),
                state["config"]["scene_scale"]["provenance"],
                layout=layout,
            )
            return {"geometry": result, "geometry_error": None, "world_plan": world_plan}
        except ValueError as error:
            # A valid LLM response can still contain a road seed that does
            # not cross the selected footprint. Repair the seed locally so a
            # single bad connector cannot discard the whole candidate.
            fallback_world = _fallback_world_plan(
                state["terrain"],
                layout,
                state["config"]["text_description"],
            )
            if max_slope is not None:
                fallback_world = fallback_world.model_copy(
                    update={"max_building_slope": min(0.60, max(0.08, float(max_slope)))}
                )
            fallback_roads = _fallback_road_plan(
                state["terrain"],
                fallback_world,
                layout,
                state["config"]["text_description"],
            )
            try:
                result = build_geometry(
                    state["terrain"],
                    fallback_world,
                    fallback_roads,
                    float(state["config"]["scene_scale"]["extent_m"]),
                    state["config"]["scene_scale"]["provenance"],
                    layout=layout,
                )
                return {
                    "geometry": result,
                    "geometry_error": None,
                    "world_plan": fallback_world,
                    "road_plan": fallback_roads,
                    "agent_calls": [
                        *state["agent_calls"],
                        _fallback_metadata("geometry_repair", error),
                    ],
                }
            except ValueError as fallback_error:
                return {
                    "geometry": None,
                    "geometry_error": f"{error}; deterministic repair failed: {fallback_error}",
                }

    def validate(state: PlannerState) -> dict[str, Any]:
        if state.get("geometry") is None:
            return {
                "validation": {
                    "hard_passed": False,
                    "hard_failures": [state.get("geometry_error") or "geometry generation failed"],
                    "warnings": [],
                    "cityengine_handoff": {
                        "status": "not_generated",
                        "import_verified": False,
                        "generation_verified": False,
                    },
                    "metrics": {},
                }
            }
        text_lower = state["config"]["text_description"].lower()
        return {
            "validation": validate_geometry(
                state["terrain"],
                state["world_plan"],
                state["geometry"],
                require_resource_connection=("mine" in text_lower or "矿" in text_lower),
            )
        }

    def reviewer(state: PlannerState) -> dict[str, Any]:
        try:
            review, metadata = client.call_json(
                "reviewer",
                _prompt("v2_reviewer_system.txt"),
                {
                    "player_text": state["config"]["text_description"],
                    "selected_settlement_footprint": state["config"].get("layout"),
                    "world_plan": state["world_plan"].model_dump(mode="json"),
                    "road_plan": state["road_plan"].model_dump(mode="json"),
                    "deterministic_validation": state["validation"],
                    "supervisor_requirements": state["requirements"],
                },
                ReviewDecision,
            )
        except (RuntimeError, ValueError) as error:
            failures = state["validation"].get("hard_failures", [])
            review = ReviewDecision(
                verdict="revise" if failures else "accept",
                issues=[
                    ReviewIssue(
                        code=f"deterministic_failure_{index + 1}",
                        severity="blocking",
                        message=str(failure)[:300],
                        directive=str(failure)[:300],
                    )
                    for index, failure in enumerate(failures[:10])
                ],
                summary="Local deterministic review used because the upstream reviewer was unavailable.",
            )
            metadata = _fallback_metadata("reviewer", error)
        # CityEngine verification is a later manual/HITL gate. It cannot be a
        # prerequisite for exporting the candidate handoff that will be checked.
        pending_handoff = False
        normalized_issues = []
        for issue in review.issues:
            if issue.code == "handoff_unverified" and issue.severity == "blocking":
                pending_handoff = True
                normalized_issues.append(issue.model_copy(update={"severity": "warning"}))
            else:
                normalized_issues.append(issue)
        if pending_handoff:
            blocking_remaining = any(issue.severity == "blocking" for issue in normalized_issues)
            review = ReviewDecision(
                schema_version=review.schema_version,
                verdict="revise" if blocking_remaining else "accept",
                issues=normalized_issues,
                summary=(
                    review.summary[:380]
                    + " CityEngine 导入/生成验证待人工 HITL，不阻断候选包导出。"
                ),
            )
        return {
            "review": review,
            "agent_calls": [*state["agent_calls"], metadata],
        }

    def supervisor(state: PlannerState) -> dict[str, Any]:
        try:
            decision, metadata = client.call_json(
                "supervisor",
                _prompt("v2_supervisor_system.txt"),
                {
                    "revision_count": state["revision_count"],
                    "max_revisions": state["max_revisions"],
                    "deterministic_validation": state["validation"],
                    "independent_review": state["review"].model_dump(mode="json"),
                    "world_plan": state["world_plan"].model_dump(mode="json"),
                    "road_plan": state["road_plan"].model_dump(mode="json"),
                    "supervisor_requirements": state["requirements"],
                },
                SupervisorDecision,
            )
        except (RuntimeError, ValueError) as error:
            failures = list(state["validation"].get("hard_failures", []))
            failures.extend(issue.directive for issue in state["review"].issues if issue.severity == "blocking")
            decision = SupervisorDecision(
                decision="revise" if failures else "accept",
                rationale="Local deterministic supervisor used because the upstream supervisor was unavailable.",
                revision_directives=failures[:10],
            )
            metadata = _fallback_metadata("supervisor", error)
        if not state["validation"]["hard_passed"] and decision.decision == "accept":
            decision = SupervisorDecision(
                decision="revise",
                rationale="Deterministic hard validation overrides an unsafe acceptance.",
                revision_directives=state["validation"]["hard_failures"],
            )
        if state["review"].verdict == "revise" and decision.decision == "accept":
            decision = SupervisorDecision(
                decision="revise",
                rationale="Independent blocking review overrides an unsafe acceptance.",
                revision_directives=[issue.directive for issue in state["review"].issues],
            )
        if (
            state["validation"]["hard_passed"]
            and state["review"].verdict == "accept"
            and decision.decision == "revise"
            and not any(issue.severity == "blocking" for issue in state["review"].issues)
        ):
            decision = SupervisorDecision(
                decision="accept",
                rationale="确定性验证和独立审查均无阻断项；CityEngine 交接待人工 HITL 验证，不阻断候选包导出。",
                revision_directives=[],
            )
        return {
            "supervisor": decision,
            "agent_calls": [*state["agent_calls"], metadata],
        }

    def route_after_supervisor(state: PlannerState) -> str:
        needs_revision = (
            state["supervisor"].decision == "revise"
            or not state["validation"]["hard_passed"]
        )
        if needs_revision and state["revision_count"] < state["max_revisions"]:
            return "revision"
        return "assemble"

    def revision(state: PlannerState) -> dict[str, Any]:
        try:
            bundle, metadata = client.call_json(
                "revision",
                _prompt("v2_revision_system.txt"),
                {
                    "player_text": state["config"]["text_description"],
                    "selected_settlement_footprint": state["config"].get("layout"),
                    "tilki": state["tilki_context"],
                    "world_plan": state["world_plan"].model_dump(mode="json"),
                    "road_plan": state["road_plan"].model_dump(mode="json"),
                    "deterministic_validation": state["validation"],
                    "independent_review": state["review"].model_dump(mode="json"),
                    "supervisor_decision": state["supervisor"].model_dump(mode="json"),
                },
                RevisionBundle,
            )
        except (RuntimeError, ValueError) as error:
            fallback_world = _fallback_world_plan(
                state["terrain"],
                state["config"].get("layout"),
                state["config"]["text_description"],
            )
            bundle = RevisionBundle(
                world_plan=fallback_world,
                road_plan=_fallback_road_plan(
                    state["terrain"],
                    fallback_world,
                    state["config"].get("layout"),
                    state["config"]["text_description"],
                ),
                changes=["Rebuilt zones and road seeds inside the selected terrain footprint."],
            )
            metadata = _fallback_metadata("revision", error)
        layout = state["config"].get("layout") or {}
        raw_center = layout.get("center")
        fallback_center = (
            Point2D.model_validate(raw_center)
            if isinstance(raw_center, (list, tuple)) and len(raw_center) == 2
            else None
        )
        return {
            "world_plan": _ground_world_plan(
                bundle.world_plan,
                state["terrain"],
                fallback_center,
            ),
            "road_plan": bundle.road_plan,
            "revision_count": state["revision_count"] + 1,
            "revision_changes": [*state["revision_changes"], *bundle.changes],
            "agent_calls": [*state["agent_calls"], metadata],
        }

    def assemble(state: PlannerState) -> dict[str, Any]:
        accepted = (
            state["validation"]["hard_passed"]
            and state["review"].verdict == "accept"
            and state["supervisor"].decision == "accept"
        )
        return {
            "city_program": {
                "schema_version": "geoplanner-city-program-v2",
                "status": "accepted" if accepted else "failed_review",
                "source": {
                    "scenario": state["config"].get("scenario"),
                    "player_text": state["config"]["text_description"],
                    "tilki_path": str(state["tilki_path"]),
                    "scene_scale": state["config"]["scene_scale"],
                    "tilki_assumptions": state["tilki_context"]["tilki_assumptions"],
                },
                "orchestration": {
                    "framework": "langgraph",
                    "pattern": "supervisor_multi_agent",
                    "roles": [
                        "world_planner",
                        "road_planner",
                        "reviewer",
                        "supervisor",
                        "revision",
                    ],
                    "revision_count": state["revision_count"],
                    "agent_calls": state["agent_calls"],
                },
                "world_plan": state["world_plan"].model_dump(mode="json"),
                "road_plan": state["road_plan"].model_dump(mode="json"),
                "geometry": state["geometry"].summary() if state.get("geometry") else None,
                "validation": state["validation"],
                "independent_review": state["review"].model_dump(mode="json"),
                "supervisor_decision": state["supervisor"].model_dump(mode="json"),
                "revision_changes": state["revision_changes"],
            }
        }

    builder = StateGraph(PlannerState)
    builder.add_node("load_context", load_context)
    builder.add_node("world_planner_agent", world_planner)
    builder.add_node("road_planner_agent", road_planner)
    builder.add_node("build_road_defined_lots", geometry)
    builder.add_node("deterministic_validation", validate)
    builder.add_node("reviewer_agent", reviewer)
    builder.add_node("supervisor_agent", supervisor)
    builder.add_node("revision_agent", revision)
    builder.add_node("assemble_city_program", assemble)
    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "world_planner_agent")
    builder.add_edge("world_planner_agent", "road_planner_agent")
    builder.add_edge("road_planner_agent", "build_road_defined_lots")
    builder.add_edge("build_road_defined_lots", "deterministic_validation")
    builder.add_edge("deterministic_validation", "reviewer_agent")
    builder.add_edge("reviewer_agent", "supervisor_agent")
    builder.add_conditional_edges(
        "supervisor_agent",
        route_after_supervisor,
        {"revision": "revision_agent", "assemble": "assemble_city_program"},
    )
    builder.add_edge("revision_agent", "build_road_defined_lots")
    builder.add_edge("assemble_city_program", END)
    return builder.compile()


def run_geoplanner(
    client: AgentClient,
    config_path: Path,
    tilki_path: Path,
    output_dir: Path,
    max_revisions: int = 1,
    export_legacy: bool = True,
) -> dict:
    result = build_workflow(client).invoke(
        {
            "config_path": config_path,
            "tilki_path": tilki_path,
            "max_revisions": max_revisions,
        }
    )
    if result["city_program"]["status"] == "accepted" and export_legacy:
        export_run(
            output_dir,
            result["terrain"],
            result["geometry"],
            result["city_program"],
            result["validation"],
        )
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "city_program.json").write_text(
            json.dumps(result["city_program"], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (output_dir / "validation_report.json").write_text(
            json.dumps(result["validation"], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return result
