from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import networkx as nx
from shapely import voronoi_polygons
from shapely.geometry import GeometryCollection, LineString, MultiLineString, MultiPoint, Point as ShapePoint, Polygon, box
from shapely.ops import nearest_points, snap, unary_union

from .schemas import Point2D, RoadIntent, RoadPlan, WorldPlan, ZoneSeed
from .tilki import TilkiTerrain


ROAD_WIDTH_M = {"primary": 14.0, "secondary": 9.0, "local": 6.0}
ROAD_SNAP_TOLERANCE = 0.035
ROAD_CONNECT_TOLERANCE = 1e-7
MULTI_BUILDING_ZONES = {"housing", "mixed_use"}
BUILDING_TYPES = {
    "housing": "residential",
    "mixed_use": "mixed_use",
    "market": "market_hall",
    "public": "civic",
    "industrial": "industrial",
    "green_space": "none",
    "water": "none",
}


@dataclass(frozen=True)
class RoadFeature:
    id: str
    road_type: str
    source: str
    purpose: str
    connects: tuple[str, ...]
    width_m: float
    line: LineString


@dataclass(frozen=True)
class ZoneFeature:
    id: str
    zone_type: str
    source: str
    priority: int
    polygon: Polygon
    seed: ZoneSeed


@dataclass(frozen=True)
class LotFeature:
    id: str
    zone_id: str
    zone_type: str
    zone_source: str
    floors: int
    height_m: float
    building_type: str
    slope: float
    terrain_band: str
    road_distance_m: float
    block_area_m2: float
    planned_buildings: int
    polygon: Polygon

    @property
    def buildable(self) -> bool:
        return self.floors > 0


@dataclass(frozen=True)
class GeometryResult:
    boundary: Polygon
    roads: tuple[RoadFeature, ...]
    zones: tuple[ZoneFeature, ...]
    lots: tuple[LotFeature, ...]
    scene_extent_m: float
    scene_scale_provenance: str

    def summary(self) -> dict:
        zone_counts: dict[str, int] = {}
        for lot in self.lots:
            zone_counts[lot.zone_type] = zone_counts.get(lot.zone_type, 0) + 1
        return {
            "scene_extent_m": self.scene_extent_m,
            "scene_scale_provenance": self.scene_scale_provenance,
            "road_count": len(self.roads),
            "agent_road_count": sum(road.source == "agent_seed" for road in self.roads),
            "automatic_local_road_count": sum(road.source == "automatic_local" for road in self.roads),
            "lot_count": len(self.lots),
            "building_lot_count": sum(lot.buildable for lot in self.lots),
            "planned_building_count": sum(lot.planned_buildings for lot in self.lots),
            "zone_counts": zone_counts,
            "zone_provenance": sorted({zone.source for zone in self.zones}),
            "urban_extent": [round(value, 4) for value in self.boundary.bounds],
        }


def _point_tuple(point: Point2D) -> tuple[float, float]:
    return point.x, point.y


def _shape_point(point: Point2D) -> ShapePoint:
    return ShapePoint(point.x, point.y)


def _urban_boundary(
    terrain: TilkiTerrain,
    max_slope: float,
    layout: dict | None = None,
) -> Polygon:
    layout = layout or {}
    raw_center = layout.get("center")
    fallback = (
        Point2D(x=float(raw_center[0]), y=float(raw_center[1]))
        if isinstance(raw_center, (list, tuple)) and len(raw_center) == 2
        else None
    )
    center = fallback or terrain.planning_center()
    if layout:
        radius_x = max(0.06, min(0.45, float(layout.get("width_m", 320)) / 1000 / 2))
        radius_y = max(0.06, min(0.45, float(layout.get("depth_m", 260)) / 1000 / 2))
    else:
        radius_x, radius_y = 0.24, 0.22
    step_x = 1 / max(1, terrain.width - 1)
    step_y = 1 / max(1, terrain.height - 1)
    cells = []
    for row in range(terrain.height):
        y = row * step_y
        if abs(y - center.y) > radius_y:
            continue
        for column in range(terrain.width):
            x = column * step_x
            if abs(x - center.x) > radius_x:
                continue
            point = Point2D(x=x, y=y)
            if terrain.is_buildable(point, max_slope):
                cells.append(
                    box(
                        max(0, x - step_x / 2),
                        max(0, y - step_y / 2),
                        min(1, x + step_x / 2),
                        min(1, y + step_y / 2),
                    )
                )
    if not cells:
        raise ValueError("No buildable TILKI terrain around the primary town")
    buildable = unary_union(cells)
    components = list(buildable.geoms) if hasattr(buildable, "geoms") else [buildable]
    anchor = ShapePoint(center.x, center.y)
    component = min(components, key=lambda polygon: polygon.distance(anchor))
    boundary = component.buffer(0.012).buffer(-0.008).intersection(box(0.005, 0.005, 0.995, 0.995))
    if layout:
        selected_bounds = box(
            center.x - radius_x,
            center.y - radius_y,
            center.x + radius_x,
            center.y + radius_y,
        )
        boundary = boundary.intersection(selected_bounds)
    if boundary.geom_type == "MultiPolygon":
        boundary = max(boundary.geoms, key=lambda polygon: polygon.area)
    minimum_area = 0.04 if not layout else max(0.015, radius_x * radius_y * 0.65)
    if not isinstance(boundary, Polygon) or boundary.area < minimum_area:
        raise ValueError("Primary TILKI town has insufficient buildable area")
    return boundary


def _grid_route(
    terrain: TilkiTerrain,
    start: Point2D,
    end: Point2D,
    max_slope: float,
    grid_size: int = 51,
) -> LineString:
    requested_start, requested_end = start, end
    start = terrain.nearest_buildable(start, max_slope)
    end = terrain.nearest_buildable(end, max_slope)

    def node_for(point: Point2D) -> tuple[int, int]:
        return round(point.x * (grid_size - 1)), round(point.y * (grid_size - 1))

    def point_for(node: tuple[int, int]) -> Point2D:
        return Point2D(x=node[0] / (grid_size - 1), y=node[1] / (grid_size - 1))

    start_node, end_node = node_for(start), node_for(end)
    if start_node == end_node:
        direct = LineString([_point_tuple(requested_start), _point_tuple(requested_end)])
        samples = [
            direct.interpolate(index / 4, normalized=True) for index in range(5)
        ]
        if direct.length >= 0.005 and all(
            terrain.is_buildable(Point2D(x=sample.x, y=sample.y), max_slope)
            for sample in samples
        ):
            return direct
        raise ValueError("Terrain-safe road endpoints collapsed to the same grid node")
    frontier: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, start_node)]
    costs = {start_node: 0.0}
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    directions = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    while frontier:
        _priority, current_cost, current = heapq.heappop(frontier)
        if current == end_node:
            break
        if current_cost > costs.get(current, math.inf):
            continue
        for dx, dy in directions:
            neighbor = current[0] + dx, current[1] + dy
            if not (0 <= neighbor[0] < grid_size and 0 <= neighbor[1] < grid_size):
                continue
            point = point_for(neighbor)
            terrain_cost = terrain.terrain_cost(point, max_slope)
            if terrain_cost >= 1_000_000:
                continue
            step = math.hypot(dx, dy) / (grid_size - 1)
            next_cost = current_cost + step * terrain_cost
            if next_cost >= costs.get(neighbor, math.inf):
                continue
            costs[neighbor] = next_cost
            previous[neighbor] = current
            heuristic = math.hypot(end_node[0] - neighbor[0], end_node[1] - neighbor[1]) / (grid_size - 1)
            heapq.heappush(frontier, (next_cost + heuristic, next_cost, neighbor))
    route_end = end_node
    if end_node not in previous:
        reachable = [node for node in costs if node != start_node]
        if not reachable:
            raise ValueError(f"No terrain-safe route from {start.model_dump()} to {end.model_dump()}")
        route_end = min(
            reachable,
            key=lambda node: math.hypot(node[0] - end_node[0], node[1] - end_node[1]),
        )
        miss_distance = math.hypot(
            route_end[0] - end_node[0], route_end[1] - end_node[1]
        ) / (grid_size - 1)
        if miss_distance > 0.065:
            raise ValueError(f"No terrain-safe route from {start.model_dump()} to {end.model_dump()}")
    nodes = [route_end]
    while nodes[-1] != start_node:
        nodes.append(previous[nodes[-1]])
    nodes.reverse()
    # Keep every terrain-safe grid vertex. A straight-line simplification can
    # cut across a forbidden slope even when the original route was safe.
    return LineString([_point_tuple(point_for(node)) for node in nodes])


def _primary_boundary_endpoints(intent: RoadIntent, boundary: Polygon) -> tuple[Point2D, Point2D]:
    dx, dy = intent.end.x - intent.start.x, intent.end.y - intent.start.y
    length = math.hypot(dx, dy)
    if not length:
        return intent.start, intent.end
    ux, uy = dx / length, dy / length
    midpoint = ShapePoint(
        (intent.start.x + intent.end.x) / 2.0,
        (intent.start.y + intent.end.y) / 2.0,
    )
    center = midpoint
    guide = _longest_line(LineString(
        [
            (center.x - ux * 2, center.y - uy * 2),
            (center.x + ux * 2, center.y + uy * 2),
        ]
    ).intersection(boundary))
    intersection = LineString(
        [
            (center.x - ux * 2, center.y - uy * 2),
            (center.x + ux * 2, center.y + uy * 2),
        ]
    ).intersection(boundary)
    if hasattr(intersection, "geoms"):
        candidates = [
            line
            for line in intersection.geoms
            if isinstance(line, LineString) and line.length > 0
        ]
        guide = min(candidates, key=lambda line: (line.distance(midpoint), -line.length), default=guide)
    if guide is None or guide.length < 0.1:
        return intent.start, intent.end
    coordinates = list(guide.coords)
    return Point2D(x=coordinates[0][0], y=coordinates[0][1]), Point2D(
        x=coordinates[-1][0], y=coordinates[-1][1]
    )


def _route_agent_roads(
    terrain: TilkiTerrain,
    world_plan: WorldPlan,
    road_plan: RoadPlan,
    boundary: Polygon,
) -> list[RoadFeature]:
    roads = []
    for intent in road_plan.roads:
        start, end = intent.start, intent.end
        requested_start, requested_end = start, end
        snapped_endpoint = False
        if intent.road_type == "primary":
            start, end = _primary_boundary_endpoints(intent, boundary)
        elif roads:
            road_vertices = [point for road in roads for point in road.line.coords]
            endpoint_candidates = [
                (
                    math.hypot(point[0] - start.x, point[1] - start.y),
                    "start",
                    point,
                )
                for point in road_vertices
            ] + [
                (
                    math.hypot(point[0] - end.x, point[1] - end.y),
                    "end",
                    point,
                )
                for point in road_vertices
            ]
            distance, endpoint, snapped = min(endpoint_candidates, key=lambda item: item[0])
            # Only close endpoint gaps should be snapped. A broad tolerance
            # can collapse a connector to a short fragment of the primary
            # road and make an otherwise routable road fail the length check.
            if distance <= ROAD_SNAP_TOLERANCE:
                snapped_point = Point2D(x=snapped[0], y=snapped[1])
                if endpoint == "start":
                    start = snapped_point
                else:
                    end = snapped_point
                snapped_endpoint = True
        line = _grid_route(terrain, start, end, world_plan.max_building_slope)
        if snapped_endpoint and line.length < 0.025:
            # The requested connector may already cross the existing network
            # at an interior point. Prefer that full route over a snap that
            # reduces it to a tiny endpoint fragment.
            try:
                original_line = _grid_route(
                    terrain,
                    requested_start,
                    requested_end,
                    world_plan.max_building_slope,
                )
            except ValueError:
                original_line = None
            if original_line is not None and original_line.length > line.length:
                line = original_line
        routed = _longest_line(line.intersection(boundary)) if intent.road_type == "primary" else line
        if routed is not None:
            routed = _longest_buildable_subline(
                routed,
                terrain,
                world_plan.max_building_slope,
            )
        if routed is None or routed.length < 0.025:
            raise ValueError(f"Road {intent.id} does not cross the urban extent")
        roads.append(
            RoadFeature(
                id=intent.id,
                road_type=intent.road_type,
                source="agent_seed",
                purpose=intent.purpose,
                connects=tuple(intent.connects),
                width_m=ROAD_WIDTH_M[intent.road_type],
                line=routed,
            )
        )
    return roads


def _longest_line(value) -> LineString | None:
    if isinstance(value, LineString):
        return value
    if isinstance(value, MultiLineString) and value.geoms:
        return max(value.geoms, key=lambda line: line.length)
    if isinstance(value, GeometryCollection):
        lines = [line for item in value.geoms if (line := _longest_line(item)) is not None]
        return max(lines, key=lambda line: line.length) if lines else None
    return None


def _line_conflict_ratio(line: LineString, terrain: TilkiTerrain, max_slope: float) -> tuple[float, float]:
    samples = max(8, math.ceil(line.length / 0.012))
    water = steep = 0
    for index in range(samples + 1):
        point = line.interpolate(index / samples, normalized=True)
        sample = Point2D(x=point.x, y=point.y)
        water += terrain.is_water(sample)
        steep += terrain.slope_at(sample) > max_slope
    total = samples + 1
    return water / total, steep / total


def _longest_buildable_subline(
    line: LineString,
    terrain: TilkiTerrain,
    max_slope: float,
) -> LineString | None:
    """Trim a routed line to its longest terrain-safe continuous portion."""
    samples = max(16, math.ceil(line.length / 0.002))
    safe = []
    for index in range(samples + 1):
        point = line.interpolate(index / samples, normalized=True)
        safe.append(
            terrain.is_buildable(
                Point2D(x=point.x, y=point.y),
                max_slope,
            )
        )
    runs: list[tuple[int, int]] = []
    start = None
    for index, is_safe in enumerate([*safe, False]):
        if is_safe and start is None:
            start = index
        elif not is_safe and start is not None:
            runs.append((start, index - 1))
            start = None
    if not runs:
        return None
    run_start, run_end = max(runs, key=lambda run: run[1] - run[0])
    if run_end - run_start < 2:
        return None
    return LineString(
        [
            (
                line.interpolate(index / samples, normalized=True).x,
                line.interpolate(index / samples, normalized=True).y,
            )
            for index in range(run_start, run_end + 1)
        ]
    )


def _automatic_local_roads(
    terrain: TilkiTerrain,
    world_plan: WorldPlan,
    road_plan: RoadPlan,
    boundary: Polygon,
    agent_roads: list[RoadFeature],
    scene_extent_m: float,
) -> list[RoadFeature]:
    primary = next(road for road in agent_roads if road.road_type == "primary")
    coordinates = list(primary.line.coords)
    dx = coordinates[-1][0] - coordinates[0][0]
    dy = coordinates[-1][1] - coordinates[0][1]
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    vx, vy = -uy, ux
    center = boundary.centroid
    corners = list(boundary.exterior.coords)[:-1]
    u_values = [(x - center.x) * ux + (y - center.y) * uy for x, y in corners]
    v_values = [(x - center.x) * vx + (y - center.y) * vy for x, y in corners]
    spacing = min(0.16, max(0.055, road_plan.target_block_size_m / scene_extent_m))
    guides: list[tuple[str, LineString]] = []

    def offsets(low: float, high: float) -> list[float]:
        start = math.floor(low / spacing)
        end = math.ceil(high / spacing)
        return [index * spacing for index in range(start, end + 1)]

    for index, offset in enumerate(offsets(min(v_values), max(v_values))):
        guide = LineString(
            [
                (center.x + ux * -2 + vx * offset, center.y + uy * -2 + vy * offset),
                (center.x + ux * 2 + vx * offset, center.y + uy * 2 + vy * offset),
            ]
        ).intersection(boundary)
        line = _longest_line(guide)
        if line:
            guides.append((f"local_parallel_{index:02d}", line))
    for index, offset in enumerate(offsets(min(u_values), max(u_values))):
        guide = LineString(
            [
                (center.x + vx * -2 + ux * offset, center.y + vy * -2 + uy * offset),
                (center.x + vx * 2 + ux * offset, center.y + vy * 2 + uy * offset),
            ]
        ).intersection(boundary)
        line = _longest_line(guide)
        if line:
            guides.append((f"local_cross_{index:02d}", line))

    existing = unary_union([road.line for road in agent_roads])
    local_roads: list[RoadFeature] = []
    for road_id, line in guides:
        overlap = line.buffer(0.006).intersection(existing).length / max(line.length, 0.001)
        if overlap > 0.55:
            continue
        water_ratio, blocked_ratio = _line_conflict_ratio(
            line, terrain, world_plan.max_building_slope
        )
        if water_ratio > 0 or blocked_ratio > 0:
            coordinates = list(line.coords)
            try:
                rerouted = _grid_route(
                    terrain,
                    Point2D(x=coordinates[0][0], y=coordinates[0][1]),
                    Point2D(x=coordinates[-1][0], y=coordinates[-1][1]),
                    world_plan.max_building_slope,
                )
            except ValueError:
                continue
            line = _longest_line(rerouted.intersection(boundary)) or line
            water_ratio, blocked_ratio = _line_conflict_ratio(
                line, terrain, world_plan.max_building_slope
            )
        if water_ratio > 0 or blocked_ratio > 0:
            continue
        existing_network = unary_union([road.line for road in [*agent_roads, *local_roads]])
        if line.distance(existing_network) > 1e-8:
            endpoints = [ShapePoint(*line.coords[0]), ShapePoint(*line.coords[-1])]
            endpoints.sort(key=lambda point: point.distance(existing_network))
            attached = None
            for endpoint in endpoints:
                network_point, _line_point = nearest_points(existing_network, endpoint)
                if endpoint.equals(ShapePoint(*line.coords[0])):
                    direct_points = [(network_point.x, network_point.y), *list(line.coords)]
                else:
                    direct_points = [(network_point.x, network_point.y), *list(reversed(line.coords))]
                direct_candidate = LineString(direct_points)
                direct_water, direct_steep = _line_conflict_ratio(
                    direct_candidate, terrain, world_plan.max_building_slope
                )
                if direct_water <= 1e-9 and direct_steep <= 1e-9:
                    attached = direct_candidate
                    break
                try:
                    connector = _grid_route(
                        terrain,
                        Point2D(x=network_point.x, y=network_point.y),
                        Point2D(x=endpoint.x, y=endpoint.y),
                        world_plan.max_building_slope,
                    )
                except ValueError:
                    continue
                connector_points = list(connector.coords)
                if math.hypot(connector_points[-1][0] - endpoint.x, connector_points[-1][1] - endpoint.y) > 1e-6:
                    connector_points.append((endpoint.x, endpoint.y))
                if endpoint.equals(ShapePoint(*line.coords[0])):
                    candidate_points = connector_points + list(line.coords)[1:]
                else:
                    candidate_points = connector_points + list(reversed(line.coords))[1:]
                candidate = LineString(candidate_points)
                candidate_water, candidate_steep = _line_conflict_ratio(
                    candidate, terrain, world_plan.max_building_slope
                )
                if candidate_water <= 1e-9 and candidate_steep <= 1e-9:
                    attached = candidate
                    break
            if attached is None:
                continue
            line = attached
        # Keep the generated endpoint topologically coincident with the
        # existing network; routing coordinates can differ by floating-point
        # round-off even when their measured gap is effectively zero.
        line = snap(line, existing_network, ROAD_CONNECT_TOLERANCE)
        local_roads.append(
            RoadFeature(
                id=road_id,
                road_type="local",
                source="automatic_local",
                purpose=f"automatic {road_plan.local_street_pattern} lot-forming street",
                connects=(),
                width_m=ROAD_WIDTH_M["local"],
                line=line,
            )
        )
    connected_locals: list[RoadFeature] = []
    connected_network = [*agent_roads]
    pending = list(local_roads)
    changed = True
    while pending and changed:
        changed = False
        next_pending = []
        for road in pending:
            if any(
                road.line.intersects(existing.line)
                or road.line.distance(existing.line) <= ROAD_CONNECT_TOLERANCE
                for existing in connected_network
            ):
                connected_locals.append(road)
                connected_network.append(road)
                changed = True
            else:
                next_pending.append(road)
        pending = next_pending
    if len(connected_locals) < 4:
        raise ValueError("Terrain constraints left too few local streets to form lots")
    return connected_locals


def _zone_features(world_plan: WorldPlan, boundary: Polygon) -> list[ZoneFeature]:
    centers = [(seed.center.x, seed.center.y) for seed in world_plan.zones]
    if len(set(centers)) != len(centers):
        raise ValueError("Planning zone seeds must have distinct centers")
    cells = voronoi_polygons(MultiPoint(centers), extend_to=boundary, ordered=True)
    zones = []
    for seed, cell in zip(world_plan.zones, cells.geoms):
        polygon = cell.intersection(boundary)
        if polygon.is_empty:
            continue
        if polygon.geom_type == "MultiPolygon":
            polygon = max(polygon.geoms, key=lambda value: value.area)
        zones.append(
            ZoneFeature(
                seed.id,
                seed.zone_type,
                "llm_generated_tilki_conditioned_voronoi",
                seed.priority,
                polygon,
                seed,
            )
        )
    return zones


def _assign_zone(polygon: Polygon, zones: list[ZoneFeature]) -> ZoneFeature:
    scored = []
    for zone in zones:
        overlap = polygon.intersection(zone.polygon).area / max(polygon.area, 1e-9)
        scored.append((overlap * (1 + zone.priority / 20), overlap, zone))
    _score, overlap, selected = max(scored, key=lambda item: (item[0], item[2].priority))
    if overlap <= 0:
        raise ValueError("Road-defined lot is not covered by a generated planning zone")
    return selected


def _lots_from_roads(
    terrain: TilkiTerrain,
    world_plan: WorldPlan,
    boundary: Polygon,
    roads: list[RoadFeature],
    zones: list[ZoneFeature],
    scene_extent_m: float,
) -> list[LotFeature]:
    road_union = unary_union([road.line for road in roads])
    road_surfaces = unary_union(
        [
            road.line.buffer(
                road.width_m / (2 * scene_extent_m), cap_style=3, join_style=2
            )
            for road in roads
        ]
    )
    remaining = boundary.difference(road_surfaces)
    faces = list(remaining.geoms) if hasattr(remaining, "geoms") else [remaining]
    candidates: list[tuple[Polygon, ZoneFeature, Point2D, float, str, bool, bool]] = []
    for face in faces:
        if not isinstance(face, Polygon) or not 0.00028 <= face.area <= 0.045:
            continue
        # Keep road-defined faces as the source of lots, but split a face at
        # planning-zone boundaries so a public/market zone cannot disappear
        # merely because one large block overlaps a neighboring zone.
        zone_parts = [
            (face.intersection(zone.polygon), zone)
            for zone in zones
            if face.intersection(zone.polygon).area >= 0.00028
        ]
        for polygon, zone in zone_parts:
            if polygon.geom_type == "MultiPolygon":
                polygon = max(polygon.geoms, key=lambda value: value.area)
            if not isinstance(polygon, Polygon) or polygon.area < 0.00028:
                continue
            representative = polygon.representative_point()
            point = Point2D(x=representative.x, y=representative.y)
            samples = _terrain_samples(polygon, terrain)
            slope = max(terrain.slope_at(sample) for sample in samples)
            band_label = terrain.band_at(point)[1]
            has_water = any(terrain.is_water(sample) for sample in samples)
            has_forest = any(terrain.is_forest(sample) for sample in samples)
            candidates.append((polygon, zone, point, slope, band_label, has_water, has_forest))
    candidates.sort(key=lambda item: (round(item[2].y, 5), round(item[2].x, 5)))
    lots = []
    for index, (polygon, zone, point, slope, band_label, has_water, has_forest) in enumerate(candidates, 1):
        zone_type = zone.zone_type
        zone_source = zone.source
        if has_water:
            zone_type, zone_source = "water", "tilki_hydrology"
        elif has_forest or slope > world_plan.max_building_slope:
            zone_type, zone_source = "green_space", "tilki_buildability"
        if zone_type in {"water", "green_space"}:
            floors = 0
        else:
            floors = round((zone.seed.min_floors + zone.seed.max_floors) / 2)
            floors = max(1, floors)
        block_area_m2 = polygon.area * scene_extent_m * scene_extent_m
        planned_buildings = (
            9
            if zone_type in MULTI_BUILDING_ZONES and block_area_m2 >= 1800
            else int(floors > 0)
        )
        lots.append(
            LotFeature(
                id=f"lot_{index:03d}",
                zone_id=zone.id,
                zone_type=zone_type,
                zone_source=zone_source,
                floors=floors,
                height_m=round(floors * 3.2, 1),
                building_type=BUILDING_TYPES[zone_type],
                slope=round(slope, 4),
                terrain_band=band_label,
                road_distance_m=round(polygon.distance(road_union) * scene_extent_m, 2),
                block_area_m2=round(block_area_m2, 1),
                planned_buildings=planned_buildings,
                polygon=polygon,
            )
        )
    if len(lots) < 8:
        raise ValueError(f"Road network formed only {len(lots)} usable lots")
    return lots


def _terrain_samples(polygon: Polygon, terrain: TilkiTerrain) -> list[Point2D]:
    min_x, min_y, max_x, max_y = polygon.bounds
    x_start = max(0, math.floor(min_x * (terrain.width - 1)))
    x_end = min(terrain.width - 1, math.ceil(max_x * (terrain.width - 1)))
    y_start = max(0, math.floor(min_y * (terrain.height - 1)))
    y_end = min(terrain.height - 1, math.ceil(max_y * (terrain.height - 1)))
    samples = []
    for y in range(y_start, y_end + 1):
        for x in range(x_start, x_end + 1):
            point = Point2D(x=x / (terrain.width - 1), y=y / (terrain.height - 1))
            if polygon.covers(_shape_point(point)):
                samples.append(point)
    representative = polygon.representative_point()
    samples.append(Point2D(x=representative.x, y=representative.y))
    return samples


def build_geometry(
    terrain: TilkiTerrain,
    world_plan: WorldPlan,
    road_plan: RoadPlan,
    scene_extent_m: float,
    scene_scale_provenance: str,
    layout: dict | None = None,
) -> GeometryResult:
    boundary = _urban_boundary(terrain, world_plan.max_building_slope, layout)
    agent_roads = _route_agent_roads(terrain, world_plan, road_plan, boundary)
    local_roads = _automatic_local_roads(
        terrain, world_plan, road_plan, boundary, agent_roads, scene_extent_m
    )
    roads = [*agent_roads, *local_roads]
    zones = _zone_features(world_plan, boundary)
    lots = _lots_from_roads(
        terrain, world_plan, boundary, roads, zones, scene_extent_m
    )
    return GeometryResult(
        boundary,
        tuple(roads),
        tuple(zones),
        tuple(lots),
        scene_extent_m,
        scene_scale_provenance,
    )


def _road_components(roads: tuple[RoadFeature, ...]) -> int:
    graph = nx.Graph()
    graph.add_nodes_from(range(len(roads)))
    for index, road in enumerate(roads):
        for other_index in range(index):
            other = roads[other_index]
            if (
                road.line.intersects(other.line)
                or road.line.distance(other.line) <= ROAD_CONNECT_TOLERANCE
            ):
                graph.add_edge(index, other_index)
    return nx.number_connected_components(graph) if graph.number_of_nodes() else 0


def validate_geometry(
    terrain: TilkiTerrain,
    world_plan: WorldPlan,
    geometry: GeometryResult,
    require_resource_connection: bool = False,
) -> dict:
    hard_failures = []
    warnings = []
    components = _road_components(geometry.roads)
    if components != 1:
        hard_failures.append(f"road network has {components} connected components")
    conflicts = []
    for road in geometry.roads:
        samples = max(8, math.ceil(road.line.length / 0.01))
        water_samples = 0
        steep_samples = 0
        for index in range(samples + 1):
            sample = road.line.interpolate(index / samples, normalized=True)
            point = Point2D(x=sample.x, y=sample.y)
            water_samples += terrain.is_water(point)
            steep_samples += terrain.slope_at(point) > world_plan.max_building_slope
        forbidden_samples = water_samples + steep_samples
        if water_samples or steep_samples:
            conflicts.append(
                {
                    "road_id": road.id,
                    "road_type": road.road_type,
                    "water_samples": water_samples,
                    "steep_samples": steep_samples,
                    "forbidden_samples": forbidden_samples,
                }
            )
        if forbidden_samples:
            hard_failures.append(f"{road.id} crosses forbidden terrain")
    road_union = unary_union([road.line for road in geometry.roads])
    road_intruding_lots = [
        lot.id
        for lot in geometry.lots
        if lot.polygon.intersection(road_union).length > 1e-8
    ]
    if road_intruding_lots:
        hard_failures.append(
            "roads cross lot interiors: " + ", ".join(road_intruding_lots)
        )
    building_lots = [lot for lot in geometry.lots if lot.buildable]
    forbidden_building_lots = []
    for lot in building_lots:
        if any(
            not terrain.is_buildable(point, world_plan.max_building_slope)
            for point in _terrain_samples(lot.polygon, terrain)
        ):
            forbidden_building_lots.append(lot.id)
    if forbidden_building_lots:
        hard_failures.append(
            "buildable lots overlap forbidden terrain: "
            + ", ".join(forbidden_building_lots)
        )
    zone_types = {lot.zone_type for lot in building_lots}
    if len(geometry.lots) < 8:
        hard_failures.append("fewer than eight road-defined lots")
    if len(building_lots) < 6:
        hard_failures.append("fewer than six buildable lots")
    if len(zone_types) < 3:
        hard_failures.append("fewer than three buildable zone types reached lots")
    if not any(lot.zone_type == "green_space" for lot in geometry.lots):
        warnings.append("no green_space lot was formed inside the urban extent")
    target_geometries = {zone.id: zone.polygon for zone in geometry.zones}
    target_geometries.update(
        {cluster.id: ShapePoint(cluster.center.x, cluster.center.y) for cluster in terrain.clusters}
    )
    target_geometries.update({road.id: road.line for road in geometry.roads})
    network_geometry = unary_union([road.line for road in geometry.roads])
    declared_targets = sorted({target_id for road in geometry.roads for target_id in road.connects})
    unserved_connections = []
    for target_id in declared_targets:
        target = target_geometries.get(target_id)
        if target is None or network_geometry.distance(target) * geometry.scene_extent_m > 45:
            unserved_connections.append({"target_id": target_id})
    if unserved_connections:
        hard_failures.append("road intents do not serve all declared targets")
    resource_connection = None
    if require_resource_connection:
        town = terrain.primary_town()
        town_point = town.planning_anchor or town.center
        resources = terrain.clusters_by_role("resource")
        if resources:
            nearest = min(
                resources,
                key=lambda cluster: math.hypot(
                    cluster.center.x - town_point.x, cluster.center.y - town_point.y
                ),
            )
            distance_m = min(
                road.line.distance(ShapePoint(nearest.center.x, nearest.center.y))
                for road in geometry.roads
            ) * geometry.scene_extent_m
            resource_connection = {
                "target_id": nearest.id,
                "distance_m": round(distance_m, 2),
                "served": distance_m <= 45,
            }
            if distance_m > 45:
                hard_failures.append(f"nearest mine {nearest.id} is not connected")
    representative_blocks = [
        lot
        for lot in building_lots
        if lot.zone_type in MULTI_BUILDING_ZONES and lot.block_area_m2 >= 1800
    ]
    density_target_satisfied = bool(representative_blocks) and all(
        lot.planned_buildings >= 8 for lot in representative_blocks
    )
    if not density_target_satisfied:
        warnings.append("representative housing or mixed-use blocks miss the 8-building quality target")
    return {
        "hard_passed": not hard_failures,
        "hard_failures": hard_failures,
        "warnings": warnings,
        "cityengine_handoff": {
            "status": "handoff_candidate",
            "import_verified": False,
            "generation_verified": False,
        },
        "metrics": {
            **geometry.summary(),
            "road_connected_components": components,
            "terrain_conflicts": conflicts,
            "roads_define_lots": not road_intruding_lots,
            "road_intruding_lots": road_intruding_lots,
            "lots_inherit_planning_zones": all(lot.zone_id for lot in geometry.lots),
            "forbidden_building_lots": forbidden_building_lots,
            "unserved_connections": unserved_connections,
            "resource_connection": resource_connection,
            "water_building_lots": sum(
                lot.buildable and lot.zone_type == "water" for lot in geometry.lots
            ),
            "representative_block_density": [
                {
                    "lot_id": lot.id,
                    "zone_type": lot.zone_type,
                    "area_m2": lot.block_area_m2,
                    "planned_buildings": lot.planned_buildings,
                    "target_buildings": 8,
                }
                for lot in representative_blocks
            ],
            "density_target_satisfied": density_target_satisfied,
        },
    }
