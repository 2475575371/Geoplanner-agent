from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.ops import triangulate, unary_union

from .export import (
    BuildingFeature,
    build_building_features,
    build_ground_features,
    write_building_cga,
    write_ground_cga,
    write_road_cga,
    write_lots_cga,
    write_shapefiles,
    _write_heightmap,
    _write_heightmap_manifest,
    _write_world_file,
    _write_terrain_texture,
)
from .geometry import GeometryResult
from .schemas import Point2D
from .tilki import TilkiTerrain


SCENE_EXTENT_M = 1000.0
MATERIAL_LIBRARY = "ce_handoff_v3.mtl"
# CityEngine graph, direct shapes, OBJ, and Terrain share one centered X/Z
# ground-plane contract. Elevation is supplied by the single imported Terrain.
COORDINATE_MAPPING = "X = (u - 0.5) * 1000m; Y = terrain_mesh_height(u,v); Z = (0.5 - v) * 1000m"
SHP_MIRROR_X = False
SHP_MIRROR_Y = False
SHP_COORDINATE_MAPPING = "SHP X = (u - 0.5) * 1000m; SHP Y = (0.5 - v) * 1000m; no SHP Z; Terrain supplies elevation"
ROAD_SURFACE_OFFSET_M = 0.15
PLOT_SURFACE_OFFSET_M = 0.08
GROUND_SURFACE_OFFSET_M = 0.08
BUILDING_BASE_OFFSET_M = 0.25
BUILDING_ROOF_CLEARANCE_M = 0.05
CITYENGINE_MAP_DIR = "maps"
CITYENGINE_HEIGHTMAP = "maps/ce_terrain_heightmap.png"
CITYENGINE_TEXTURE = "maps/ce_terrain_texture.png"
CITYENGINE_HEIGHTMAP_WORLD_FILE = "maps/ce_terrain_heightmap.pgw"
CITYENGINE_IMPORT_SCRIPT = "CITYENGINE_IMPORT.py"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_OUTPUT_DIR = PROJECT_ROOT / "output"
CITYENGINE_PROJECT_DIRECTORIES = (
    "assets",
    "bin",
    "data",
    "images",
    "maps",
    "models",
    "rules",
    "scenes",
    "scripts",
)

ZONE_MATERIALS = {
    "housing": "plot_housing",
    "mixed_use": "plot_mixed_use",
    "market": "plot_market",
    "public": "plot_public",
    "industrial": "plot_industrial",
    "green_space": "plot_green_space",
    "water": "plot_water",
}
BUILDING_MATERIALS = {
    "housing": "building_housing",
    "mixed_use": "building_mixed_use",
    "market": "building_market",
    "public": "building_public",
    "industrial": "building_industrial",
}
MATERIAL_COLORS = {
    "terrain_band_1": (0.12, 0.30, 0.62),
    "terrain_band_2": (0.20, 0.43, 0.78),
    "terrain_band_3": (0.72, 0.76, 0.34),
    "terrain_band_4": (0.33, 0.60, 0.08),
    "terrain_band_5": (0.24, 0.42, 0.08),
    "terrain_band_6": (0.36, 0.25, 0.22),
    "terrain_band_7": (0.27, 0.21, 0.19),
    "terrain_band_8": (0.90, 0.91, 0.88),
    "road_surface": (0.12, 0.14, 0.15),
    "plot_housing": (0.72, 0.48, 0.18),
    "plot_mixed_use": (0.72, 0.24, 0.28),
    "plot_market": (0.82, 0.62, 0.14),
    "plot_public": (0.23, 0.43, 0.73),
    "plot_industrial": (0.42, 0.45, 0.48),
    "plot_green_space": (0.20, 0.57, 0.34),
    "plot_water": (0.08, 0.34, 0.64),
    "building_housing": (0.65, 0.31, 0.12),
    "building_mixed_use": (0.64, 0.16, 0.18),
    "building_market": (0.88, 0.51, 0.08),
    "building_public": (0.16, 0.34, 0.62),
    "building_industrial": (0.30, 0.32, 0.35),
    "coordinate_anchor": (0.95, 0.95, 0.95),
}


@dataclass
class _Face:
    group: str
    material: str
    indices: tuple[int, int, int]


class _ObjBuilder:
    def __init__(self, material_library: str) -> None:
        self.material_library = material_library
        self.vertices: list[tuple[float, float, float]] = []
        self.faces: list[_Face] = []

    def vertex(self, point: tuple[float, float, float]) -> int:
        self.vertices.append(point)
        return len(self.vertices)

    def triangle(
        self,
        points: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
        material: str,
        group: str,
        upward: bool = False,
    ) -> None:
        a, b, c = points
        if upward and _cross_y(a, b, c) < 0:
            b, c = c, b
        elif not upward:
            # Keep side-face normals outward when those faces are not
            # reoriented by the Y-up check.
            b, c = c, b
        indices = (self.vertex(a), self.vertex(b), self.vertex(c))
        self.faces.append(_Face(group, material, indices))

    def write(self, path: Path) -> None:
        lines = [f"mtllib {self.material_library}", "o GeoPlanner_CityEngine_Handoff_v3", "s off"]
        lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in self.vertices)
        current_group = None
        current_material = None
        for face in self.faces:
            if face.group != current_group:
                lines.append(f"g {face.group}")
                current_group = face.group
            if face.material != current_material:
                lines.append(f"usemtl {face.material}")
                current_material = face.material
            lines.append("f " + " ".join(str(index) for index in face.indices))
        path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _cross_y(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float:
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ac = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    return ab[2] * ac[0] - ab[0] * ac[2]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _ce_x(u: float) -> float:
    return (u - 0.5) * SCENE_EXTENT_M


def _ce_z(v: float) -> float:
    return (0.5 - v) * SCENE_EXTENT_M


def _source_height(terrain: TilkiTerrain, u: float, v: float) -> float:
    """Sample the same piecewise-linear surface represented by ce_terrain.obj."""
    gx = _clamp01(u) * (terrain.width - 1)
    gy = _clamp01(v) * (terrain.height - 1)
    x0 = min(terrain.width - 2, max(0, math.floor(gx)))
    y0 = min(terrain.height - 2, max(0, math.floor(gy)))
    tx = gx - x0
    ty = gy - y0
    h00 = float(terrain.values[y0, x0])
    h10 = float(terrain.values[y0, x0 + 1])
    h01 = float(terrain.values[y0 + 1, x0])
    h11 = float(terrain.values[y0 + 1, x0 + 1])
    if tx + ty <= 1.0:
        normalized = h00 + tx * (h10 - h00) + ty * (h01 - h00)
    else:
        normalized = h11 + (1.0 - tx) * (h01 - h11) + (1.0 - ty) * (h10 - h11)
    return normalized * terrain.relief_m


def _ce_point(terrain: TilkiTerrain, u: float, v: float, offset_m: float = 0.0) -> tuple[float, float, float]:
    return (
        _ce_x(u),
        _source_height(terrain, u, v) + offset_m,
        _ce_z(v),
    )


def _terrain_triangle(terrain: TilkiTerrain, col: int, row: int, second: bool) -> Polygon:
    x0 = col / (terrain.width - 1)
    x1 = (col + 1) / (terrain.width - 1)
    y0 = row / (terrain.height - 1)
    y1 = (row + 1) / (terrain.height - 1)
    points = [(x1, y0), (x1, y1), (x0, y1)] if second else [(x0, y0), (x1, y0), (x0, y1)]
    return Polygon([*points, points[0]])


def _polygons(value) -> list[Polygon]:
    if isinstance(value, Polygon):
        return [value] if not value.is_empty else []
    if isinstance(value, MultiPolygon):
        return [polygon for polygon in value.geoms if not polygon.is_empty]
    if isinstance(value, GeometryCollection):
        result: list[Polygon] = []
        for item in value.geoms:
            result.extend(_polygons(item))
        return result
    return []


def _candidate_cells(terrain: TilkiTerrain, polygon: Polygon) -> tuple[range, range]:
    min_x, min_y, max_x, max_y = polygon.bounds
    col_start = max(0, math.floor(min_x * (terrain.width - 1)) - 1)
    col_end = min(terrain.width - 2, math.ceil(max_x * (terrain.width - 1)) + 1)
    row_start = max(0, math.floor(min_y * (terrain.height - 1)) - 1)
    row_end = min(terrain.height - 2, math.ceil(max_y * (terrain.height - 1)) + 1)
    return range(col_start, col_end + 1), range(row_start, row_end + 1)


def _add_draped_polygon(
    builder: _ObjBuilder,
    terrain: TilkiTerrain,
    polygon: Polygon,
    material: str,
    group: str,
    offset_m: float,
) -> None:
    polygon = polygon.buffer(0)
    if polygon.is_empty:
        return
    for component in _polygons(polygon):
        columns, rows = _candidate_cells(terrain, component)
        for row in rows:
            for col in columns:
                for second in (False, True):
                    clipped = component.intersection(_terrain_triangle(terrain, col, row, second))
                    for piece in _polygons(clipped):
                        for triangle in triangulate(piece):
                            if not piece.covers(triangle):
                                continue
                            coords = list(triangle.exterior.coords)[:3]
                            points = tuple(
                                _ce_point(terrain, float(x), float(y), offset_m)
                                for x, y in coords
                            )
                            builder.triangle(points, material, group, upward=True)


def _add_constant_polygon(
    builder: _ObjBuilder,
    polygon: Polygon,
    material: str,
    group: str,
    y_m: float,
    upward: bool = True,
) -> None:
    polygon = polygon.buffer(0)
    for component in _polygons(polygon):
        for triangle in triangulate(component):
            if not component.covers(triangle):
                continue
            coords = list(triangle.exterior.coords)[:3]
            points = tuple((_ce_x(x), y_m, _ce_z(y)) for x, y in coords)
            builder.triangle(points, material, group, upward=upward)


def _add_coordinate_anchor(
    builder: _ObjBuilder,
    terrain: TilkiTerrain,
    u: float,
    v: float,
    group: str,
) -> None:
    """Write a small vertical marker whose group name identifies source-map position."""
    center = _ce_point(terrain, u, v, 0.10)
    half = 2.0
    top = center[1] + 14.0
    edge = SCENE_EXTENT_M / 2.0
    x0 = max(-edge + 0.5, center[0] - half)
    x1 = min(edge - 0.5, center[0] + half)
    z0 = max(-edge + 0.5, center[2] - half)
    z1 = min(edge - 0.5, center[2] + half)
    bottom = (x0, center[1], z0), (x1, center[1], z0), (x1, center[1], z1), (x0, center[1], z1)
    upper = (x0, top, z0), (x1, top, z0), (x1, top, z1), (x0, top, z1)
    builder.triangle((bottom[0], bottom[1], bottom[2]), "coordinate_anchor", group, upward=True)
    builder.triangle((bottom[0], bottom[2], bottom[3]), "coordinate_anchor", group, upward=True)
    for index in range(4):
        next_index = (index + 1) % 4
        builder.triangle((bottom[index], bottom[next_index], upper[next_index]), "coordinate_anchor", group)
        builder.triangle((bottom[index], upper[next_index], upper[index]), "coordinate_anchor", group)
    builder.triangle((upper[0], upper[2], upper[1]), "coordinate_anchor", group, upward=True)
    builder.triangle((upper[0], upper[3], upper[2]), "coordinate_anchor", group, upward=True)


def _max_terrain_height(terrain: TilkiTerrain, polygon: Polygon) -> float:
    heights: list[float] = []
    for component in _polygons(polygon.buffer(0)):
        columns, rows = _candidate_cells(terrain, component)
        for row in rows:
            for col in columns:
                for second in (False, True):
                    clipped = component.intersection(_terrain_triangle(terrain, col, row, second))
                    for piece in _polygons(clipped):
                        heights.extend(
                            _source_height(terrain, float(x), float(y))
                            for x, y in list(piece.exterior.coords)[:-1]
                        )
    if not heights:
        point = polygon.representative_point()
        return _source_height(terrain, point.x, point.y)
    return max(heights)


def _write_mtl(path: Path) -> None:
    lines = ["# GeoPlanner CityEngine handoff v3 materials", "illum 2"]
    for name, (red, green, blue) in MATERIAL_COLORS.items():
        lines.extend(
            [
                f"newmtl {name}",
                f"Kd {red:.4f} {green:.4f} {blue:.4f}",
                "Ka 0.05 0.05 0.05",
                "Ks 0.05 0.05 0.05",
                "d 1.0",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="ascii")


def _write_terrain(path: Path, terrain: TilkiTerrain) -> None:
    builder = _ObjBuilder(MATERIAL_LIBRARY)
    for row in range(terrain.height - 1):
        for col in range(terrain.width - 1):
            x0 = col / (terrain.width - 1)
            x1 = (col + 1) / (terrain.width - 1)
            y0 = row / (terrain.height - 1)
            y1 = (row + 1) / (terrain.height - 1)
            a = _ce_point(terrain, x0, y0)
            b = _ce_point(terrain, x1, y0)
            c = _ce_point(terrain, x1, y1)
            d = _ce_point(terrain, x0, y1)
            band = terrain.band_at(Point2D(x=(x0 + x1) / 2, y=(y0 + y1) / 2))[0]
            material = f"terrain_band_{band}"
            group = f"terrain_cell_{row:03d}_{col:03d}"
            builder.triangle((a, b, d), material, group, upward=True)
            builder.triangle((b, c, d), material, group, upward=True)
    builder.write(path)


def _road_surface(geometry: GeometryResult) -> Polygon | MultiPolygon | GeometryCollection:
    surfaces = [
        road.line.buffer(road.width_m / (2.0 * SCENE_EXTENT_M), cap_style=2, join_style=2)
        for road in geometry.roads
    ]
    if not surfaces:
        return GeometryCollection()
    return unary_union(surfaces).intersection(box(0.0, 0.0, 1.0, 1.0))


def _write_roads(path: Path, terrain: TilkiTerrain, geometry: GeometryResult) -> None:
    builder = _ObjBuilder(MATERIAL_LIBRARY)
    for index, polygon in enumerate(_polygons(_road_surface(geometry)), 1):
        _add_draped_polygon(builder, terrain, polygon, "road_surface", f"road_surface_{index:03d}", ROAD_SURFACE_OFFSET_M)
    builder.write(path)


def _write_plots(path: Path, terrain: TilkiTerrain, geometry: GeometryResult) -> None:
    builder = _ObjBuilder(MATERIAL_LIBRARY)
    for lot in geometry.lots:
        material = ZONE_MATERIALS.get(lot.zone_type, "plot_green_space")
        _add_draped_polygon(builder, terrain, lot.polygon, material, f"plot_{lot.id}", PLOT_SURFACE_OFFSET_M)
    builder.write(path)


def _add_building(
    builder: _ObjBuilder,
    terrain: TilkiTerrain,
    building: BuildingFeature,
) -> None:
    polygon = building.polygon.buffer(0)
    if polygon.is_empty or not isinstance(polygon, Polygon):
        return
    material = BUILDING_MATERIALS.get(building.zone_type, "building_housing")
    group = f"building_{building.id}"
    # Keep the footprint in real metres and use a flat engineered pad at the
    # highest sampled contact point. This prevents a 20m-scale building from
    # cutting through the raster between its corners on a sloped site.
    base_height = _max_terrain_height(terrain, polygon) + BUILDING_BASE_OFFSET_M
    _add_constant_polygon(builder, polygon, material, group, base_height)
    ring = list(polygon.exterior.coords)[:-1]
    base = [
        (_ce_x(float(x)), base_height, _ce_z(float(y)))
        for x, y in ring
    ]
    if len(base) < 3:
        return
    building_height = max(2.5, building.height_m)
    roof_ring = [
        (point[0], point[1] + building_height + BUILDING_ROOF_CLEARANCE_M, point[2])
        for point in base
    ]
    for index, point in enumerate(base):
        next_index = (index + 1) % len(base)
        next_point = base[next_index]
        next_roof = roof_ring[next_index]
        roof_point = roof_ring[index]
        builder.triangle((point, next_point, next_roof), material, group)
        builder.triangle((point, next_roof, roof_point), material, group)
    _add_constant_polygon(
        builder,
        polygon,
        material,
        group,
        base_height + building_height + BUILDING_ROOF_CLEARANCE_M,
    )


def _write_buildings(path: Path, terrain: TilkiTerrain, geometry: GeometryResult) -> tuple[BuildingFeature, ...]:
    buildings = build_building_features(geometry)
    builder = _ObjBuilder(MATERIAL_LIBRARY)
    for building in buildings:
        _add_building(builder, terrain, building)
    builder.write(path)
    return buildings


def _write_coordinate_anchors(
    path: Path,
    csv_path: Path,
    terrain: TilkiTerrain,
) -> None:
    anchors = (
        ("web_top_left", 0.05, 0.05),
        ("web_top_right", 0.95, 0.05),
        ("web_bottom_left", 0.05, 0.95),
        ("web_bottom_right", 0.95, 0.95),
        ("web_center", 0.50, 0.50),
    )
    builder = _ObjBuilder(MATERIAL_LIBRARY)
    with csv_path.open("w", encoding="ascii", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "web_u", "web_v", "ce_x", "ce_y_ground", "ce_z", "meaning"])
        for anchor_id, u, v in anchors:
            point = _ce_point(terrain, u, v)
            writer.writerow([anchor_id, u, v, point[0], point[1], point[2], "v=0 is web top; v=1 is web bottom"])
            _add_coordinate_anchor(builder, terrain, u, v, anchor_id)
    builder.write(path)


def _write_csvs(
    output_dir: Path,
    terrain: TilkiTerrain,
    geometry: GeometryResult,
    buildings: tuple[BuildingFeature, ...],
    mirror_x: bool = SHP_MIRROR_X,
    mirror_y: bool = SHP_MIRROR_Y,
) -> None:
    def shp_x(value: float) -> float:
        value = 1.0 - value if mirror_x else value
        return (value - 0.5) * SCENE_EXTENT_M

    def shp_z(value: float) -> float:
        value = 1.0 - value if mirror_y else value
        return (0.5 - value) * SCENE_EXTENT_M

    with (output_dir / "roads_v3.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "id",
                "road_type",
                "source",
                "width_m",
                "web_start_u",
                "web_start_v",
                "obj_start_x",
                "obj_start_z",
                "shp_start_x",
                "shp_start_z",
                "web_end_u",
                "web_end_v",
                "obj_end_x",
                "obj_end_z",
                "shp_end_x",
                "shp_end_z",
            ]
        )
        for road in geometry.roads:
            start_u, start_v = road.line.coords[0]
            end_u, end_v = road.line.coords[-1]
            writer.writerow(
                [
                    road.id,
                    road.road_type,
                    road.source,
                    road.width_m,
                    start_u,
                    start_v,
                    _ce_x(start_u),
                    _ce_z(start_v),
                    shp_x(start_u),
                    shp_z(start_v),
                    end_u,
                    end_v,
                    _ce_x(end_u),
                    _ce_z(end_v),
                    shp_x(end_u),
                    shp_z(end_v),
                ]
            )
    with (output_dir / "plots_v3.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "id",
                "zone_id",
                "zone_type",
                "floors",
                "height_m",
                "slope",
                "planned_buildings",
                "center_web_u",
                "center_web_v",
                "obj_center_x",
                "obj_center_z",
                "shp_center_x",
                "shp_center_z",
            ]
        )
        for lot in geometry.lots:
            center = lot.polygon.representative_point()
            writer.writerow(
                [
                    lot.id,
                    lot.zone_id,
                    lot.zone_type,
                    lot.floors,
                    lot.height_m,
                    lot.slope,
                    lot.planned_buildings,
                    center.x,
                    center.y,
                    _ce_x(center.x),
                    _ce_z(center.y),
                    shp_x(center.x),
                    shp_z(center.y),
                ]
            )
    with (output_dir / "buildings_v3.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "lot_id", "zone_id", "zone_type", "floors", "height_m", "building_type", "footprint_index"])
        for building in buildings:
            writer.writerow([building.id, building.lot_id, building.zone_id, building.zone_type, building.floors, building.height_m, building.building_type, building.footprint_index])


def _write_cityengine_shapes_json(
    path: Path,
    terrain: TilkiTerrain,
    geometry: GeometryResult,
    buildings: tuple[BuildingFeature, ...],
    ground: tuple,
) -> None:
    def points(polygon):
        return [[float(x), float(y)] for x, y in polygon.exterior.coords[:-1]]

    def lot_attributes(lot):
        return {
            "id": lot.id,
            "zone_type": lot.zone_type,
            "floors": lot.floors,
            "height_m": lot.height_m,
            "building_type": lot.building_type,
        }

    payload = {
        "ce_lots": [
            {
                "points": points(lot.polygon),
                "surface_offset_m": PLOT_SURFACE_OFFSET_M,
                "attributes": lot_attributes(lot),
            }
            for lot in geometry.lots
        ],
        "ce_buildings": [
            {
                "points": points(building.polygon),
                "flat_y": _max_terrain_height(terrain, building.polygon) + BUILDING_BASE_OFFSET_M,
                "attributes": {
                    "id": building.id,
                    "lot_id": building.lot_id,
                    "zone_type": building.zone_type,
                    "floors": building.floors,
                    "height_m": building.height_m,
                    "building_type": building.building_type,
                },
            }
            for building in buildings
        ],
        "ce_ground": [
            {
                "points": points(feature.polygon),
                "surface_offset_m": GROUND_SURFACE_OFFSET_M,
                "attributes": {
                    "id": feature.id,
                    "zone_type": feature.zone_type,
                    "source": feature.source,
                },
            }
            for feature in ground
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="ascii")


def _surface_validation(geometry: GeometryResult, buildings: tuple[BuildingFeature, ...]) -> dict:
    road_surface = _road_surface(geometry)
    lot_overlaps = []
    for index, left in enumerate(geometry.lots):
        for right in geometry.lots[index + 1 :]:
            if left.polygon.intersection(right.polygon).area > 1e-10:
                lot_overlaps.append([left.id, right.id])
    building_overlaps = []
    for index, left in enumerate(buildings):
        for right in buildings[index + 1 :]:
            if left.polygon.intersection(right.polygon).area > 1e-10:
                building_overlaps.append([left.id, right.id])
    buildings_outside_lots = []
    lots_by_id = {lot.id: lot for lot in geometry.lots}
    for building in buildings:
        lot = lots_by_id.get(building.lot_id)
        if lot is None or not lot.polygon.covers(building.polygon):
            buildings_outside_lots.append(building.id)
    road_intrusions = [
        lot.id
        for lot in geometry.lots
        if lot.polygon.intersection(road_surface).area > 1e-10
    ]
    return {
        "coordinate_extent": {
            "source_extent": [0.0, 1.0, 0.0, 1.0],
            "cityengine_extent": [
                -SCENE_EXTENT_M / 2.0,
                SCENE_EXTENT_M / 2.0,
                -SCENE_EXTENT_M / 2.0,
                SCENE_EXTENT_M / 2.0,
            ],
            "mapping": "ce_x = (web_u - 0.5) * 1000; ce_z = (0.5 - web_v) * 1000",
            "source_v_axis": "v=0 is web top; v=1 is web bottom",
        },
        "roads_within_terrain_canvas": road_surface.difference(box(0.0, 0.0, 1.0, 1.0)).area <= 1e-10,
        "road_surface_does_not_enter_lots": not road_intrusions,
        "road_intruding_lots": road_intrusions,
        "lot_surfaces_do_not_overlap": not lot_overlaps,
        "lot_overlaps": lot_overlaps,
        "buildings_inside_corresponding_lots": not buildings_outside_lots,
        "buildings_outside_lots": buildings_outside_lots,
        "building_surfaces_do_not_overlap": not building_overlaps,
        "building_overlaps": building_overlaps,
        "all_layers_share_terrain_sampler": True,
        "terrain_contact_rule": "roads and non-building draped layers use the same piecewise-linear terrain sampler; generated shape layers add their documented clearance offsets",
        "building_vertical_rule": "each real-world footprint uses a flat pad at its highest sampled terrain contact plus clearance; no large terrain penetration",
        "surface_offsets_m": {
            "road": ROAD_SURFACE_OFFSET_M,
            "plot": PLOT_SURFACE_OFFSET_M,
            "ground": GROUND_SURFACE_OFFSET_M,
            "building_base": BUILDING_BASE_OFFSET_M,
            "building_roof_clearance": BUILDING_ROOF_CLEARANCE_M,
        },
    }


def _merge_obj_files(output_dir: Path, names: tuple[str, ...], target: Path) -> None:
    """Combine already-world-space OBJ layers without changing any vertex coordinates."""
    lines = [f"mtllib {MATERIAL_LIBRARY}", "o GeoPlanner_CityEngine_Scene_v3", "s off"]
    vertex_offset = 0
    for name in names:
        source = output_dir / name
        for line in source.read_text(encoding="ascii").splitlines():
            if line.startswith("mtllib ") or line.startswith("o ") or line == "s off":
                continue
            if line.startswith("v "):
                lines.append(line)
            elif line.startswith("f "):
                indices = []
                for token in line[2:].split():
                    parts = token.split("/")
                    parts[0] = str(int(parts[0]) + vertex_offset)
                    indices.append("/".join(parts))
                lines.append("f " + " ".join(indices))
            else:
                lines.append(line)
        vertex_offset += sum(
            1 for line in source.read_text(encoding="ascii").splitlines() if line.startswith("v ")
        )
    target.write_text("\n".join(lines) + "\n", encoding="ascii")


def _write_manifest(
    path: Path,
    terrain: TilkiTerrain,
    geometry: GeometryResult,
    buildings: tuple[BuildingFeature, ...],
    validation: dict,
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "geoplanner-cityengine-handoff-v3",
                "handoff_version": "v3",
                "generated_at_utc": _utc_timestamp(),
                "artifact_status": "candidate",
                "cityengine_import_verified": False,
                "coordinate_contract": {
                    "source": "GeoPlanner normalized web/TILKI coordinates; u=left_to_right, v=top_to_bottom",
                    "cityengine_axes": "X=horizontal axis with +X toward web-right, Y=up/elevation, Z=top_to_bottom",
                    "mapping": COORDINATE_MAPPING,
                    "shp_mapping": SHP_COORDINATE_MAPPING,
                    "shp_mirror_x": SHP_MIRROR_X,
                    "shp_mirror_y": SHP_MIRROR_Y,
                    "source_v_axis": "v=0 is web top; v=1 is web bottom",
                    "origin": "web center maps to CityEngine (0, terrain_height, 0); canvas spans -500..500",
                    "unit": "metres",
                    "obj_up_axis": "Y",
                    "do_not_flip_on_import": True,
                },
                "terrain": {
                    "source": str(terrain.source_path),
                    "samples": [terrain.width, terrain.height],
                    "world_extent_m": SCENE_EXTENT_M,
                    "reference_point": "bottom_left",
                    "location_m": [-SCENE_EXTENT_M / 2.0, -SCENE_EXTENT_M / 2.0],
                    "elevation_range_m": [0.0, float(terrain.relief_m)],
                    "elevation_formula": "raw_normalized_height * 100m; exact TILKI flattening curve remains unresolved",
                    "mesh_height_sampler": "piecewise-linear over the same two triangles written to ce_terrain.obj",
                    "heightmap": CITYENGINE_HEIGHTMAP,
                    "texture": CITYENGINE_TEXTURE,
                    "world_file": CITYENGINE_HEIGHTMAP_WORLD_FILE,
                    "import_script": None,
                    "import_mode": "manual",
                    "heightmap_manifest": "ce_terrain_heightmap.json",
                    "asset_directory": CITYENGINE_MAP_DIR,
                    "cityengine_terrain_required": True,
                },
                "layers": {
                    "ce_terrain.obj": "Y-up visual terrain mesh for orientation/fallback",
                    CITYENGINE_HEIGHTMAP: "16-bit grayscale heightmap; import as the CityEngine Terrain layer",
                    CITYENGINE_TEXTURE: "RGB terrain-band texture; set as the Terrain Texture File",
                    "ce_roads.obj": "merged road ribbons draped on terrain; road width retained in roads_v3.csv",
                    "ce_plots.obj": "road-defined plot surfaces draped on terrain; one group per lot",
                    "ce_buildings.obj": "building shells with real-world metre footprints on flat highest-contact pads",
                    "ce_roads.shp": "Terrain-sampled two-point road features, maximum 10m planar length; id retains planning road identity, part_idx identifies its exported parts. Preserve intermediate graph nodes on import; CityEngine contact remains unverified.",
                    "geoplanner_roads.cga": "package road entry rule; delegates detailed street construction to ESRI Street_Modern_Standard.cga",
                    "ce_shapes_v3.json": "direct CityEngine [X,Y,Z] shape input for lots, buildings, and ground; avoids SHP axis conversion",
                    "ce_lots.shp": "2D parcels for manual import and terrain alignment",
                    "ce_buildings.shp": "2D buildings for manual import and terrain alignment",
                    "ce_ground.shp": "2D ground surfaces for manual import and terrain alignment",
                    "ce_zones.shp": "2D planning-zone audit shapes; do not render in the final scene",
                    "geoplanner_buildings.cga": "dispatcher to ESRI Building_From_Footprint.cga by zone_type",
                    "geoplanner_lots.cga": "parcel surfaces with ESRI Plant_Distributor for green parcels",
                    "geoplanner_ground.cga": "green-space/water surface rule with ESRI Plant_Distributor",
                    "ce_coordinate_anchors.obj": "small labeled markers for checking web-to-CityEngine orientation",
                },
                "counts": {
                    "roads": len(geometry.roads),
                    "lots": len(geometry.lots),
                    "buildings": len(buildings),
                },
                "validation": validation,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def prepare_cityengine_project(project_dir: Path) -> None:
    """Create a fresh CityEngine project shell without touching an existing one."""
    project_dir = Path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=False)
    for name in CITYENGINE_PROJECT_DIRECTORIES:
        (project_dir / name).mkdir()
    project_name = project_dir.name
    (project_dir / ".project").write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<projectDescription>
	<name>{project_name}</name>
	<comment>GeoPlanner generated CityEngine project</comment>
	<projects>
	</projects>
	<buildSpec>
		<buildCommand>
			<name>org.python.pydev.PyDevBuilder</name>
			<arguments>
			</arguments>
		</buildCommand>
	</buildSpec>
	<natures>
		<nature>com.procedural.cityengine</nature>
		<nature>org.python.pydev.pythonNature</nature>
	</natures>
</projectDescription>
""",
        encoding="utf-8",
    )
    (project_dir / ".pydevproject").write_text(
        """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<?eclipse-pydev version="1.0"?><pydev_project>
    <pydev_property name="org.python.pydev.PYTHON_PROJECT_VERSION">jython interpreter</pydev_property>
    <pydev_property name="org.python.pydev.PYTHON_PROJECT_INTERPRETER">jython 2.7</pydev_property>
    <pydev_pathproperty name="org.python.pydev.PROJECT_SOURCE_PATH">
        <path>/${PROJECT_DIR_NAME}/scripts</path>
    </pydev_pathproperty>
</pydev_project>
""",
        encoding="utf-8",
    )
    (project_dir / ".version.txt").write_text("2025.1\n", encoding="ascii")


def _write_cityengine_import_script(path: Path, terrain: TilkiTerrain) -> None:
    """Write a one-run CityEngine script with the fixed local-world contract."""
    relief = float(terrain.relief_m)
    path.write_text(
        f'''# GeoPlanner CityEngine v3 importer.
# Run this file inside CityEngine after copying this folder to the project data folder.
# It creates the Terrain layer with the generated values, imports the v3 layers,
# assigns the bundled CGA rules, and generates the imported shape layers.
from __future__ import print_function

import os
import sys
import csv
import json

if sys.platform.startswith("java"):
    from scripting import *
else:
    from cityengine import *

ce = CE()

WORLD_WIDTH = 1000.0
WORLD_DEPTH = 1000.0
TERRAIN_MIN_HEIGHT = 0.0
TERRAIN_MAX_HEIGHT = {relief:.6f}
ROAD_SURFACE_OFFSET_M = {ROAD_SURFACE_OFFSET_M:.2f}
LOT_SURFACE_OFFSET_M = {PLOT_SURFACE_OFFSET_M:.2f}
GROUND_SURFACE_OFFSET_M = {GROUND_SURFACE_OFFSET_M:.2f}
BUILDING_BASE_OFFSET_M = {BUILDING_BASE_OFFSET_M:.2f}
TERRAIN_NAME = "GeoPlanner Terrain"
# All generated layers use a centered local metre coordinate system.
SCENE_COORD_SYSTEM = "No_Projection:Meter"
GENERATED_LAYER_PREFIXES = (
    "GeoPlanner Terrain",
    "ce_roads",
    "ce_lots",
    "ce_buildings",
    "ce_ground",
    "ce_zones",
)


def _script_directory():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        return ce.toFSPath("data")


SCRIPT_DIR = _script_directory()
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
if not os.path.exists(DATA_DIR):
    DATA_DIR = SCRIPT_DIR
MAPS_DIR = os.path.join(PROJECT_DIR, "maps")
if not os.path.exists(MAPS_DIR):
    MAPS_DIR = os.path.join(DATA_DIR, "maps")
MAPS_RESOURCE_DIR = os.path.relpath(MAPS_DIR, PROJECT_DIR).replace(os.sep, "/")


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, (str, bytes)):
        return [value]
    try:
        return list(value)
    except TypeError:
        return [value]


def _objects(layers, predicate):
    result = []
    for layer in _as_list(layers):
        result.extend(ce.getObjectsFrom(layer, predicate))
    return result


def _delete_previous_generated_layers():
    # `ce.scene` is the scripting API's scene object property, not a callable.
    # Calling it aborts the importer before the Terrain layer is created.
    deleted = []
    for layer in ce.getObjectsFrom(ce.scene, ce.isLayer):
        try:
            name = str(ce.getName(layer))
            if any(
                name == prefix or name.startswith(prefix + "_")
                for prefix in GENERATED_LAYER_PREFIXES
            ):
                ce.delete(layer)
                deleted.append(name)
        except Exception:
            pass
    print("GeoPlanner: removed %d generated layers: %s" % (len(deleted), deleted))


def _make_terrain():
    # useGeoRef=False is intentional: this is a local 1000m world, not WGS84.
    terrain = ce.addAttributeLayer(
        TERRAIN_NAME,
        MAPS_RESOURCE_DIR + "/ce_terrain_texture.png",
        MAPS_RESOURCE_DIR + "/ce_terrain_heightmap.png",
        False,
    )
    # Keep the Terrain footprint aligned with the OBJ and direct shape layers.
    ce.setAttributeLayerExtents(
        terrain,
        [-WORLD_WIDTH / 2.0, -WORLD_DEPTH / 2.0, WORLD_WIDTH, WORLD_DEPTH],
    )
    ce.setTerrainMinHeight(terrain, TERRAIN_MIN_HEIGHT)
    ce.setTerrainMaxHeight(terrain, TERRAIN_MAX_HEIGHT)
    # CityEngine requires an explicit elevation attribute expression. The
    # attached heightmap supplies brightness; the RGB texture remains visual.
    ce.setLayerAttributes(
        terrain,
        "attr elevation = map_01(brightness, 0.0, %.6f)" % TERRAIN_MAX_HEIGHT,
    )
    print(
        "GeoPlanner: Terrain layer %s; expected extents "
        "[%.1f, %.1f, %.1f, %.1f]; elevation %.1f..%.1f"
        % (
            TERRAIN_NAME,
            -WORLD_WIDTH / 2.0,
            -WORLD_DEPTH / 2.0,
            WORLD_WIDTH,
            WORLD_DEPTH,
            TERRAIN_MIN_HEIGHT,
            TERRAIN_MAX_HEIGHT,
        )
    )
    return terrain


def _set_local_scene_coordinate_system():
    # Match the scene to the SHP sidecars exactly. Replacing this with
    # No_Projection:Meter makes CityEngine reproject the local coordinates.
    try:
        ce.setSceneCoordSystem(SCENE_COORD_SYSTEM)
    except Exception as error:
        raise RuntimeError("GeoPlanner: could not set CityEngine scene to local metres: %s" % error)


def _import(filename):
    filesystem_path = os.path.join(DATA_DIR, filename)
    try:
        settings = SHPImportSettings()
        settings.setFile(filesystem_path)
        return _as_list(ce.importFile(filesystem_path, settings, False))
    except Exception as error:
        print("GeoPlanner: import failed for %s: %s" % (filename, error))
        return []


def _create_roads_from_csv(terrain):
    # Build the graph through the scripting API. Importing the PolylineZ SHP
    # makes CityEngine open the interactive Cleanup Graph wizard.
    csv_path = os.path.join(DATA_DIR, "roads_v3.csv")
    graph_layer = ce.addGraphLayer("ce_roads")
    segments = []
    with open(csv_path, "r") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            # Use the same centered coordinates as ce_shapes_v3.json and OBJ.
            # The old code mixed SHP's legacy X field with OBJ's Z field,
            # shifting every imported road by 500m in X.
            x1 = float(row["obj_start_x"])
            z1 = float(row["obj_start_z"])
            x2 = float(row["obj_end_x"])
            z2 = float(row["obj_end_z"])
            y1 = float(ce.sampleFloatLayerAttribute(terrain, "elevation", x1, z1))
            y2 = float(ce.sampleFloatLayerAttribute(terrain, "elevation", x2, z2))
            created = ce.createGraphSegments(
                graph_layer,
                [x1, y1 + ROAD_SURFACE_OFFSET_M, z1, x2, y2 + ROAD_SURFACE_OFFSET_M, z2],
            )
            for segment in _as_list(created):
                try:
                    ce.setAttribute(segment, "id", row["id"])
                    ce.setAttribute(segment, "road_type", row["road_type"])
                    ce.setAttribute(segment, "source", row["source"])
                    ce.setAttribute(segment, "width_m", float(row["width_m"]))
                    ce.setAttribute(segment, "purpose", row.get("purpose", ""))
                except Exception:
                    pass
                segments.append(segment)
    return [graph_layer], segments


def _create_shapes_from_shp(terrain):
    # Use the same SHP importer as the successful manual workflow. The SHP
    # polygons are 2D by design; the explicit projection below supplies their
    # Y coordinate from the generated Terrain before CGA generation.
    created = {{}}
    for layer_name in ("ce_lots", "ce_buildings", "ce_ground"):
        imported = _import(layer_name + ".shp")
        if not imported:
            raise RuntimeError("GeoPlanner: no shapes imported from %s.shp" % layer_name)
        created[layer_name] = (imported[0], _objects(imported, ce.isShape))
    return created


def _assign_rule(layers, rule_file, start_rule):
    shapes = _objects(layers, ce.isShape)
    if not shapes:
        return shapes
    try:
        ce.setRuleFile(shapes, "data/" + rule_file, True)
        ce.setStartRule(shapes, start_rule)
    except Exception as error:
        print("GeoPlanner: could not assign %s to imported shapes: %s" % (rule_file, error))
        return []
    return shapes


def _assign_and_generate(layers, rule_file, start_rule, label):
    shapes = _objects(layers, ce.isShape)
    if not shapes:
        print("GeoPlanner: %s imported but contains no polygon shapes." % label)
        return []
    try:
        ce.setRuleFile(shapes, "data/" + rule_file, True)
        ce.setStartRule(shapes, start_rule)
        ce.generateModels(shapes)
        print(
            "GeoPlanner: %s imported, assigned %s, and generated %d shapes."
            % (label, rule_file, len(shapes))
        )
    except Exception as error:
        print("GeoPlanner: %s stage failed: %s" % (label, error))
        return []
    return shapes


def _hide_layers(layers, label):
    layer_list = _as_list(layers)
    for layer in layer_list:
        try:
            layer.setVisibility(False)
        except Exception as error:
            print("GeoPlanner: could not hide %s: %s" % (label, error))
            return
    if layer_list:
        print("GeoPlanner: hid %s after generation." % label)


def _align_shapes(layers, terrain, offset_m):
    # Polygon SHP layers are intentionally 2D. Project every footprint
    # vertex onto the same Terrain used by the road graph.
    try:
        settings = AlignShapesSettings()
        settings.setHeightmapLayer(terrain)
        settings.setAlignFunction(AlignShapesSettings.PROJECT_ALL)
        settings.setOffset(offset_m)
        ce.alignShapes(layers, settings)
    except Exception as error:
        print("GeoPlanner: shape alignment skipped; keeping flat imported shapes:", error)


ROAD_WIDTHS_M = {{
    "primary": 14.0,
    "secondary": 9.0,
    "local": 6.0,
}}


def _attribute(object_id, name, fallback=None):
    try:
        value = ce.getAttribute(object_id, name)
    except Exception:
        return fallback
    return fallback if value is None else value


def _road_width(segment):
    road_type = str(_attribute(segment, "road_type", "") or "").strip().lower()
    value = _attribute(segment, "width_m", None)
    if value is None:
        value = _attribute(segment, "width", None)
    try:
        width = float(value)
    except (TypeError, ValueError):
        width = ROAD_WIDTHS_M.get(road_type, ROAD_WIDTHS_M["local"])
    return max(3.5, min(30.0, width))


def _set_road_widths(segments):
    # createGraphSegments without a StreetConfiguration creates no lanes.
    # Total width is the sum of actual lane widths, not a custom attribute.
    updated = 0
    for segment in segments:
        width = _road_width(segment)
        lanes = _as_list(ce.getObjectsFrom(segment, ce.isLane))
        if not lanes:
            ce.addLane(segment, 0, width / 2.0, CE.ROADBED)
            ce.addLane(segment, 1, width / 2.0, CE.ROADBED)
        else:
            segment.setTotalWidth(str(width))
        updated += 1
    print("GeoPlanner: assigned widths to %d road graph segments." % updated)


def _align_graph(layers, terrain):
    settings = AlignGraphSettings()
    settings.setHeightmapLayer(terrain)
    settings.setAlignFunction(AlignGraphSettings.PROJECT_ALL)
    settings.setOffset(ROAD_SURFACE_OFFSET_M)
    ce.alignGraph(layers, settings)


def main():
    if not os.path.exists(os.path.join(MAPS_DIR, "ce_terrain_heightmap.png")):
        raise IOError("Missing maps/ce_terrain_heightmap.png next to the data folder")
    if not os.path.exists(os.path.join(MAPS_DIR, "ce_terrain_texture.png")):
        raise IOError("Missing maps/ce_terrain_texture.png next to the data folder")

    _delete_previous_generated_layers()
    try:
        ce.refreshWorkspace()
    except Exception:
        pass
    _set_local_scene_coordinate_system()
    terrain = _make_terrain()

    try:
        road_layers, road_segments = _create_roads_from_csv(terrain)
        if road_segments:
            _set_road_widths(road_segments)
            _align_graph(road_layers, terrain)
            road_lanes = _objects(road_segments, ce.isLane)
            ce.setRuleFile(road_lanes, "data/geoplanner_roads.cga", True)
            ce.setStartRule(road_lanes, "Street")
            ce.generateModels(road_lanes)
        else:
            print("GeoPlanner: roads_v3.csv did not produce graph segments.")
    except Exception as error:
        print("GeoPlanner: road stage failed; continuing with the remaining layers: %s" % error)

    try:
        shape_layers = _create_shapes_from_shp(terrain)
        lot_layer, lot_shapes = shape_layers["ce_lots"]
        _align_shapes([lot_layer], terrain, LOT_SURFACE_OFFSET_M)
        _assign_and_generate([lot_layer], "geoplanner_lots.cga", "Lot", "lots")
        _hide_layers([lot_layer], "lots")
    except Exception as error:
        print("GeoPlanner: lot stage failed; continuing with the remaining layers: %s" % error)

    try:
        building_layer, building_shapes = shape_layers["ce_buildings"]
        if building_shapes:
            _align_shapes([building_layer], terrain, BUILDING_BASE_OFFSET_M)
            ce.setRuleFile(building_shapes, "data/geoplanner_buildings.cga", True)
            ce.setStartRule(building_shapes, "Building")
            ce.generateModels(building_shapes)
            print(
                "GeoPlanner: buildings imported, assigned "
                "geoplanner_buildings.cga, and generated %d shapes."
                % len(building_shapes)
            )
        else:
            print("GeoPlanner: buildings imported but contains no polygon shapes.")
    except Exception as error:
        print("GeoPlanner: building stage failed; continuing with ground: %s" % error)

    try:
        ground_layer, ground_shapes = shape_layers["ce_ground"]
        _align_shapes([ground_layer], terrain, GROUND_SURFACE_OFFSET_M)
        _assign_and_generate(
            [ground_layer],
            "geoplanner_ground.cga",
            "Ground",
            "ground",
        )
    except Exception as error:
        print("GeoPlanner: ground stage failed: %s" % error)

    print(
        "GeoPlanner CityEngine import complete: %.0fm x %.0fm, centered at 0,0, "
        "terrain extents [-%.0f,-%.0f,%.0f,%.0f], elevation 0-%.0fm"
        % (
            WORLD_WIDTH,
            WORLD_DEPTH,
            WORLD_WIDTH / 2.0,
            WORLD_DEPTH / 2.0,
            WORLD_WIDTH,
            WORLD_DEPTH,
            TERRAIN_MAX_HEIGHT,
        )
    )


main()
''',
        encoding="ascii",
    )


def _write_guide(
    path: Path,
    terrain: TilkiTerrain,
    geometry: GeometryResult,
    buildings: tuple[BuildingFeature, ...],
) -> None:
    path.write_text(
        f"""# CityEngine handoff v3
This folder is the generated project's `data` folder. Its sibling `maps` folder contains the CityEngine Terrain heightmap and its matching color texture. Import these assets manually. Automatic import script generation is suspended; no `CITYENGINE_IMPORT.py` is included. `ce_shapes_v3.json` remains a coordinate/audit record.

## Import contract

The source map uses `u` from left to right and `v` from top to bottom. OBJ and SHP use the following explicit conversions:

`CityEngine X = (u - 0.5) * 1000m`
`CityEngine Y = terrain elevation in metres`
`CityEngine Z = (0.5 - v) * 1000m`

The SHP files use 2D shapefile XY ground-plane coordinates:

`SHP X = (u - 0.5) * 1000m`
`SHP Y = (0.5 - v) * 1000m`
`SHP has no elevation coordinate; the Terrain layer supplies elevation`

The OBJ files are already Y-up, share one world origin, and are already draped. The web center maps to CityEngine (0, Y, 0), and the 1000m canvas spans -500..500. `ce_scene.obj` is a static terrain/layout preview only: it does not execute CGA and does not contain ESRI high-detail models. Use it for orientation checks, or import the individual low-poly layer OBJ files when separate fallback visibility is needed. Do not use any OBJ as the final high-detail render. Use `maps/ce_terrain_heightmap.png` as the Terrain layer; the direct CityEngine shapes use this same centered canvas. The heightmap controls elevation; the colour texture is visual only.

## High-detail import

1. This folder is already a CityEngine project. Do not use `File > New Project` on the `interactive_*` folder. Use `File > Import > Existing Projects into Workspace`, select `graduation\\output` as the root directory, and import the generated `interactive_*` project without copying it. If it is already in the workspace, select Navigator and press `F5` (`File > Refresh Workspace`).
2. Keep exactly one copy of each terrain image and the heightmap's `.pgw` world file; do not browse to an older root-level `ce_terrain_texture.png`.
3. Import `maps/ce_terrain_heightmap.png` as a Terrain layer. Set its texture to `maps/ce_terrain_texture.png`, dimensions to `1000m x 1000m`, bottom-left location to `-500, -500`, and elevation range to `0–{terrain.relief_m:g}m`. Do not run an import script from an older package.
4. The generated building footprints are real-world metre dimensions: housing is capped around `22m x 18m`, mixed-use around `30m x 24m`, and larger public/industrial forms use their corresponding metre caps. `ce_buildings.shp`, `ce_lots.shp`, and `ce_ground.shp` are 2D layers; align them manually to the Terrain before generation.
5. Roads: import `ce_roads.shp` as a graph with a Street Configuration containing roadbed lanes, or add roadbed lanes manually. Set Total width from `width_m` (primary 14m, secondary 9m, local 6m). The exported road Z values already include the `+0.15m` road clearance, so use `Graph > Align Graph to Terrain` with Project All and Offset = 0m; adding another 0.15m would double the clearance. `Shapes > Align Shapes to Terrain` is not the graph alignment command. Assign `geoplanner_roads.cga` to the roadbed lanes, start rule `Street`, and generate. A graph segment without lanes has zero total width. The package rule delegates street construction to `/ESRI.lib/rules/Streets/Street_Modern_Standard.cga`.
6. Buildings: import `ce_buildings.shp` as shapes, align them to the Terrain with `Project All` and `Offset = 0.25m`, assign `geoplanner_buildings.cga`, start rule `Building`, and generate. The 2D geometry carries real-world XY ground coordinates; the dispatcher sends each `zone_type` to ESRI `Building_From_Footprint.cga`.
7. Manual fallback for parcels: import `ce_lots.shp` as shapes only when parcel surfaces are needed for inspection. Align with `Project All` and `Offset = 0.08m`. Do not generate it together with the detailed building layer unless the Terrain and building layers are hidden; its full lot surfaces otherwise overlap the Terrain and building footprints. Use `ce_ground.shp` with `geoplanner_ground.cga` only when a separate green-space/water layer is needed; align it with `Project All` and `Offset = 0.08m`.
8. Keep `ce_zones.shp` hidden; it is an audit layer only. Keep all low-poly OBJ layers hidden after orientation checks.
9. Keep `coordinate_manifest.json` open while checking the scene. The expected terrain footprint is `1000m x 1000m`; the expected vertical axis is `Y`.
10. Import `ce_coordinate_anchors.obj` temporarily if you need to verify orientation. Its groups and `coordinate_anchors.csv` identify the four web corners and center.

## What is guaranteed by the exporter

### Terrain contact and manual presentation adjustments

- Road SHP features are split into two-point parts of at most 10m along the original route. Each endpoint receives sampled elevation; planning routes and widths are unchanged. `id` identifies the original road and `part_idx` its exported part.
- During graph import, preserve intermediate nodes: do not simplify or merge short segments back into long roads. Apply roadbed lanes and Align Graph to Terrain to these segments. The resulting CityEngine topology still requires manual inspection; SHP subdivision alone is not proof of successful graph alignment.
- Shorter segments reduce long spans across depressions but do not guarantee contact across the full road width. Offsets are starting clearances, not a no-intersection guarantee.
- Preserve the source terrain and work on a separate scene copy. Only after correcting long road spans, optionally use local terrain-to-shape alignment for remaining small road/building contact errors. Limit the affected area and height change; do not fill an entire depression to meet an elevated road.
- Record affected objects, alignment settings and before/after views. Identify this as manual presentation post-processing, not automatic planner output. No local terrain adaptation is performed by this exporter.
- Suggested report wording: "The original TILKI input was retained. Road export was subdivided for terrain alignment. Any local terrain adaptation performed in CityEngine was manual presentation post-processing; residual contact errors remain a limitation."

- The terrain heightmap and direct CityEngine shapes use the centered source-map planar orientation `X = (u-0.5)*1000`, `Z = (0.5-v)*1000`; the 1000m canvas spans -500..500.
- `ce_roads.shp` is a PolylineZ fallback, while `ce_lots.shp`, `ce_buildings.shp`, `ce_ground.shp`, and `ce_zones.shp` are 2D polygon exports in a 1000m local world. All ground-plane coordinates are real metres; the Terrain layer is authoritative for elevation.
- The deterministic exporter checks road/lot/building containment before writing the package.
- The ESRI CGA rules provide detailed building facades, roofs, street dressing, and vegetation; CityEngine must still perform the final generation.
- Manual terrain alignment uses `Graph > Align Graph to Terrain` for roads with offset `0m` because the exported road Z already contains `0.15m` clearance, and `Shapes > Align Shapes to Terrain` for polygons with offsets `lot/ground=0.08m`, `building=0.25m`. Choose Project All in both dialogs.

Counts: {len(geometry.roads)} roads, {len(geometry.lots)} lots, {len(buildings)} buildings.

The exact TILKI flattening curve for the July export is still unresolved, so the package uses the documented provisional `100m` relief convention consistently for the terrain reference.
""",
        encoding="utf-8",
    )


def write_cityengine_handoff_v3(
    output_dir: Path,
    terrain: TilkiTerrain,
    geometry: GeometryResult,
) -> dict:
    if abs(geometry.scene_extent_m - SCENE_EXTENT_M) > 1e-6:
        raise ValueError("CityEngine handoff v3 requires the confirmed 1000m TILKI world")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to modify an existing CityEngine package: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    # CityEngine resolves terrain image resources from the project-level maps
    # folder. The v3 package itself is copied into data, so place the only
    # terrain-image copy beside it instead of creating basename duplicates.
    maps_dir = (
        output_dir.parent / CITYENGINE_MAP_DIR
        if output_dir.name in {"cityengine_data", "data"}
        else output_dir / CITYENGINE_MAP_DIR
    )
    if maps_dir.exists() and any(maps_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to modify an existing CityEngine maps directory: {maps_dir}"
        )
    maps_dir.mkdir(parents=True, exist_ok=True)
    _write_mtl(output_dir / MATERIAL_LIBRARY)
    _write_heightmap(maps_dir / "ce_terrain_heightmap.png", terrain)
    _write_terrain_texture(maps_dir / "ce_terrain_texture.png", terrain)
    # The PNG dimensions are the sample count (101 x 101), not the CityEngine
    # world size.  World files make the manual Terrain importer derive the
    # same 1000m local canvas used by the OBJ/SHP handoff.
    _write_world_file(
        maps_dir / "ce_terrain_heightmap.pgw",
        terrain.width,
        terrain.height,
        SCENE_EXTENT_M,
    )
    _write_world_file(
        maps_dir / "ce_terrain_texture.pgw",
        terrain.width,
        terrain.height,
        SCENE_EXTENT_M,
    )
    _write_heightmap_manifest(output_dir / "ce_terrain_heightmap.json", terrain)
    _write_terrain(output_dir / "ce_terrain.obj", terrain)
    _write_roads(output_dir / "ce_roads.obj", terrain, geometry)
    _write_plots(output_dir / "ce_plots.obj", terrain, geometry)
    buildings = _write_buildings(output_dir / "ce_buildings.obj", terrain, geometry)
    _write_coordinate_anchors(
        output_dir / "ce_coordinate_anchors.obj",
        output_dir / "coordinate_anchors.csv",
        terrain,
    )
    validation = _surface_validation(geometry, buildings)
    ground = build_ground_features(geometry)
    # Keep polygon SHP layers 2D. CityEngine's PolygonZ import has a
    # different third-axis interpretation from createGraphSegments; the
    # common Terrain layer is the only source of elevation.
    write_shapefiles(
        output_dir,
        geometry,
        buildings,
        ground,
        mirror_x=SHP_MIRROR_X,
        terrain=terrain,
        mirror_y=SHP_MIRROR_Y,
        write_prj=True,
        shape_elevation=False,
    )
    write_building_cga(output_dir / "geoplanner_buildings.cga")
    write_road_cga(output_dir / "geoplanner_roads.cga")
    write_ground_cga(output_dir / "geoplanner_ground.cga")
    write_lots_cga(output_dir / "geoplanner_lots.cga")
    _write_csvs(
        output_dir,
        terrain,
        geometry,
        buildings,
        mirror_x=SHP_MIRROR_X,
        mirror_y=SHP_MIRROR_Y,
    )
    _write_cityengine_shapes_json(
        output_dir / "ce_shapes_v3.json",
        terrain,
        geometry,
        buildings,
        ground,
    )
    _merge_obj_files(
        output_dir,
        ("ce_terrain.obj", "ce_roads.obj", "ce_plots.obj", "ce_buildings.obj"),
        output_dir / "ce_scene.obj",
    )
    _write_manifest(output_dir / "coordinate_manifest.json", terrain, geometry, buildings, validation)
    # Automatic importer generation is suspended; retain its template for later.
    _write_guide(output_dir / "CITYENGINE_V3_IMPORT.md", terrain, geometry, buildings)
    generated_at_utc = _utc_timestamp()
    (output_dir / "HANDOFF_V3_STATUS.json").write_text(
        json.dumps(
            {
                "artifact_role": "cityengine_handoff_v3",
                "handoff_version": "v3",
                "generated_at_utc": generated_at_utc,
                "artifact_status": "candidate",
                "human_review_status": "pending",
                "cityengine_import_verified": False,
                "cityengine_generation_verified": False,
                "validation": validation,
                "coordinate_anchor_files": ["ce_coordinate_anchors.obj", "coordinate_anchors.csv"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"output_dir": str(output_dir), "buildings": len(buildings), "validation": validation}
