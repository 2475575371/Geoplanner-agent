from __future__ import annotations

import csv
import binascii
import json
import math
import struct
import shutil
import zlib
from dataclasses import dataclass
from html import escape
from pathlib import Path

import shapefile
from shapely.geometry import Point as ShapePoint
from shapely.geometry import Polygon, mapping
from shapely.geometry.polygon import orient

from .geometry import GeometryResult, LotFeature, RoadFeature, ZoneFeature
from .schemas import Point2D
from .tilki import TilkiTerrain


# A local coordinate system carries the metre values without geographic
# reprojection. A WGS84/Mercator .prj makes CityEngine move this local world.
LOCAL_METER_PRJ = """LOCAL_CS["GeoPlanner_Local_Meters",
    LOCAL_DATUM["GeoPlanner_Local_Datum",1000],
    UNIT["metre",1]]"""

ZONE_COLORS = {
    "housing": "#d99532",
    "mixed_use": "#cf4b58",
    "market": "#e6b43e",
    "public": "#4c7fc7",
    "industrial": "#767b82",
    "green_space": "#429867",
    "water": "#25649a",
}
TERRAIN_COLORS = {
    1: "#315f9b",
    2: "#5b85bd",
    3: "#d8cd8a",
    4: "#8db66b",
    5: "#668f51",
    6: "#817a74",
    7: "#625d59",
    8: "#e7e9e8",
}
# RGB values used by the CityEngine OBJ material library. The generated
# terrain texture uses the same palette so the Terrain layer matches the OBJ
# preview instead of falling back to CityEngine's gray default.
TERRAIN_TEXTURE_COLORS = {
    1: (31, 77, 158),
    2: (51, 110, 199),
    3: (184, 194, 87),
    4: (84, 153, 20),
    5: (61, 107, 20),
    6: (92, 64, 56),
    7: (69, 54, 48),
    8: (230, 232, 224),
}

# Positive clearances keep imported CityEngine geometry above the terrain
# surface even when the raster importer interpolates between samples.
SHP_ROAD_OFFSET_M = 0.15
SHP_PLOT_OFFSET_M = 0.08
SHP_BUILDING_OFFSET_M = 0.25


@dataclass(frozen=True)
class BuildingFeature:
    id: str
    lot_id: str
    zone_id: str
    zone_type: str
    floors: int
    height_m: float
    building_type: str
    planned_buildings: int
    visual_footprints: int
    footprint_index: int
    polygon: Polygon


@dataclass(frozen=True)
class GroundFeature:
    id: str
    zone_type: str
    source: str
    polygon: Polygon


def _building_setback_m(lot: LotFeature) -> float:
    return 4.0 if lot.zone_type == "mixed_use" else 3.0


def _target_footprint_count(lot: LotFeature, buildable_area_m2: float) -> int:
    if lot.zone_type == "housing":
        if buildable_area_m2 >= 3_000:
            return 8
        if buildable_area_m2 >= 1_400:
            return 6
        return 2
    if lot.zone_type == "mixed_use":
        return 4 if buildable_area_m2 >= 1_600 else 2
    return 1


def _basis_for(polygon: Polygon) -> tuple[float, float, float, float, float, float]:
    rectangle = polygon.minimum_rotated_rectangle
    points = list(rectangle.exterior.coords)[:-1]
    edges = [
        (points[(index + 1) % len(points)][0] - point[0], points[(index + 1) % len(points)][1] - point[1])
        for index, point in enumerate(points)
    ]
    dx, dy = max(edges, key=lambda edge: edge[0] * edge[0] + edge[1] * edge[1])
    length = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / length, dy / length
    vx, vy = -uy, ux
    projected = [
        (x * ux + y * uy, x * vx + y * vy)
        for x, y in list(rectangle.exterior.coords)[:-1]
    ]
    u_values = [value[0] for value in projected]
    v_values = [value[1] for value in projected]
    return min(u_values), max(u_values), min(v_values), max(v_values), ux, uy


def _oriented_rectangle(
    center_u: float,
    center_v: float,
    size_u: float,
    size_v: float,
    ux: float,
    uy: float,
) -> Polygon:
    vx, vy = -uy, ux
    corners = []
    for offset_u, offset_v in (
        (-size_u / 2, -size_v / 2),
        (size_u / 2, -size_v / 2),
        (size_u / 2, size_v / 2),
        (-size_u / 2, size_v / 2),
    ):
        corners.append(
            (
                (center_u + offset_u) * ux + (center_v + offset_v) * vx,
                (center_u + offset_u) * uy + (center_v + offset_v) * vy,
            )
        )
    return Polygon(corners)


def _grid_options(target: int, aspect_ratio: float, zone_type: str) -> list[tuple[int, int]]:
    lower = max(1, target - 2) if zone_type == "housing" else target
    upper = target + 2 if zone_type in {"housing", "mixed_use"} else target
    options = []
    for count in range(lower, upper + 1):
        for rows in range(1, count + 1):
            if count % rows:
                continue
            columns = count // rows
            if columns < rows:
                continue
            cell_ratio = aspect_ratio * rows / columns
            score = abs(cell_ratio - 1.3) + abs(target - count) * 0.12
            options.append((score, columns, rows))
    return [(columns, rows) for _score, columns, rows in sorted(options)]


def _footprint_cap_m(zone_type: str) -> tuple[float, float]:
    if zone_type == "housing":
        return 22.0, 18.0
    if zone_type == "mixed_use":
        return 30.0, 24.0
    if zone_type == "public":
        return 34.0, 28.0
    if zone_type == "market":
        return 28.0, 22.0
    if zone_type == "industrial":
        return 42.0, 30.0
    return 24.0, 20.0


def _footprints_for_lot(lot: LotFeature, scene_extent_m: float) -> list[Polygon]:
    if not lot.buildable:
        return []
    setback = _building_setback_m(lot) / scene_extent_m
    buildable = lot.polygon.buffer(-setback, join_style=2)
    if not isinstance(buildable, Polygon) or buildable.is_empty:
        return []
    area_m2 = buildable.area * scene_extent_m * scene_extent_m
    target = _target_footprint_count(lot, area_m2)
    min_u, max_u, min_v, max_v, ux, uy = _basis_for(buildable)
    width, depth = max_u - min_u, max_v - min_v
    if width <= 0 or depth <= 0:
        return []
    max_u_m, max_v_m = _footprint_cap_m(lot.zone_type)
    candidates: list[tuple[float, list[Polygon]]] = []
    for columns, rows in _grid_options(target, width / depth, lot.zone_type):
        cell_u, cell_v = width / columns, depth / rows
        gap = min(8.0 / scene_extent_m, cell_u * 0.25, cell_v * 0.25)
        size_u = min(cell_u - gap, max_u_m / scene_extent_m)
        size_v = min(cell_v - gap, max_v_m / scene_extent_m)
        if min(size_u, size_v) * scene_extent_m < 8.0:
            continue
        footprints = []
        for row in range(rows):
            for column in range(columns):
                rectangle = _oriented_rectangle(
                    min_u + (column + 0.5) * cell_u,
                    min_v + (row + 0.5) * cell_v,
                    size_u,
                    size_v,
                    ux,
                    uy,
                )
                if buildable.covers(rectangle):
                    footprints.append(rectangle)
        minimum = max(2, target - 2) if lot.zone_type == "housing" else (2 if lot.zone_type == "mixed_use" else 1)
        if len(footprints) >= minimum:
            score = abs(target - len(footprints)) + max(size_u, size_v) * scene_extent_m / 100
            candidates.append((score, footprints))
    if candidates:
        return min(candidates, key=lambda item: item[0])[1]
    point = buildable.representative_point()
    safe_radius = point.distance(buildable.boundary)
    max_u_m, max_v_m = _footprint_cap_m(lot.zone_type)
    side = min(safe_radius * 2 ** 0.5, min(max_u_m, max_v_m) / scene_extent_m)
    if side * scene_extent_m < 8.0:
        return []
    center_u = point.x * ux + point.y * uy
    center_v = point.x * -uy + point.y * ux
    rectangle = _oriented_rectangle(center_u, center_v, side, side, ux, uy)
    return [rectangle] if buildable.covers(rectangle) else []


def build_building_features(geometry: GeometryResult) -> tuple[BuildingFeature, ...]:
    buildings: list[BuildingFeature] = []
    for lot in geometry.lots:
        footprints = _footprints_for_lot(lot, geometry.scene_extent_m)
        for index, polygon in enumerate(footprints, 1):
            buildings.append(
                BuildingFeature(
                    id=f"bldg_{len(buildings) + 1:03d}",
                    lot_id=lot.id,
                    zone_id=lot.zone_id,
                    zone_type=lot.zone_type,
                    floors=lot.floors,
                    height_m=lot.height_m,
                    building_type=lot.building_type,
                    planned_buildings=lot.planned_buildings,
                    visual_footprints=len(footprints),
                    footprint_index=index,
                    polygon=polygon,
                )
            )
    return tuple(buildings)


def build_ground_features(geometry: GeometryResult) -> tuple[GroundFeature, ...]:
    return tuple(
        GroundFeature(
            id=lot.id,
            zone_type=lot.zone_type,
            source=lot.zone_source,
            polygon=lot.polygon,
        )
        for lot in geometry.lots
        if lot.zone_type in {"green_space", "water"}
    )


def _meters(coordinates, scene_extent_m: float, mirror_x: bool = False):
    if coordinates and isinstance(coordinates[0], (float, int)):
        x = 1.0 - coordinates[0] if mirror_x else coordinates[0]
        x_m = (x - 0.5) * scene_extent_m
        return [x_m, (0.5 - coordinates[1]) * scene_extent_m]
    return [_meters(value, scene_extent_m, mirror_x) for value in coordinates]


def _terrain_height_m(terrain: TilkiTerrain, x: float, y: float) -> float:
    """Sample the same piecewise-linear surface used by the CityEngine OBJ."""
    x = min(1.0, max(0.0, float(x)))
    y = min(1.0, max(0.0, float(y)))
    gx = x * (terrain.width - 1)
    gy = y * (terrain.height - 1)
    x0 = min(terrain.width - 2, max(0, int(gx)))
    y0 = min(terrain.height - 2, max(0, int(gy)))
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


def _max_terrain_height_m(terrain: TilkiTerrain, polygon: Polygon) -> float:
    """Return the highest sampled terrain value covered by a footprint."""
    polygon = polygon.buffer(0)
    if polygon.is_empty:
        return 0.0
    min_x, min_y, max_x, max_y = polygon.bounds
    x_start = max(0, int(min_x * (terrain.width - 1)) - 1)
    x_end = min(terrain.width - 1, int(max_x * (terrain.width - 1)) + 1)
    y_start = max(0, int(min_y * (terrain.height - 1)) - 1)
    y_end = min(terrain.height - 1, int(max_y * (terrain.height - 1)) + 1)
    heights = []
    for row in range(y_start, y_end + 1):
        for column in range(x_start, x_end + 1):
            point = ShapePoint(
                column / max(1, terrain.width - 1),
                row / max(1, terrain.height - 1),
            )
            if polygon.covers(point):
                heights.append(_terrain_height_m(terrain, point.x, point.y))
    heights.extend(
        _terrain_height_m(terrain, float(x), float(y))
        for x, y in polygon.exterior.coords
    )
    if not heights:
        point = polygon.representative_point()
        return _terrain_height_m(terrain, point.x, point.y)
    return max(heights)


def _meters_z(
    coordinates,
    scene_extent_m: float,
    terrain: TilkiTerrain,
    mirror_x: bool = False,
    mirror_y: bool = False,
    offset_m: float = 0.0,
):
    """Convert normalized web XY to SHP XY planar coordinates plus Z elevation."""
    if coordinates and isinstance(coordinates[0], (float, int)):
        x, y = float(coordinates[0]), float(coordinates[1])
        x_m = (x - 0.5) * scene_extent_m
        planar_y_m = (0.5 - y) * scene_extent_m
        if mirror_x:
            x_m = -x_m
        if mirror_y:
            planar_y_m = (0.5 - y) * scene_extent_m
        return [x_m, planar_y_m, _terrain_height_m(terrain, x, y) + offset_m]
    return [
        _meters_z(value, scene_extent_m, terrain, mirror_x, mirror_y, offset_m)
        for value in coordinates
    ]


def _reference_elevation(terrain: TilkiTerrain | None, geometry) -> float:
    if terrain is None:
        return 0.0
    point = geometry.representative_point()
    return _terrain_height_m(terrain, point.x, point.y)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", binascii.crc32(kind + payload) & 0xFFFFFFFF)


def _write_heightmap(path: Path, terrain: TilkiTerrain) -> None:
    """Write a dependency-free 16-bit PNG heightmap for CityEngine Terrain."""
    rows = []
    # Keep raster columns in the same left-to-right order as the web map and
    # the exported SHP/OBJ geometry.
    width = terrain.width
    for row in terrain.values:
        samples = [
            max(0, min(65535, int(round(float(value) * 65535.0))))
            for value in row
        ]
        rows.append(b"\x00" + struct.pack(">" + "H" * width, *samples))
    raw = b"".join(rows)
    png = bytearray(b"\x89PNG\r\n\x1a\n")
    png.extend(_png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, terrain.height, 16, 0, 0, 0, 0)))
    png.extend(_png_chunk(b"IDAT", zlib.compress(raw, 9)))
    png.extend(_png_chunk(b"IEND", b""))
    path.write_bytes(png)


def _write_terrain_texture(path: Path, terrain: TilkiTerrain) -> None:
    """Write an RGB PNG matching the OBJ terrain-band colors and extent."""
    rows = []
    width = terrain.width
    height = terrain.height
    for row_index in range(height):
        row = bytearray([0])  # PNG filter: none
        source_y = row_index / max(1, height - 1)
        for column_index in range(width):
            source_x = column_index / max(1, width - 1)
            band, _label = terrain.band_at(Point2D(x=source_x, y=source_y))
            row.extend(TERRAIN_TEXTURE_COLORS[band])
        rows.append(bytes(row))
    raw = b"".join(rows)
    png = bytearray(b"\x89PNG\r\n\x1a\n")
    png.extend(_png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
    png.extend(_png_chunk(b"IDAT", zlib.compress(raw, 9)))
    png.extend(_png_chunk(b"IEND", b""))
    path.write_bytes(png)


def _write_world_file(path: Path, width: int, height: int, extent_m: float = 1000.0) -> None:
    """Write a north-up PNG world file for the local CityEngine canvas.

    CityEngine's Terrain importer otherwise treats the PNG sample count as
    metres, which is why the dialog defaults to 101 x 101 for this 101-sample
    heightmap. The world file describes the *outer* raster bounds as a
    centered local canvas [-extent_m/2, -extent_m/2]..[extent_m/2, extent_m/2].
    """
    if width <= 0 or height <= 0 or extent_m <= 0:
        raise ValueError("World-file dimensions and extent must be positive")
    pixel_width = extent_m / float(width)
    pixel_height = extent_m / float(height)
    path.write_text(
        "\n".join(
            (
                f"{pixel_width:.12f}",
                "0.000000000000",
                "0.000000000000",
                f"{-pixel_height:.12f}",
                f"{-extent_m / 2.0 + pixel_width / 2.0:.12f}",
                f"{extent_m / 2.0 - pixel_height / 2.0:.12f}",
            )
        )
        + "\n",
        encoding="ascii",
    )


def _write_heightmap_manifest(path: Path, terrain: TilkiTerrain) -> None:
    path.write_text(
        json.dumps(
            {
                "format": "PNG grayscale 16-bit",
                "samples": [terrain.width, terrain.height],
                "world_extent_m": [1000.0, 1000.0],
                "elevation_range_m": [0.0, terrain.relief_m],
                "heightmap_file": "maps/ce_terrain_heightmap.png",
                "heightmap_world_file": "maps/ce_terrain_heightmap.pgw",
                "texture_file": "maps/ce_terrain_texture.png",
                "texture_world_file": "maps/ce_terrain_texture.pgw",
                "texture_palette": "terrain_band_1..terrain_band_8; matches ce_handoff_v3.mtl",
                "sample_to_elevation": "uint16 / 65535 * elevation_range_m[1]",
                "horizontal_orientation": "same as web/TILKI u axis; image column 0 maps to CityEngine X=-500",
                "vertical_orientation": "source v=0 is web top; image row 0 maps to CityEngine Z=500",
                "world_corners": {
                    "image_top_left": "CityEngine (-500, elevation, 500)",
                    "image_top_right": "CityEngine (500, elevation, 500)",
                    "image_bottom_left": "CityEngine (-500, elevation, -500)",
                    "image_bottom_right": "CityEngine (500, elevation, -500)",
                },
                "cityengine_import": "The accompanying .pgw world files and importer define the centered local -500..500 metre extent. Import maps/ce_terrain_heightmap.png as a Terrain/heightmap layer and use maps/ce_terrain_texture.png as its texture; the heightmap is authoritative for elevation and the texture is visual only.",
            },
            indent=2,
        ),
        encoding="ascii",
    )


def _feature(geometry, properties: dict, scene_extent_m: float, mirror_x: bool = False) -> dict:
    value = mapping(geometry)
    value["coordinates"] = _meters(value["coordinates"], scene_extent_m, mirror_x)
    return {"type": "Feature", "properties": properties, "geometry": value}


def _road_properties(road: RoadFeature) -> dict:
    return {
        "id": road.id,
        "road_type": road.road_type,
        "source": road.source,
        "purpose": road.purpose,
        "connects": list(road.connects),
        "width_m": road.width_m,
    }


def _lot_properties(lot: LotFeature) -> dict:
    return {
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
        "role": "road_defined_planning_block",
    }


def _building_properties(building: BuildingFeature) -> dict:
    return {
        "id": building.id,
        "lot_id": building.lot_id,
        "zone_id": building.zone_id,
        "zone_type": building.zone_type,
        "floors": building.floors,
        "height_m": building.height_m,
        "building_type": building.building_type,
        "planned_buildings": building.planned_buildings,
        "visual_footprints": building.visual_footprints,
        "footprint_index": building.footprint_index,
        "cga_rule": "geoplanner_buildings.cga",
        "start_rule": "Building",
    }


def _ground_properties(ground: GroundFeature) -> dict:
    return {
        "id": ground.id,
        "zone_type": ground.zone_type,
        "source": ground.source,
        "cga_rule": "geoplanner_ground.cga",
        "start_rule": "Ground",
    }


def _zone_properties(zone: ZoneFeature) -> dict:
    return {
        "id": zone.id,
        "zone_type": zone.zone_type,
        "source": zone.source,
        "priority": zone.priority,
        "min_floors": zone.seed.min_floors,
        "max_floors": zone.seed.max_floors,
        "rationale": zone.seed.rationale,
    }


def write_geojson(
    path: Path,
    geometry: GeometryResult,
    buildings: tuple[BuildingFeature, ...],
    ground: tuple[GroundFeature, ...],
    mirror_x: bool = False,
) -> None:
    features = [
        *(_feature(zone.polygon, {"layer": "zones", **_zone_properties(zone)}, geometry.scene_extent_m, mirror_x) for zone in geometry.zones),
        *(_feature(road.line, {"layer": "roads", **_road_properties(road)}, geometry.scene_extent_m, mirror_x) for road in geometry.roads),
        *(_feature(lot.polygon, {"layer": "lots", **_lot_properties(lot)}, geometry.scene_extent_m, mirror_x) for lot in geometry.lots),
        *(_feature(building.polygon, {"layer": "buildings", **_building_properties(building)}, geometry.scene_extent_m, mirror_x) for building in buildings),
        *(_feature(feature.polygon, {"layer": "ground", **_ground_properties(feature)}, geometry.scene_extent_m, mirror_x) for feature in ground),
    ]
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "artifact_role": "cityengine_handoff",
                "cityengine_import_verified": False,
                "coordinate_space": "GeoPlanner local metres over normalized TILKI extent",
                "scene_extent_m": geometry.scene_extent_m,
                "scene_scale_provenance": geometry.scene_scale_provenance,
                "features": features,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _writer(path: Path, shape_type: int, fields: list[tuple[str, str, int, int]]):
    writer = shapefile.Writer(str(path), shapeType=shape_type, encoding="utf-8")
    writer.autoBalance = 1
    for name, kind, size, decimals in fields:
        writer.field(name, kind, size=size, decimal=decimals)
    return writer


def _polygon_parts(
    polygon,
    scene_extent_m: float,
    mirror_x: bool = False,
    terrain: TilkiTerrain | None = None,
    offset_m: float = 0.0,
    mirror_y: bool = False,
    flat_height_m: float | None = None,
) -> list[list[list[float]]]:
    polygon = polygon.buffer(0)
    sample_x_flip = False
    sample_y_flip = False
    if mirror_x:
        # Reflect in normalized web space before orienting the rings so
        # shapefile outer/inner winding remains valid after the X flip.
        from shapely import affinity

        polygon = affinity.scale(polygon, xfact=-1.0, yfact=1.0, origin=(0.0, 0.0))
        polygon = affinity.translate(polygon, xoff=1.0, yoff=0.0)
        sample_x_flip = True
        mirror_x = False
    if mirror_y:
        # Reflect the second planar axis as well. CityEngine's Z axis uses
        # web v measured from the top edge, so v must map to (1-v)*extent.
        from shapely import affinity

        polygon = affinity.scale(polygon, xfact=1.0, yfact=-1.0, origin=(0.0, 0.0))
        polygon = affinity.translate(polygon, xoff=0.0, yoff=1.0)
        sample_y_flip = True
        mirror_y = False
    polygon = orient(polygon, sign=-1.0)
    if terrain is None:
        converter = lambda point: _meters(list(point), scene_extent_m, mirror_x)
    else:
        def converter(point):
            # `point` is already in the exported SHP planar space. Keep that
            # position for SHP X/Y while sampling the source terrain.
            source_point = [
                1.0 - point[0] if sample_x_flip else point[0],
                1.0 - point[1] if sample_y_flip else point[1],
            ]
            return [
                (float(point[0]) - 0.5) * scene_extent_m,
                (0.5 - float(point[1])) * scene_extent_m,
                (
                    flat_height_m
                    if flat_height_m is not None
                    else _terrain_height_m(terrain, source_point[0], source_point[1])
                ) + offset_m,
            ]
    return [[converter(point) for point in ring.coords] for ring in [polygon.exterior, *polygon.interiors]]


def _road_parts(line, scene_extent_m):
    # Separate features expose intermediate endpoints to the graph importer.
    coordinates = list(line.coords)
    for start, end in zip(coordinates, coordinates[1:]):
        length_m = math.hypot(end[0] - start[0], end[1] - start[1]) * scene_extent_m
        if length_m == 0:
            continue
        count = max(1, math.ceil(length_m / 10.0))
        points = [
            (
                start[0] + (end[0] - start[0]) * index / count,
                start[1] + (end[1] - start[1]) * index / count,
            )
            for index in range(count + 1)
        ]
        points[0], points[-1] = start, end
        yield from zip(points, points[1:])


def write_shapefiles(
    output_dir: Path,
    geometry: GeometryResult,
    buildings: tuple[BuildingFeature, ...],
    ground: tuple[GroundFeature, ...],
    mirror_x: bool = False,
    terrain: TilkiTerrain | None = None,
    mirror_y: bool = False,
    write_prj: bool = True,
    shape_elevation: bool = True,
) -> None:
    has_elevation = terrain is not None
    polygon_has_elevation = has_elevation and shape_elevation
    roads = _writer(
        output_dir / "ce_roads",
        shapefile.POLYLINEZ if has_elevation else shapefile.POLYLINE,
        [
            ("id", "C", 40, 0),
            ("road_type", "C", 12, 0),
            ("source", "C", 18, 0),
            ("width", "N", 8, 2),
            ("width_m", "N", 8, 2),
            ("purpose", "C", 120, 0),
            ("ruleFile", "C", 32, 0),
            ("startRule", "C", 16, 0),
            ("elev_ref", "N", 10, 3),
            ("part_idx", "N", 8, 0),
        ],
    )
    for road in geometry.roads:
        points = [
            _meters_z(
                list(point),
                geometry.scene_extent_m,
                terrain,
                mirror_x,
                mirror_y,
                SHP_ROAD_OFFSET_M,
            )
            if terrain is not None
            else _meters(list(point), geometry.scene_extent_m, mirror_x)
            for point in road.line.coords
        ]
        parts = (
            [
                [_meters_z(point, geometry.scene_extent_m, terrain,
                           mirror_x, mirror_y, SHP_ROAD_OFFSET_M) for point in part]
                for part in _road_parts(road.line, geometry.scene_extent_m)
            ]
            if has_elevation else [points]
        )
        elevation = _reference_elevation(terrain, road.line.buffer(0.0001))
        for part_index, part in enumerate(parts):
            if has_elevation:
                roads.linez([part])
            else:
                roads.line([part])
            roads.record(
                road.id,
                road.road_type,
                road.source,
                road.width_m,
                road.width_m,
                road.purpose,
                "geoplanner_roads.cga",
                "Street",
                elevation,
                part_index,
            )
    roads.close()

    lots = _writer(
        output_dir / "ce_lots",
        shapefile.POLYGONZ if polygon_has_elevation else shapefile.POLYGON,
        [
            ("id", "C", 40, 0),
            ("zone_id", "C", 40, 0),
            ("zone_type", "C", 20, 0),
            ("zone_src", "C", 40, 0),
            ("floors", "N", 5, 0),
            ("height_m", "N", 8, 2),
            ("bldg_type", "C", 20, 0),
            ("slope", "N", 8, 4),
            ("tilki_band", "C", 24, 0),
            ("road_dist", "N", 8, 2),
            ("block_area", "N", 12, 1),
            ("bldg_count", "N", 5, 0),
            ("ruleFile", "C", 32, 0),
            ("startRule", "C", 16, 0),
            ("elev_ref", "N", 10, 3),
        ],
    )
    for lot in geometry.lots:
        parts = _polygon_parts(
            lot.polygon,
            geometry.scene_extent_m,
            mirror_x,
            terrain if polygon_has_elevation else None,
            SHP_PLOT_OFFSET_M,
            mirror_y,
        )
        if polygon_has_elevation:
            lots.polyz(parts)
        else:
            lots.poly(parts)
        lots.record(
            lot.id,
            lot.zone_id,
            lot.zone_type,
            lot.zone_source,
            lot.floors,
            lot.height_m,
            lot.building_type,
            lot.slope,
            lot.terrain_band,
            lot.road_distance_m,
            lot.block_area_m2,
            lot.planned_buildings,
            "geoplanner_lots.cga",
            "Lot",
            _reference_elevation(terrain, lot.polygon),
        )
    lots.close()

    building_shapes = _writer(
        output_dir / "ce_buildings",
        shapefile.POLYGONZ if polygon_has_elevation else shapefile.POLYGON,
        [
            ("id", "C", 40, 0),
            ("lot_id", "C", 40, 0),
            ("zone_id", "C", 40, 0),
            ("zone_type", "C", 20, 0),
            ("floors", "N", 5, 0),
            ("height_m", "N", 8, 2),
            ("bldg_type", "C", 20, 0),
            ("plan_count", "N", 5, 0),
            ("foot_count", "N", 5, 0),
            ("foot_index", "N", 5, 0),
            ("ruleFile", "C", 32, 0),
            ("startRule", "C", 16, 0),
            ("elev_ref", "N", 10, 3),
        ],
    )
    for building in buildings:
        building_pad_height = (
            _max_terrain_height_m(terrain, building.polygon)
            if terrain is not None
            else None
        )
        parts = _polygon_parts(
            building.polygon,
            geometry.scene_extent_m,
            mirror_x,
            terrain if polygon_has_elevation else None,
            SHP_BUILDING_OFFSET_M if polygon_has_elevation else 0.0,
            mirror_y,
            building_pad_height if polygon_has_elevation else None,
        )
        if polygon_has_elevation:
            building_shapes.polyz(parts)
        else:
            building_shapes.poly(parts)
        building_shapes.record(
            building.id,
            building.lot_id,
            building.zone_id,
            building.zone_type,
            building.floors,
            building.height_m,
            building.building_type,
            building.planned_buildings,
            building.visual_footprints,
            building.footprint_index,
            "geoplanner_buildings.cga",
            "Building",
            _reference_elevation(terrain, building.polygon),
        )
    building_shapes.close()

    ground_shapes = _writer(
        output_dir / "ce_ground",
        shapefile.POLYGONZ if polygon_has_elevation else shapefile.POLYGON,
        [
            ("id", "C", 40, 0),
            ("zone_type", "C", 20, 0),
            ("source", "C", 40, 0),
            ("ruleFile", "C", 32, 0),
            ("startRule", "C", 16, 0),
            ("elev_ref", "N", 10, 3),
        ],
    )
    for feature in ground:
        parts = _polygon_parts(
            feature.polygon,
            geometry.scene_extent_m,
            mirror_x,
            terrain if polygon_has_elevation else None,
            SHP_PLOT_OFFSET_M,
            mirror_y,
        )
        if polygon_has_elevation:
            ground_shapes.polyz(parts)
        else:
            ground_shapes.poly(parts)
        ground_shapes.record(
            feature.id,
            feature.zone_type,
            feature.source,
            "geoplanner_ground.cga",
            "Ground",
            _reference_elevation(terrain, feature.polygon),
        )
    ground_shapes.close()

    zones = _writer(
        output_dir / "ce_zones",
        shapefile.POLYGONZ if polygon_has_elevation else shapefile.POLYGON,
        [
            ("id", "C", 40, 0),
            ("zone_type", "C", 20, 0),
            ("source", "C", 40, 0),
            ("priority", "N", 4, 0),
            ("min_floor", "N", 5, 0),
            ("max_floor", "N", 5, 0),
            ("elev_ref", "N", 10, 3),
        ],
    )
    for zone in geometry.zones:
        parts = _polygon_parts(
            zone.polygon,
            geometry.scene_extent_m,
            mirror_x,
            terrain if polygon_has_elevation else None,
            mirror_y=mirror_y,
        )
        if polygon_has_elevation:
            zones.polyz(parts)
        else:
            zones.poly(parts)
        zones.record(
            zone.id,
            zone.zone_type,
            zone.source,
            zone.priority,
            zone.seed.min_floors,
            zone.seed.max_floors,
            _reference_elevation(terrain, zone.polygon),
        )
    zones.close()
    if write_prj:
        for stem in ("ce_roads", "ce_lots", "ce_buildings", "ce_ground", "ce_zones"):
            (output_dir / f"{stem}.prj").write_text(LOCAL_METER_PRJ, encoding="ascii")


def write_csv_files(
    output_dir: Path,
    geometry: GeometryResult,
    buildings: tuple[BuildingFeature, ...],
    ground: tuple[GroundFeature, ...],
) -> None:
    with (output_dir / "roads.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_road_properties(geometry.roads[0])))
        writer.writeheader()
        for road in geometry.roads:
            row = _road_properties(road)
            row["connects"] = ";".join(row["connects"])
            writer.writerow(row)
    with (output_dir / "lots.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(_lot_properties(geometry.lots[0]))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for lot in geometry.lots:
            writer.writerow(_lot_properties(lot))
    with (output_dir / "buildings.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(_building_properties(buildings[0])) if buildings else ["id"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for building in buildings:
            writer.writerow(_building_properties(building))
    with (output_dir / "ground.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(_ground_properties(ground[0])) if ground else ["id"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for feature in ground:
            writer.writerow(_ground_properties(feature))


def write_cga(path: Path) -> None:
    path.write_text(
        '''// GeoPlanner zone dispatcher; uses the CityEngine ESRI rule library.
version "2025.1"

import ResidentialGrammar : "/ESRI.lib/rules/Buildings/Building_From_Footprint.cga" (
    Eave_Ht = max(6.4, height_m),
    Ridge_Ht = max(9.0, height_m + 2.6),
    Usage = "Residential",
    Building_Form = "extrusion",
    Roof_Form = "gable",
    Roof_Orientation = "along",
    Floor_Ht = 3.2,
    Representation = "realistic with facade textures"
)

import MixedUseGrammar : "/ESRI.lib/rules/Buildings/Building_From_Footprint.cga" (
    Eave_Ht = max(12.8, height_m),
    Ridge_Ht = max(12.8, height_m),
    Usage = "Mercantile",
    Building_Form = "setback top",
    Roof_Form = "flat",
    Floor_Ht = 3.2,
    Representation = "realistic with facade textures"
)

import CivicGrammar : "/ESRI.lib/rules/Buildings/Building_From_Footprint.cga" (
    Eave_Ht = max(9.6, height_m),
    Ridge_Ht = max(13.0, height_m + 3.4),
    Usage = "Public",
    Building_Form = "extrusion",
    Roof_Form = "hip",
    Roof_Orientation = "along",
    Floor_Ht = 3.2,
    Representation = "schematic facades"
)

import MarketGrammar : "/ESRI.lib/rules/Buildings/Building_From_Footprint.cga" (
    Eave_Ht = max(6.4, height_m),
    Ridge_Ht = max(10.0, height_m + 3.6),
    Usage = "Mercantile",
    Building_Form = "extrusion",
    Roof_Form = "gable",
    Roof_Orientation = "across",
    Floor_Ht = 3.2,
    Representation = "realistic with facade textures"
)

import IndustrialGrammar : "/ESRI.lib/rules/Buildings/Building_From_Footprint.cga" (
    Eave_Ht = max(8.0, height_m),
    Ridge_Ht = max(11.0, height_m + 3.0),
    Usage = "Industry",
    Building_Form = "extrusion",
    Roof_Form = "sawtooth",
    Floor_Ht = 4.0,
    Representation = "schematic facades"
)

import ParkTrees : "/ESRI.lib/rules/Plants/Plant_Distributor.cga" (
    Mix = "Zone 7 Trees",
    Density = 0.08,
    Distribution = "Uniform without crown overlaps",
    MaxCountPerSpecies = 4
)

@Group("GeoPlanner zone dispatch", 0)
attr zone_type = "housing"
@Group("GeoPlanner zone dispatch")
@Enum("auto", "housing", "mixed_use", "public", "market", "industrial", "green_space", "water")
attr zone_override = "auto"

effective_zone = case zone_override == "auto": zone_type else: zone_override

@Group("GeoPlanner zone dispatch")
attr selected_grammar =
    case effective_zone == "mixed_use": "MixedUseGrammar"
    case effective_zone == "public": "CivicGrammar"
    case effective_zone == "market": "MarketGrammar"
    case effective_zone == "industrial": "IndustrialGrammar"
    case effective_zone == "green_space": "ParkGrammar"
    case effective_zone == "water": "NoBuilding"
    else: "ResidentialGrammar"

@Group("GeoPlanner lot attributes", 1)
attr floors = 2
@Group("GeoPlanner lot attributes")
attr height_m = 6.4
@Group("GeoPlanner lot attributes")
attr bldg_type = "residential"
@Group("GeoPlanner lot attributes")
attr setback_m = 2.0
@Group("GeoPlanner lot attributes")
attr block_area = 0.0
@Group("GeoPlanner lot attributes")
attr bldg_count = 1

@StartRule
Lot -->
    case effective_zone == "water": Water
    case effective_zone == "green_space": Park
    else:
        alignScopeToAxes(y)
        alignScopeToGeometry(yUp, 0, longest)
        offset(-setback_m) comp(f) { inside: BuildableLot | border: NIL }

BuildableLot -->
    case bldg_count >= 8 && (effective_zone == "housing" || effective_zone == "mixed_use"):
        innerRectangle(scope) { shape: DenseBlock | remainder: Yard }
    else: innerRectangle(scope) { shape: SelectZoneGrammar | remainder: Yard }

DenseBlock -->
    split(x) { ~1: DenseRow | 4: Yard | ~1: DenseRow | 4: Yard | ~1: DenseRow }

DenseRow -->
    split(z) { ~1: DenseBuilding | 4: Yard | ~1: DenseBuilding | 4: Yard | ~1: DenseBuilding }

DenseBuilding -->
    offset(-1.5) comp(f) { inside: SelectZoneGrammar | border: Yard }

SelectZoneGrammar -->
    case effective_zone == "mixed_use": MixedUseBlock
    case effective_zone == "public": CivicBlock
    case effective_zone == "market": MarketBlock
    case effective_zone == "industrial": IndustrialBlock
    else: ResidentialBlock

ResidentialBlock -->
    offset(-3) comp(f) { inside: ResidentialGrammar.Generate | border: Yard }

MixedUseBlock -->
    offset(-5) comp(f) { inside: MixedUseGrammar.Generate | border: Courtyard }

CivicBlock -->
    offset(-10) comp(f) { inside: CivicGrammar.Generate | border: CivicPlaza }

MarketBlock -->
    split(x) { ~24: MarketGrammar.Generate | 6: MarketLane }*

IndustrialBlock -->
    split(x) { ~32: IndustrialGrammar.Generate | 8: ServiceYard }*

Yard --> color("#71945f") extrude(0.06)
Courtyard --> color("#b7b1a2") extrude(0.08)
CivicPlaza --> color("#d1cbc0") extrude(0.10)
MarketLane --> color("#c8b88a") extrude(0.08)
ServiceYard --> color("#777b7d") extrude(0.08)

Park -->
    color("#4f8d55") extrude(0.08)
    comp(f) { top: ParkTop | side: ParkGround }

ParkTop --> ParkGround ParkTrees.Generate
ParkGround --> color("#4f8d55")

Water --> color("#2f73a9") set(material.opacity, 0.82) extrude(0.04)
''',
        encoding="utf-8",
    )


def write_building_cga(path: Path) -> None:
    path.write_text(
        '''// GeoPlanner building footprints rendered with CityEngine's detailed ESRI rule.
// The imported shape attributes drive height, usage, roof form, and floor scale.
version "2025.1"

import ResidentialGrammar : "/ESRI.lib/rules/Buildings/Building_From_Footprint.cga" (
    Eave_Ht = max(6.4, height_m),
    Ridge_Ht = max(9.0, height_m + 2.6),
    Usage = "Residential",
    Building_Form = "extrusion",
    Roof_Form = "gable",
    Roof_Orientation = "along",
    Floor_Ht = 3.2,
    Representation = "realistic with facade textures"
)

import MixedUseGrammar : "/ESRI.lib/rules/Buildings/Building_From_Footprint.cga" (
    Eave_Ht = max(12.8, height_m),
    Ridge_Ht = max(12.8, height_m),
    Usage = "Mercantile",
    Building_Form = "setback top",
    Roof_Form = "flat",
    Floor_Ht = 3.2,
    Representation = "realistic with facade textures"
)

import CivicGrammar : "/ESRI.lib/rules/Buildings/Building_From_Footprint.cga" (
    Eave_Ht = max(9.6, height_m),
    Ridge_Ht = max(13.0, height_m + 3.4),
    Usage = "Public",
    Building_Form = "extrusion",
    Roof_Form = "hip",
    Roof_Orientation = "along",
    Floor_Ht = 3.2,
    Representation = "schematic facades"
)

import MarketGrammar : "/ESRI.lib/rules/Buildings/Building_From_Footprint.cga" (
    Eave_Ht = max(6.4, height_m),
    Ridge_Ht = max(10.0, height_m + 3.6),
    Usage = "Mercantile",
    Building_Form = "extrusion",
    Roof_Form = "gable",
    Roof_Orientation = "across",
    Floor_Ht = 3.2,
    Representation = "realistic with facade textures"
)

import IndustrialGrammar : "/ESRI.lib/rules/Buildings/Building_From_Footprint.cga" (
    Eave_Ht = max(8.0, height_m),
    Ridge_Ht = max(11.0, height_m + 3.0),
    Usage = "Industry",
    Building_Form = "extrusion",
    Roof_Form = "sawtooth",
    Floor_Ht = 4.0,
    Representation = "schematic facades"
)

@Group("GeoPlanner building attributes", 0)
attr zone_type = "housing"
@Group("GeoPlanner building attributes")
attr floors = 2
@Group("GeoPlanner building attributes")
attr height_m = 6.4
@Group("GeoPlanner building attributes")
attr bldg_type = "residential"

@StartRule
Building -->
    case zone_type == "mixed_use": MixedUse
    case zone_type == "public": Civic
    case zone_type == "market": Market
    case zone_type == "industrial": Industrial
    else: Housing

Housing --> ResidentialGrammar.Generate
MixedUse --> MixedUseGrammar.Generate
Civic --> CivicGrammar.Generate
Market --> MarketGrammar.Generate
Industrial --> IndustrialGrammar.Generate
''',
        encoding="utf-8",
    )


def write_ground_cga(path: Path) -> None:
    path.write_text(
        '''// GeoPlanner ground layer with ESRI vegetation distribution.
version "2025.1"

import ParkTrees : "/ESRI.lib/rules/Plants/Plant_Distributor.cga" (
    Mix = "Zone 7 Trees",
    Density = 0.08,
    Distribution = "Uniform without crown overlaps",
    MaxCountPerSpecies = 4
)

attr zone_type = "green_space"

@StartRule
Ground -->
    case zone_type == "water": Water
    else: Green

Green -->
    color("#5e9958") extrude(0.08)
    comp(f) { top: GreenTop | side: GreenEdge }
GreenTop --> ParkTrees.Generate
GreenEdge --> color("#456d3e")
Water --> color("#397fa8") set(material.opacity, 0.78) extrude(0.08)
''',
        encoding="utf-8",
    )

def write_road_cga(path: Path) -> None:
    path.write_text(
        '''// GeoPlanner road graph wrapper for CityEngine's detailed ESRI street rule.
version "2025.1"

// Apply to roadbed lanes after the importer creates them and sets graph width.
// ESRI derives width and UVs from lane geometry; a custom width_m attribute
// cannot turn an empty graph segment into a road surface.

import StreetModern : "/ESRI.lib/rules/Streets/Street_Modern_Standard.cga" ()

@StartRule
Street --> StreetModern.Street
''',
        encoding="utf-8",
    )


def write_lots_cga(path: Path) -> None:
    path.write_text(
        '''// GeoPlanner parcel/region surface rule.
// Use this on ce_lots.shp when parcel surfaces should remain visible.
version "2025.1"

import ParkTrees : "/ESRI.lib/rules/Plants/Plant_Distributor.cga" (
    Mix = "Zone 7 Trees",
    Density = 0.05,
    Distribution = "Uniform without crown overlaps",
    MaxCountPerSpecies = 3
)

attr zone_type = "housing"
attr floors = 2
attr height_m = 6.4
attr bldg_type = "residential"
attr slope = 0.0

@StartRule
Lot -->
    case zone_type == "green_space": GreenParcel
    case zone_type == "water": WaterParcel
    else: DevelopedParcel

DevelopedParcel -->
    color("#b9ad91") extrude(0.05)
    comp(f) { top: DevelopedTop | side: ParcelEdge }
DevelopedTop -->
    case zone_type == "mixed_use": color("#c5b28b")
    case zone_type == "market": color("#d2b56f")
    case zone_type == "public": color("#a7bac4")
    case zone_type == "industrial": color("#8f9694")
    else: color("#b9ad91")
ParcelEdge --> color("#6f756e")

GreenParcel -->
    color("#5e9958") extrude(0.08)
    comp(f) { top: GreenTop | side: GreenEdge }
GreenTop --> ParkTrees.Generate
GreenEdge --> color("#456d3e")

WaterParcel --> color("#397fa8") set(material.opacity, 0.78) extrude(0.08)
''',
        encoding="utf-8",
    )


def _polygon_points(polygon, scale: float, offset_x: float, offset_y: float) -> str:
    return " ".join(
        f"{offset_x + x * scale:.1f},{offset_y + (1 - y) * scale:.1f}"
        for x, y in polygon.exterior.coords
    )


def write_preview(
    path: Path,
    terrain: TilkiTerrain,
    geometry: GeometryResult,
    buildings: tuple[BuildingFeature, ...],
) -> None:
    size = 900
    cells = 45
    cell = size / cells
    content = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="900" viewBox="0 0 900 900">',
        '<rect width="900" height="900" fill="#f5f6f6"/>',
    ]
    for row in range(cells):
        for col in range(cells):
            point_x = (col + 0.5) / cells
            point_y = (row + 0.5) / cells
            from .schemas import Point2D

            band, _ = terrain.band_at(Point2D(x=point_x, y=point_y))
            content.append(
                f'<rect x="{col * cell:.2f}" y="{(cells - row - 1) * cell:.2f}" '
                f'width="{cell + 0.3:.2f}" height="{cell + 0.3:.2f}" fill="{TERRAIN_COLORS[band]}"/>'
            )
    for zone in geometry.zones:
        content.append(
            f'<polygon points="{_polygon_points(zone.polygon, size, 0, 0)}" '
            f'fill="{ZONE_COLORS[zone.zone_type]}" fill-opacity="0.16" stroke="{ZONE_COLORS[zone.zone_type]}" '
            f'stroke-width="2"><title>{escape(zone.id)}: {escape(zone.zone_type)}</title></polygon>'
        )
    for lot in geometry.lots:
        content.append(
            f'<polygon points="{_polygon_points(lot.polygon, size, 0, 0)}" '
            f'fill="{ZONE_COLORS[lot.zone_type]}" fill-opacity="0.38" stroke="#f4f5f5" stroke-width="1">'
            f'<title>{escape(lot.id)}: {escape(lot.zone_type)}</title></polygon>'
        )
    for building in buildings:
        content.append(
            f'<polygon points="{_polygon_points(building.polygon, size, 0, 0)}" '
            f'fill="{ZONE_COLORS[building.zone_type]}" fill-opacity="0.94" stroke="#202326" stroke-width="1.5">'
            f'<title>{escape(building.id)}: {escape(building.zone_type)}</title></polygon>'
        )
    for road in sorted(geometry.roads, key=lambda value: value.width_m):
        points = " ".join(f"{x * size:.1f},{(1 - y) * size:.1f}" for x, y in road.line.coords)
        content.append(
            f'<polyline points="{points}" fill="none" stroke="#ffffff" stroke-width="{road.width_m + 4:.1f}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
        )
        content.append(
            f'<polyline points="{points}" fill="none" stroke="#222a31" stroke-width="{road.width_m:.1f}" '
            f'stroke-linecap="round" stroke-linejoin="round"><title>{escape(road.id)}</title></polyline>'
        )
    content.append("</svg>")
    path.write_text("\n".join(content), encoding="utf-8")


def write_cityengine_guide(
    path: Path,
    terrain: TilkiTerrain,
    geometry: GeometryResult,
    buildings: tuple[BuildingFeature, ...],
    ground: tuple[GroundFeature, ...],
) -> None:
    summary = geometry.summary()
    path.write_text(
        f"""# CityEngine 2025.1 import guide

This is a handoff candidate. CityEngine import and CGA generation still require manual verification.

Before reimporting, delete any old `Shapes ce_buildings` and any existing `Shapes ce_zones` from the scene. Keep only one rendered parcel/ground layer to avoid z-fighting.

1. Open the generated project directly. If it is not visible in Navigator after filesystem generation, select Navigator and press `F5` (`File > Refresh Workspace`); do not create another `New Project`. If it still does not appear, use `File > Import > Existing Projects into Workspace`, choose the `Default Workspace` folder, and import this project without copying it. Do not create a nested `data` folder.
2. Import `ce_roads.shp` as a graph network.
3. The road SHP has a `width` attribute in metres: primary 14, secondary 9, local 6. Its `ruleFile`/`startRule` fields point to `geoplanner_roads.cga` / `Street`; if CityEngine does not auto-assign them, drag that package CGA onto the graph shapes and generate.
4. Import `maps/ce_terrain_heightmap.png` as a CityEngine Terrain layer. Its companion `ce_terrain_heightmap.pgw` defines the 1000m x 1000m local bounds and bottom-left `Location = 0, 0`; the texture companion `.pgw` keeps `maps/ce_terrain_texture.png` registered. Set the Terrain `Texture File` to `maps/ce_terrain_texture.png` so the layer uses the same band colors as `ce_terrain.obj`. If the dialog still shows 101 x 101 or a non-zero Location, it is reading an older image without its `.pgw` file. `ce_terrain.obj` is only a visual reference and cannot be the Align/Snap target.
5. Import `ce_buildings.shp` as 2D shapes. Each shape is one generated footprint with `zone_type`, `floors`, and `height_m` attributes. Align the shapes to the new Terrain layer, assign `geoplanner_buildings.cga`, set start rule `Building`, and generate. The rule dispatches to ESRI `Building_From_Footprint.cga` for textured facade/roof detail.
6. Import `ce_lots.shp` as shapes and assign `geoplanner_lots.cga`, start rule `Lot`, if parcel surfaces and planted green parcels should be visible. Hide `ce_ground` when using this layer.
7. Alternatively, import `ce_ground.shp` as shapes, assign `geoplanner_ground.cga`, start rule `Ground`, and generate only the separate green-space/water layer.
8. Do not import `ce_zones.shp` for the final render. It is only an optional planning-zone audit layer. Keep all `ce_*.obj` layers except `ce_terrain.obj` hidden, otherwise the low-poly surfaces will overlap the detailed CityEngine result.

Road generation and building generation are independent: updating the building layer does not alter the existing styled road scene. The building rule now delegates to the installed ESRI library instead of the old box-and-window grammar. `geoplanner_v2.cga` from earlier output folders is legacy block-level behavior and must not be used for this workflow.

Expected handoff counts:

- roads: {summary['road_count']}
- road-defined blocks: {summary['lot_count']}
- buildable blocks: {summary['building_lot_count']}
- planned building count: {summary['planned_building_count']}
- exported visual building footprints: {len(buildings)}
- exported green/water ground lots: {len(ground)}

`planned building count` is the planning-density input. `exported visual building footprints` is the actual polygon count in `ce_buildings.shp`; CityEngine generation still requires manual verification. The planning zones are LLM-generated and TILKI-conditioned; they are not claimed as authoritative TILKI semantic zones. Scene extent is {geometry.scene_extent_m:g} m with provenance `{geometry.scene_scale_provenance}`.
""",
        encoding="utf-8",
    )


def _human_value(value: object) -> str:
    if value is None or value == "":
        return "未提供"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (list, tuple)):
        return "; ".join(_human_value(item) for item in value)
    if isinstance(value, dict):
        return "; ".join(
            f"{key}: {_human_value(item)}" for key, item in value.items()
        )
    return str(value)


def write_human_review_report(
    path: Path,
    terrain: TilkiTerrain,
    geometry: GeometryResult,
    city_program: dict,
    validation: dict,
    buildings: tuple[BuildingFeature, ...],
    ground: tuple[GroundFeature, ...],
) -> None:
    """Create the fixed-template human gate required by the review protocol."""
    summary = geometry.summary()
    assumptions = city_program.get("source", {}).get("tilki_assumptions", {})
    vertical = assumptions.get("vertical_scale", {})
    schema = assumptions.get("schema_interpretation", {})
    poi = schema.get("points_of_interest", {})
    trace_calls = city_program.get("orchestration", {}).get("agent_calls", [])
    trace_rows = []
    for call in trace_calls:
        artifact_cells = []
        for value in (call.get("request_artifact"), call.get("raw_response_artifact")):
            if not value:
                artifact_cells.append("未提供")
                continue
            artifact = Path(value)
            try:
                relative = artifact.relative_to(path.parent).as_posix()
            except ValueError:
                artifact_cells.append(escape(str(artifact)))
            else:
                artifact_cells.append(
                    f'<a href="{escape(relative, quote=True)}">{escape(relative)}</a>'
                )
        trace_rows.append(
            "<tr>"
            f"<td>{escape(str(call.get('role', '未提供')))}</td>"
            f"<td>{escape(str(call.get('response_model', '未提供')))}</td>"
            f"<td>{artifact_cells[0]}</td><td>{artifact_cells[1]}</td></tr>"
        )
    metric_rows = []
    metric_labels = {
        "road_connected_components": "道路连通分量（目标 1）",
        "roads_define_lots": "地块由道路形成",
        "lots_inherit_planning_zones": "地块继承规划区",
        "terrain_conflicts": "道路禁建地形冲突",
        "road_intruding_lots": "道路侵入地块",
        "forbidden_building_lots": "建筑地块禁建冲突",
        "water_building_lots": "水域建筑地块",
        "density_target_satisfied": "代表性 block 密度目标",
        "resource_connection": "资源道路连接",
    }
    metrics = validation.get("metrics", {})
    for key, label in metric_labels.items():
        metric_rows.append(
            f"<tr><td>{escape(label)}</td><td>{escape(_human_value(metrics.get(key)))}</td></tr>"
        )
    road_intents = {
        road["id"]: road for road in city_program.get("road_plan", {}).get("roads", [])
    }
    road_rows = []
    for road in (item for item in geometry.roads if item.source == "agent_seed"):
        intent = road_intents.get(road.id, {})
        start = intent.get("start", {})
        end = intent.get("end", {})
        straight_length = (
            (
                (float(end.get("x", 0)) - float(start.get("x", 0))) ** 2
                + (float(end.get("y", 0)) - float(start.get("y", 0))) ** 2
            )
            ** 0.5
            * geometry.scene_extent_m
        )
        road_rows.append(
            "<tr>"
            f"<td>{escape(road.id)}</td><td>{escape(road.road_type)}</td>"
            f"<td>{escape(road.purpose)}</td>"
            f"<td>{straight_length:.1f} m</td><td>{road.line.length * geometry.scene_extent_m:.1f} m / {len(road.line.coords)} 点</td>"
            f"<td>{escape(', '.join(road.connects) or '未提供')}</td></tr>"
        )
    zone_rows = []
    for zone in city_program.get("world_plan", {}).get("zones", []):
        center = zone.get("center", {})
        zone_rows.append(
            "<tr>"
            f"<td>{escape(str(zone.get('id', '未提供')))}</td>"
            f"<td>{escape(str(zone.get('zone_type', '未提供')))}</td>"
            f"<td>({float(center.get('x', 0)):.3f}, {float(center.get('y', 0)):.3f})</td>"
            f"<td>{float(zone.get('radius', 0)) * geometry.scene_extent_m:.0f} m</td>"
            f"<td>{zone.get('min_floors', '未提供')}–{zone.get('max_floors', '未提供')}</td>"
            f"<td>{escape(_human_value(zone.get('rationale')))}</td></tr>"
        )
    lot_rows = []
    for lot in geometry.lots[:5]:
        lot_rows.append(
            "<tr>"
            f"<td>{escape(lot.id)}</td><td>{escape(lot.zone_type)}</td>"
            f"<td>{lot.planned_buildings}</td><td>{lot.floors}</td>"
            f"<td>{lot.height_m:g} m</td><td>{lot.slope:.3f}</td></tr>"
        )
    path.write_text(
        f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoPlanner Human Review Report</title>
<style>
body{{font:15px/1.6 Arial,"Microsoft YaHei",sans-serif;color:#18222c;background:#edf1f4;margin:0}}
main{{max-width:1100px;margin:24px auto;padding:34px 42px;background:#fff}}
h1,h2{{line-height:1.3}} h2{{border-bottom:1px solid #d7dfe6;padding-bottom:6px;color:#096b83;margin-top:30px}}
table{{width:100%;border-collapse:collapse;margin:12px 0 20px}}th,td{{border:1px solid #d7dfe6;padding:7px;text-align:left;vertical-align:top}}th{{background:#eef4f6}}
.box{{padding:12px 15px;border-left:4px solid #096b83;background:#edf7f8;margin:12px 0}} .warn{{border-color:#8a6200;background:#fff8df}}
code{{background:#edf2f5;padding:1px 4px}} .check{{width:28px;text-align:center}} .map{{width:100%;height:auto;border:1px solid #d7dfe6;background:#fff}} .small{{font-size:13px;color:#586776}}
</style></head><body><main>
<h1>GeoPlanner 人工审查报告</h1>
<div class="box warn"><strong>门禁状态：</strong>机器验证完成；人工审查待执行；CityEngine 导入与生成未验证。此目录是 <strong>candidate</strong>，不能称为 release。</div>
<p><strong>输入文件：</strong> {escape(str(terrain.source_path))}<br>
<strong>场景范围：</strong> {geometry.scene_extent_m:g} m；尺度来源：<code>{escape(geometry.scene_scale_provenance)}</code><br>
<strong>运行状态：</strong> <code>{escape(str(city_program.get('status', 'unknown')))}</code>；LLM 模式：<code>{escape(str(city_program.get('orchestration', {}).get('agent_calls', [{}])[0].get('response_model', '未提供')))}</code></p>

<h2>A. TILKI 输入</h2>
<p>本报告只陈述适配器已经使用的字段。未确认的 TILKI 语义必须保留为假设，不能在此处解释成官方规划区。</p>
<table><tr><th>项目</th><th>值</th></tr>
<tr><td>源文件</td><td>{escape(str(terrain.source_path))}</td></tr>
<tr><td>采样尺寸</td><td>{terrain.width} x {terrain.height}；场景范围 {geometry.scene_extent_m:g} m；网格间隔 {terrain.cell_m:g} m</td></tr>
<tr><td>高度范围</td><td>原始归一化值 {float(terrain.values.min()):.3f}–{float(terrain.values.max()):.3f}；暂用总起伏 {terrain.relief_m:g} m</td></tr>
<tr><td>尺度状态</td><td>{escape(_human_value(assumptions.get('status')))}；{escape(_human_value(vertical.get('limitation')))}</td></tr>
<tr><td>水域</td><td>显式水文几何 {len(terrain.hydrology)} 个；{escape(_human_value(schema.get('lakes_and_rivers')))}</td></tr>
<tr><td>POI 解释</td><td>{escape(_human_value(poi.get('current_source_interpretation')))}；{escape(_human_value(poi.get('reason')))}</td></tr>
<tr><td>规划区来源</td><td>{escape(_human_value(schema.get('planning_zones')))}</td></tr>
</table>

<h2>B. 规划决定</h2>
<p>自然语言说明：{escape(str(city_program.get('source', {}).get('player_text', '未提供')))}</p>
<table><tr><th>规划区</th><th>类型</th><th>中心</th><th>半径</th><th>层数范围</th><th>依据（JSON 原文）</th></tr>{''.join(zone_rows)}</table>
<table><tr><th>道路</th><th>类型</th><th>目的（JSON 原文）</th><th>LLM 直线</th><th>地形规划后</th><th>连接</th></tr>{''.join(road_rows)}</table>
<p>确定性阶段保留 {summary['agent_road_count']} 条 LLM 道路意图，并用地形代价路径生成折线；随后增加 {summary['automatic_local_road_count']} 条 local roads 形成地块。上表不把自动 local roads 误写为 LLM 决策。</p>
<p>如果 JSON 没有理由，固定显示“未提供”；本报告不替模型补写理由。</p>

<h2>C. 几何与密度</h2>
<p>道路定义地块，地块继承规划区，规划区决定建筑参数。请结合 <code>preview.svg</code> 检查道路、地块、分区和建筑 footprint 是否空间上相容。</p>
<object class="map" data="preview.svg" type="image/svg+xml" aria-label="道路、地块、分区和建筑叠加图"></object>
<table><tr><th>地块</th><th>分区</th><th>计划建筑数</th><th>层数</th><th>高度</th><th>坡度</th></tr>{''.join(lot_rows)}</table>
<p>汇总：道路 {summary['road_count']} 条；道路定义地块 {summary['lot_count']} 个；建筑 footprint {len(buildings)} 个；绿地/水域地块 {len(ground)} 个。</p>

<h2>D. 机器检查</h2><table><tr><th>指标</th><th>结果</th></tr>{''.join(metric_rows)}</table>
<p><strong>机器硬检查：</strong> {escape(_human_value(validation.get('hard_passed')))}。这不等同于人工语义接受，也不等同于 CityEngine 导入成功。</p>

<h2>LLM 审计记录</h2>
<table><tr><th>角色</th><th>模式/模型</th><th>实际输入</th><th>原始结构化响应</th></tr>{''.join(trace_rows)}</table>
<p><strong>Reviewer：</strong> {escape(_human_value(city_program.get('independent_review', {}).get('verdict')))}；{escape(_human_value(city_program.get('independent_review', {}).get('summary')))}<br>
<strong>Supervisor：</strong> {escape(_human_value(city_program.get('supervisor_decision', {}).get('decision')))}；{escape(_human_value(city_program.get('supervisor_decision', {}).get('rationale')))}<br>
<strong>修订次数/变化：</strong> {city_program.get('orchestration', {}).get('revision_count', 0)}；{escape(_human_value(city_program.get('revision_changes')))}</p>
<p class="small">replay 证明同一结构化输出能稳定重放，不证明新的 live 调用具有相同质量。确定性算法生成/修正了道路折线、local roads、地块、分区继承、建筑 footprint 与验证指标。</p>

<p><a href="city_program.json">原始 city program JSON</a> · <a href="validation_report.json">机器验证 JSON</a> · <a href="city_handoff.geojson">CityEngine handoff GeoJSON</a> · <a href="preview.svg">单独打开叠加图</a></p>

<h2>E. CityEngine 交接清单</h2>
<table><tr><th class="check">人工</th><th>检查项</th><th>证据/预期</th></tr>
<tr><td class="check">□</td><td>道路图层</td><td><code>ce_roads.shp</code>；确认作为 graph 导入，宽度字段实际改变道路宽度。</td></tr>
<tr><td class="check">□</td><td>地块与分区</td><td><code>ce_lots.shp</code> / <code>ce_zones.shp</code>；确认 zone_type、floors、height_m 可见且来源正确。</td></tr>
<tr><td class="check">□</td><td>建筑规则</td><td><code>ce_buildings.shp</code> + <code>geoplanner_buildings.cga</code>；确认不同 zone 进入 ESRI 建筑规则并产生不同屋顶/用途。</td></tr>
<tr><td class="check">□</td><td>地形</td><td>确认真实 TILKI 高程/地形已导入；当前代码输出本身不能证明这一点。</td></tr>
<tr><td class="check">□</td><td>截图</td><td>保存俯视图、斜视图、道路近景、代表性 block，并记录 CityEngine 版本。</td></tr>
</table>

<h2>人工结论</h2>
<p>□ 接受候选　　□ 修改候选　　□ 拒绝候选</p>
<p>审查人：________________　日期：________________　备注：________________________________________</p>
</main></body></html>""",
        encoding="utf-8",
    )


def export_run(
    output_dir: Path,
    terrain: TilkiTerrain,
    geometry: GeometryResult,
    city_program: dict,
    validation: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    buildings = build_building_features(geometry)
    ground = build_ground_features(geometry)
    if not buildings:
        raise ValueError("No CityEngine building footprints were generated")
    shutil.copy2(terrain.source_path, output_dir / "source_tilki_noise_export.json")
    write_geojson(output_dir / "city_handoff.geojson", geometry, buildings, ground)
    write_shapefiles(output_dir, geometry, buildings, ground, terrain=terrain)
    write_csv_files(output_dir, geometry, buildings, ground)
    write_building_cga(output_dir / "geoplanner_buildings.cga")
    write_road_cga(output_dir / "geoplanner_roads.cga")
    write_ground_cga(output_dir / "geoplanner_ground.cga")
    write_lots_cga(output_dir / "geoplanner_lots.cga")
    write_preview(output_dir / "preview.svg", terrain, geometry, buildings)
    write_cityengine_guide(output_dir / "CITYENGINE_IMPORT.md", terrain, geometry, buildings, ground)
    write_human_review_report(
        output_dir / "HUMAN_REVIEW_REPORT.html",
        terrain,
        geometry,
        city_program,
        validation,
        buildings,
        ground,
    )
    (output_dir / "HANDOFF_STATUS.json").write_text(
        json.dumps(
            {
                "artifact_role": "cityengine_handoff",
                "artifact_status": "candidate",
                "human_review_status": "pending",
                "cityengine_import_verified": False,
                "cityengine_generation_verified": False,
                "building_footprint_count": len(buildings),
                "ground_lot_count": len(ground),
                "building_handoff": {
                    "shapefile": "ce_buildings.shp",
                    "rule_file": "geoplanner_buildings.cga",
                    "start_rule": "Building",
                },
                "zone_provenance": sorted({zone.source for zone in geometry.zones}),
                "zone_statement": "LLM-generated, TILKI-conditioned Voronoi planning zones; the source export has no authoritative planning-zone polygons.",
                "scene_extent_m": geometry.scene_extent_m,
                "scene_scale_provenance": geometry.scene_scale_provenance,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "city_program.json").write_text(
        json.dumps(city_program, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "validation_report.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
