from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from shapely.geometry import Point as ShapePoint
from shapely.geometry import shape as shape_geometry

from .schemas import Point2D


BAND_LABELS = {
    index: f"TILKI terrain band {index}" for index in range(1, 9)
}


@dataclass(frozen=True)
class TilkiCluster:
    id: str
    poi_type: str
    role: str
    center: Point2D
    bounds: tuple[float, float, float, float]
    sample_count: int
    source_size: int
    planning_anchor: Point2D | None = None

    @property
    def radius(self) -> float:
        min_x, min_y, max_x, max_y = self.bounds
        return max(0.035, min(0.24, max(max_x - min_x, max_y - min_y) / 2))

    def to_context(self) -> dict:
        result = {
            "id": self.id,
            "poi_type": self.poi_type,
            "role": self.role,
            "center": self.center.model_dump(),
            "bounds": {
                "min_x": self.bounds[0],
                "min_y": self.bounds[1],
                "max_x": self.bounds[2],
                "max_y": self.bounds[3],
            },
            "radius": round(self.radius, 4),
            "sample_count": self.sample_count,
            "source_size": self.source_size,
        }
        if self.planning_anchor:
            result["planning_anchor"] = self.planning_anchor.model_dump()
        return result


class TilkiTerrain:
    def __init__(self, source_path: Path, data: dict, assumptions: dict | None = None):
        self.source_path = source_path
        self.data = data
        self.assumptions = assumptions or {}
        self.width = int(data["width"])
        self.height = int(data["height"])
        values = np.asarray(data["values"], dtype=float)
        if values.size != self.width * self.height:
            raise ValueError("TILKI values do not match width * height")
        self.values = values.reshape((self.height, self.width))
        dy, dx = np.gradient(self.values)
        vertical = self.assumptions.get("vertical_scale", {})
        horizontal = self.assumptions.get("horizontal_scale", {})
        relief_m = float(
            vertical.get("confirmed_max_relief_m", vertical.get("assumed_max_relief_m", 1.0))
        )
        cell_m = float(
            horizontal.get("confirmed_grid_cell_m", horizontal.get("assumed_grid_cell_m", 1.0))
        )
        self.relief_m = relief_m
        self.cell_m = cell_m
        self.slopes = np.sqrt(dx * dx + dy * dy) * relief_m / cell_m
        self.scale_interpretation = self.assumptions.get("status", "unitless_source_values")
        self.region_limits = [float(region["height"]) for region in data["terrainRegions"]]
        if len(self.region_limits) != 8:
            raise ValueError("GeoPlanner expects eight TILKI terrain regions")
        self.hydrology = self._extract_hydrology()
        self.clusters: list[TilkiCluster] = []
        self.clusters = self._extract_clusters()

    @classmethod
    def load(cls, path: Path, assumptions: dict | None = None) -> "TilkiTerrain":
        return cls(path, json.loads(path.read_text(encoding="utf-8")), assumptions)

    @staticmethod
    def _clamp(value: float) -> float:
        return min(1.0, max(0.0, value))

    def _index(self, point: Point2D) -> tuple[int, int]:
        x = round(self._clamp(point.x) * (self.width - 1))
        y = round(self._clamp(point.y) * (self.height - 1))
        return x, y

    def height_at(self, point: Point2D) -> float:
        x, y = self._index(point)
        return float(self.values[y, x])

    def slope_at(self, point: Point2D) -> float:
        x, y = self._index(point)
        return float(self.slopes[y, x])

    def band_at(self, point: Point2D) -> tuple[int, str]:
        value = self.height_at(point)
        for index, limit in enumerate(self.region_limits, start=1):
            if value <= limit:
                return index, BAND_LABELS[index]
        return 8, BAND_LABELS[8]

    def is_water(self, point: Point2D) -> bool:
        shape_point = ShapePoint(point.x, point.y)
        # Only exported lake/river geometry is a confirmed water constraint.
        # Terrain bands are height classes and must not make land unbuildable.
        return any(feature.covers(shape_point) for feature in self.hydrology)

    def inferred_water_band_indices(self) -> set[int]:
        params = self.data.get("params", {}) or {}
        indices = set()
        for index, region in enumerate(self.data.get("terrainRegions", []) or [], start=1):
            color = str(region.get("color", params.get(f"colorBand{index}", ""))).lower()
            if index <= 2 and color in {"#3164c0", "#3766c5", "#0000ff"}:
                indices.add(index)
        return indices

    def is_forest(self, point: Point2D) -> bool:
        return any(
            math.hypot(point.x - forest.center.x, point.y - forest.center.y) < forest.radius
            for forest in self.clusters_by_role("conservation")
        )

    def is_buildable(self, point: Point2D, max_slope: float) -> bool:
        return (
            not self.is_water(point)
            and not self.is_forest(point)
            and self.slope_at(point) <= max_slope
        )

    def nearest_buildable(self, point: Point2D, max_slope: float, radius: int = 18) -> Point2D:
        start_x, start_y = self._index(point)
        best: tuple[float, Point2D] | None = None
        for step in range(radius + 1):
            for y in range(max(0, start_y - step), min(self.height, start_y + step + 1)):
                for x in range(max(0, start_x - step), min(self.width, start_x + step + 1)):
                    if step and abs(x - start_x) != step and abs(y - start_y) != step:
                        continue
                    candidate = Point2D(x=x / (self.width - 1), y=y / (self.height - 1))
                    if not self.is_buildable(candidate, max_slope):
                        continue
                    distance = math.hypot(candidate.x - point.x, candidate.y - point.y)
                    if best is None or distance < best[0]:
                        best = distance, candidate
            if best:
                return best[1]
        return point

    def primary_town(self) -> TilkiCluster:
        towns = [cluster for cluster in self.clusters if cluster.role == "urban_anchor"]
        if not towns:
            raise ValueError("TILKI export has no enabled Towns coordinate group")
        return max(towns, key=lambda cluster: (cluster.sample_count, cluster.source_size))

    def planning_center(self, fallback: Point2D | None = None) -> Point2D:
        towns = self.clusters_by_role("urban_anchor")
        if towns:
            town = max(towns, key=lambda cluster: (cluster.sample_count, cluster.source_size))
            return town.planning_anchor or town.center
        return fallback or Point2D(x=0.5, y=0.5)

    def clusters_by_role(self, role: str) -> list[TilkiCluster]:
        return [cluster for cluster in self.clusters if cluster.role == role]

    def terrain_cost(self, point: Point2D, max_slope: float) -> float:
        slope = self.slope_at(point)
        if not self.is_buildable(point, max_slope):
            return 1_000_000.0
        cost = 1.0 + slope * 18.0
        return cost

    def context_for_agents(self) -> dict:
        return {
            "source": {
                "kind": "TILKI MapGen noise_export.json",
                "path": str(self.source_path),
                "exported_at": self.data.get("meta", {}).get("exportedAt"),
            },
            "coordinate_space": "normalized x/y in [0, 1]",
            "grid": {
                "width": self.width,
                "height": self.height,
                "intervals_per_axis": max(self.width, self.height) - 1,
                "cell_size_m": self.cell_m,
                "world_extent_m": self.cell_m * (max(self.width, self.height) - 1),
            },
            "poi_coordinate_interpretation": "Current July export POIs are normalized from integer-like source grid indices; exact export annotation is pending.",
            "height_statistics": {
                "minimum": round(float(self.values.min()), 4),
                "maximum": round(float(self.values.max()), 4),
                "mean": round(float(self.values.mean()), 4),
            },
            "slope": {
                "interpretation": "rise_over_run",
                "scale_interpretation": self.scale_interpretation,
                "vertical_relief_m": self.relief_m,
                "grid_cell_m": self.cell_m,
                "minimum": round(float(self.slopes.min()), 4),
                "maximum": round(float(self.slopes.max()), 4),
                "mean": round(float(self.slopes.mean()), 4),
            },
            "terrain_bands": [
                {
                    "index": index,
                    "label": BAND_LABELS[index],
                    "maximum_height": limit,
                    "classification": "unannotated TILKI terrain/ecological band; not a planning zone",
                }
                for index, limit in enumerate(self.region_limits, start=1)
            ],
            "poi_groups": [cluster.to_context() for cluster in self.clusters],
            "surface_features": {
                "lake_count": len(self.data.get("lakes", [])),
                "river_count": len(self.data.get("rivers", [])),
                "inferred_water_band_indices": sorted(self.inferred_water_band_indices()),
                "water_constraint": "only explicit lake/river geometry is a water constraint; blue low-terrain bands are display-only height classes",
            },
        }

    def _extract_hydrology(self):
        features = []
        for collection_name in ("lakes", "rivers"):
            for raw in self.data.get(collection_name, []) or []:
                candidate = raw.get("geometry", raw) if isinstance(raw, dict) else raw
                if not isinstance(candidate, dict):
                    continue
                if candidate.get("type") not in {
                    "Point",
                    "MultiPoint",
                    "LineString",
                    "MultiLineString",
                    "Polygon",
                    "MultiPolygon",
                }:
                    continue
                try:
                    features.append(shape_geometry(candidate))
                except (TypeError, ValueError):
                    continue
        return tuple(features)

    def _extract_clusters(self) -> list[TilkiCluster]:
        role_by_name = {
            "towns": "urban_anchor",
            "forests": "conservation",
            "mines": "resource",
        }
        clusters: list[TilkiCluster] = []
        for poi in self.data.get("pointsOfInterest", []):
            if not poi.get("enabled", True):
                continue
            name = str(poi.get("name", "unknown"))
            for group_index, group in enumerate(poi.get("coordinates", [])):
                raw_points = group.get("coordinates", [])
                if not raw_points:
                    continue
                points = [
                    Point2D(
                        x=float(raw["x"]) / max(1, self.width - 1),
                        y=float(raw["y"]) / max(1, self.height - 1),
                    )
                    for raw in raw_points
                ]
                xs = [point.x for point in points]
                ys = [point.y for point in points]
                center = Point2D(x=sum(xs) / len(xs), y=sum(ys) / len(ys))
                role = role_by_name.get(name.lower(), "context")
                planning_anchor = None
                if role == "urban_anchor":
                    buildable = [point for point in points if self.is_buildable(point, 0.28)]
                    candidates = buildable or points
                    planning_anchor = min(
                        candidates,
                        key=lambda point: math.hypot(point.x - center.x, point.y - center.y),
                    )
                clusters.append(
                    TilkiCluster(
                        id=f"{name.lower()}_{group.get('groupingIndex', group_index)}",
                        poi_type=name,
                        role=role,
                        center=center,
                        bounds=(min(xs), min(ys), max(xs), max(ys)),
                        sample_count=len(points),
                        source_size=int(group.get("size", len(points))),
                        planning_anchor=planning_anchor,
                    )
                )
        return clusters
