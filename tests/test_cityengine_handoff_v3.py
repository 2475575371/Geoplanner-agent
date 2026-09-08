import json
import sys
import tempfile
import unittest
from pathlib import Path

import shapefile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoplanner.llm import ReplayAgentClient
from geoplanner.ce_handoff_v3 import write_cityengine_handoff_v3
from geoplanner.workflow import run_geoplanner


def _obj_vertices(path: Path) -> list[tuple[float, float, float]]:
    vertices = []
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("v "):
            _tag, x, y, z = line.split()
            vertices.append((float(x), float(y), float(z)))
    return vertices


class CityEngineHandoffV3Tests(unittest.TestCase):
    def test_v3_polygon_shapefiles_match_centered_coordinate_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            result = run_geoplanner(
                ReplayAgentClient(ROOT / "inputs" / "llm_real" / "v2_agent_replay.json"),
                ROOT / "configs" / "frontier_town.json",
                ROOT / "inputs" / "tilki_real" / "noise_export_2026-07-01.json",
                output_dir,
                max_revisions=0,
            )
            package = output_dir / "cityengine_data"
            write_cityengine_handoff_v3(package, result["terrain"], result["geometry"])
            payload = json.loads((package / "ce_shapes_v3.json").read_text(encoding="ascii"))

            for layer_name in ("ce_lots", "ce_buildings", "ce_ground"):
                source_points = [
                    point
                    for item in payload[layer_name]
                    for point in item["points"]
                ]
                expected_points = [
                    ((float(u) - 0.5) * 1000.0, (0.5 - float(v)) * 1000.0)
                    for u, v in source_points
                ]
                reader = shapefile.Reader(str(package / layer_name))
                try:
                    actual_bbox = reader.bbox
                finally:
                    reader.close()
                self.assertAlmostEqual(min(point[0] for point in expected_points), actual_bbox[0])
                self.assertAlmostEqual(min(point[1] for point in expected_points), actual_bbox[1])
                self.assertAlmostEqual(max(point[0] for point in expected_points), actual_bbox[2])
                self.assertAlmostEqual(max(point[1] for point in expected_points), actual_bbox[3])

    def test_v3_package_uses_one_y_up_coordinate_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            result = run_geoplanner(
                ReplayAgentClient(ROOT / "inputs" / "llm_real" / "v2_agent_replay.json"),
                ROOT / "configs" / "frontier_town.json",
                ROOT / "inputs" / "tilki_real" / "noise_export_2026-07-01.json",
                output_dir,
                max_revisions=0,
            )
            self.assertEqual("accepted", result["city_program"]["status"])
            package = output_dir / "cityengine_data"
            write_cityengine_handoff_v3(package, result["terrain"], result["geometry"])
            for name in (
                "ce_terrain.obj",
                "ce_roads.obj",
                "ce_plots.obj",
                "ce_buildings.obj",
                "ce_scene.obj",
                "ce_handoff_v3.mtl",
                "coordinate_manifest.json",
                "HANDOFF_V3_STATUS.json",
                "CITYENGINE_V3_IMPORT.md",
                "ce_shapes_v3.json",
            ):
                self.assertTrue((package / name).exists(), name)
            maps_dir = output_dir / "maps"
            for name in (
                "ce_terrain_heightmap.png",
                "ce_terrain_heightmap.pgw",
                "ce_terrain_texture.png",
                "ce_terrain_texture.pgw",
            ):
                self.assertTrue((maps_dir / name).exists(), f"maps/{name}")
            world_file = (maps_dir / "ce_terrain_heightmap.pgw").read_text(encoding="ascii").splitlines()
            self.assertEqual(6, len(world_file))
            self.assertAlmostEqual(1000.0 / 101.0, float(world_file[0]))
            self.assertAlmostEqual(-1000.0 / 101.0, float(world_file[3]))
            self.assertAlmostEqual(-500.0 + (1000.0 / 101.0) / 2.0, float(world_file[4]))
            self.assertAlmostEqual(500.0 - (1000.0 / 101.0) / 2.0, float(world_file[5]))
            self.assertFalse((package / "ce_terrain_texture.png").exists())

            manifest = json.loads((package / "coordinate_manifest.json").read_text(encoding="utf-8"))
            contract = manifest["coordinate_contract"]
            self.assertEqual("Y", contract["obj_up_axis"])
            self.assertEqual("X = (u - 0.5) * 1000m; Y = terrain_mesh_height(u,v); Z = (0.5 - v) * 1000m", contract["mapping"])
            self.assertFalse((package / "CITYENGINE_IMPORT.py").exists())
            self.assertFalse((output_dir / "scripts" / "CITYENGINE_IMPORT.py").exists())
            self.assertIsNone(manifest["terrain"]["import_script"])
            self.assertEqual("manual", manifest["terrain"]["import_mode"])
            self.assertIn("surface_offset_m", (package / "ce_shapes_v3.json").read_text(encoding="ascii"))
            validation = manifest["validation"]
            for key in (
                "roads_within_terrain_canvas",
                "road_surface_does_not_enter_lots",
                "lot_surfaces_do_not_overlap",
                "buildings_inside_corresponding_lots",
                "building_surfaces_do_not_overlap",
                "all_layers_share_terrain_sampler",
            ):
                self.assertTrue(validation[key], key)

            for name in ("ce_terrain.obj", "ce_roads.obj", "ce_plots.obj", "ce_buildings.obj", "ce_scene.obj"):
                text = (package / name).read_text(encoding="ascii")
                self.assertIn("mtllib ce_handoff_v3.mtl", text, name)
                vertices = _obj_vertices(package / name)
                self.assertTrue(vertices, name)
                self.assertGreaterEqual(min(vertex[0] for vertex in vertices), -500.0 - 1e-6, name)
                self.assertLessEqual(max(vertex[0] for vertex in vertices), 500.0 + 1e-6, name)
                self.assertGreaterEqual(min(vertex[2] for vertex in vertices), -500.0 - 1e-6, name)
                self.assertLessEqual(max(vertex[2] for vertex in vertices), 500.0 + 1e-6, name)

            terrain_vertices = _obj_vertices(package / "ce_terrain.obj")
            self.assertAlmostEqual(-500.0, min(vertex[0] for vertex in terrain_vertices))
            self.assertAlmostEqual(500.0, max(vertex[0] for vertex in terrain_vertices))
            self.assertAlmostEqual(-500.0, min(vertex[2] for vertex in terrain_vertices))
            self.assertAlmostEqual(500.0, max(vertex[2] for vertex in terrain_vertices))
            self.assertGreater(max(vertex[1] for vertex in terrain_vertices), min(vertex[1] for vertex in terrain_vertices))


if __name__ == "__main__":
    unittest.main()
