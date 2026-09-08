import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from shapely.geometry import LineString, box
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoplanner.export import _building_setback_m, build_building_features
from geoplanner.geometry import validate_geometry
from geoplanner.llm import ReplayAgentClient
from geoplanner.workflow import build_workflow, run_geoplanner


class GeoPlannerV2Tests(unittest.TestCase):
    def setUp(self):
        self.replay_path = ROOT / "inputs" / "llm_real" / "v2_agent_replay.json"
        self.config_path = ROOT / "configs" / "frontier_town.json"
        self.tilki_path = ROOT / "inputs" / "tilki_real" / "noise_export_2026-07-01.json"

    def test_graph_has_real_multi_agent_roles_and_revision_loop(self):
        graph = build_workflow(ReplayAgentClient(self.replay_path))
        nodes = set(graph.get_graph().nodes)
        self.assertTrue(
            {
                "world_planner_agent",
                "road_planner_agent",
                "reviewer_agent",
                "supervisor_agent",
                "revision_agent",
                "build_road_defined_lots",
            }.issubset(nodes)
        )

    def test_model_policy_routes_supervisor_and_workers(self):
        policy = json.loads((ROOT / "configs" / "model_policy.json").read_text(encoding="utf-8"))
        self.assertEqual(
            policy["roles"]["supervisor"],
            {"model": "gpt-5.6-sol", "reasoning_effort": "xhigh"},
        )
        self.assertEqual(
            policy["roles"]["reviewer"],
            {"model": "gpt-5.6-sol", "reasoning_effort": "xhigh"},
        )
        for role in ("world_planner", "road_planner", "revision"):
            self.assertEqual(
                policy["roles"][role],
                {"model": "gpt-5.6-Luna", "reasoning_effort": "max"},
            )
        self.assertEqual(policy["fallback"], {"model": "gpt-5.6-Luna", "reasoning_effort": "max"})

    def test_replay_builds_road_defined_lots_and_cityengine_package(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            result = run_geoplanner(
                ReplayAgentClient(self.replay_path, output_dir / "agent_trace"),
                self.config_path,
                self.tilki_path,
                output_dir,
                max_revisions=0,
            )
            validation = result["validation"]
            summary = result["geometry"].summary()
            self.assertTrue(validation["hard_passed"])
            self.assertTrue(validation["metrics"]["roads_define_lots"])
            self.assertEqual([], validation["metrics"]["road_intruding_lots"])
            self.assertEqual([], validation["metrics"]["forbidden_building_lots"])
            self.assertEqual("handoff_candidate", validation["cityengine_handoff"]["status"])
            self.assertFalse(validation["cityengine_handoff"]["import_verified"])
            self.assertTrue(validation["metrics"]["lots_inherit_planning_zones"])
            self.assertEqual(1000.0, summary["scene_extent_m"])
            self.assertEqual(
                "confirmed_tilki_email_2026-08-17",
                summary["scene_scale_provenance"],
            )
            assumptions = result["city_program"]["source"]["tilki_assumptions"]
            self.assertEqual(10.0, assumptions["horizontal_scale"]["assumed_grid_cell_m"])
            self.assertEqual(100.0, assumptions["vertical_scale"]["assumed_max_relief_m"])
            self.assertIn("TILKI does not provide", assumptions["schema_interpretation"]["planning_zones"])
            self.assertEqual(
                "confirmed_scale_pending_exact_export_annotation",
                result["tilki_context"]["slope"]["scale_interpretation"],
            )
            self.assertTrue(validation["metrics"]["density_target_satisfied"])
            self.assertTrue(validation["metrics"]["representative_block_density"])
            self.assertTrue(
                all(
                    block["planned_buildings"] >= 8
                    for block in validation["metrics"]["representative_block_density"]
                )
            )
            self.assertGreaterEqual(summary["lot_count"], 8)
            self.assertGreaterEqual(summary["automatic_local_road_count"], 4)
            self.assertEqual(
                ["llm_generated_tilki_conditioned_voronoi"], summary["zone_provenance"]
            )
            road_union = unary_union([road.line for road in result["geometry"].roads])
            self.assertTrue(
                all(lot.polygon.intersection(road_union).length == 0 for lot in result["geometry"].lots)
            )
            self.assertTrue(all(lot.road_distance_m > 0 for lot in result["geometry"].lots))
            self.assertEqual(result["city_program"]["status"], "accepted")
            for name in (
                "ce_roads.shp",
                "ce_lots.shp",
                "ce_buildings.shp",
                "ce_zones.shp",
                "geoplanner_buildings.cga",
                "buildings.csv",
                "CITYENGINE_IMPORT.md",
                "preview.svg",
                "city_program.json",
                "validation_report.json",
                "HANDOFF_STATUS.json",
                "HUMAN_REVIEW_REPORT.html",
            ):
                self.assertTrue((output_dir / name).exists(), name)
            handoff = json.loads((output_dir / "HANDOFF_STATUS.json").read_text(encoding="utf-8"))
            self.assertEqual("cityengine_handoff", handoff["artifact_role"])
            self.assertEqual("candidate", handoff["artifact_status"])
            self.assertEqual("pending", handoff["human_review_status"])
            self.assertFalse(handoff["cityengine_import_verified"])
            geojson = json.loads((output_dir / "city_handoff.geojson").read_text(encoding="utf-8"))
            self.assertFalse(geojson["cityengine_import_verified"])
            self.assertEqual(1000.0, geojson["scene_extent_m"])
            report = (output_dir / "HUMAN_REVIEW_REPORT.html").read_text(encoding="utf-8")
            self.assertIn("机器验证完成；人工审查待执行", report)
            self.assertIn("CityEngine 导入与生成未验证", report)
            self.assertIn("如果 JSON 没有理由，固定显示“未提供”", report)
            self.assertIn("上表不把自动 local roads 误写为 LLM 决策", report)
            self.assertIn('data="preview.svg"', report)
            world_input = json.loads(
                (output_dir / "agent_trace" / "world_planner_01_input.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertIn("system_prompt", world_input)
            self.assertIn("payload", world_input)
            self.assertTrue(
                (output_dir / "agent_trace" / "world_planner_01_replay_response.json").exists()
            )
            buildings = build_building_features(result["geometry"])
            self.assertGreaterEqual(len(buildings), 8)
            self.assertGreaterEqual(
                sum(building.zone_type == "housing" for building in buildings), 2
            )
            self.assertGreaterEqual(
                sum(building.zone_type == "mixed_use" for building in buildings), 2
            )
            self.assertTrue(
                all(
                    building.polygon.area * result["geometry"].scene_extent_m**2 <= 450
                    for building in buildings
                    if building.zone_type == "housing"
                )
            )
            self.assertTrue(
                all(
                    building.polygon.area * result["geometry"].scene_extent_m**2 <= 750
                    for building in buildings
                    if building.zone_type == "mixed_use"
                )
            )
            lots_by_id = {lot.id: lot for lot in result["geometry"].lots}
            self.assertTrue(
                all(
                    lots_by_id[building.lot_id]
                    .polygon.buffer(
                        -_building_setback_m(lots_by_id[building.lot_id])
                        / result["geometry"].scene_extent_m,
                        join_style=2,
                    )
                    .covers(building.polygon)
                    for building in buildings
                )
            )
            self.assertEqual(
                len(buildings),
                sum(
                    feature["properties"]["layer"] == "buildings"
                    for feature in geojson["features"]
                ),
            )
            cga = (output_dir / "geoplanner_buildings.cga").read_text(encoding="utf-8")
            self.assertIn("Building -->", cga)
            self.assertNotIn("DenseBlock", cga)
            self.assertNotIn("innerRectangle", cga)
            guide = (output_dir / "CITYENGINE_IMPORT.md").read_text(encoding="utf-8")
            self.assertIn(
                f"planned building count: {summary['planned_building_count']}",
                guide,
            )
            self.assertIn("exported visual building footprints", guide)
            zone_sources = {
                feature["properties"]["source"]
                for feature in geojson["features"]
                if feature["properties"]["layer"] == "zones"
            }
            self.assertEqual({"llm_generated_tilki_conditioned_voronoi"}, zone_sources)

    def test_forbidden_terrain_is_a_hard_failure_for_roads_and_buildings(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = run_geoplanner(
                ReplayAgentClient(self.replay_path),
                self.config_path,
                self.tilki_path,
                Path(temporary),
                max_revisions=0,
            )
        terrain = result["terrain"]
        world_plan = result["world_plan"]
        geometry = result["geometry"]

        local_index = next(
            index for index, road in enumerate(geometry.roads) if road.road_type == "local"
        )
        local_road = geometry.roads[local_index]
        unsafe_roads = list(geometry.roads)
        unsafe_roads[local_index] = replace(
            local_road, line=LineString([(0.20, 0.20), (0.22, 0.20)])
        )
        road_validation = validate_geometry(
            terrain, world_plan, replace(geometry, roads=tuple(unsafe_roads))
        )
        self.assertIn(
            f"{local_road.id} crosses forbidden terrain",
            road_validation["hard_failures"],
        )

        building_index = next(
            index for index, lot in enumerate(geometry.lots) if lot.buildable
        )
        building_lot = geometry.lots[building_index]
        unsafe_lots = list(geometry.lots)
        unsafe_lots[building_index] = replace(
            building_lot, polygon=box(0.20, 0.20, 0.22, 0.22)
        )
        lot_validation = validate_geometry(
            terrain, world_plan, replace(geometry, lots=tuple(unsafe_lots))
        )
        self.assertIn(
            f"buildable lots overlap forbidden terrain: {building_lot.id}",
            lot_validation["hard_failures"],
        )

    def test_blocking_review_cannot_export_cityengine_package(self):
        replay = json.loads(self.replay_path.read_text(encoding="utf-8"))
        replay["reviewer"][0] = {
            "schema_version": "geoplanner-review-v2",
            "verdict": "revise",
            "issues": [
                {
                    "code": "missing_text_goal",
                    "severity": "blocking",
                    "message": "The required public entrance goal is not demonstrated.",
                    "directive": "Move the civic connector to the public entrance zone.",
                }
            ],
            "summary": "A blocking semantic requirement remains.",
        }
        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            replay_path = temporary_path / "blocking_replay.json"
            replay_path.write_text(json.dumps(replay), encoding="utf-8")
            output_dir = temporary_path / "output"
            result = run_geoplanner(
                ReplayAgentClient(replay_path),
                self.config_path,
                self.tilki_path,
                output_dir,
                max_revisions=0,
            )
            self.assertEqual("failed_review", result["city_program"]["status"])
            self.assertEqual("revise", result["supervisor"].decision)
            self.assertTrue((output_dir / "city_program.json").exists())
            self.assertFalse((output_dir / "ce_lots.shp").exists())
            self.assertFalse((output_dir / "HANDOFF_STATUS.json").exists())


if __name__ == "__main__":
    unittest.main()
