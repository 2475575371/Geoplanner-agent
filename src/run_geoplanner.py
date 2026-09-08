from __future__ import annotations

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

from geoplanner.llm import ChatAgentClient, ReplayAgentClient
from geoplanner.ce_handoff_v3 import (
    PROJECT_OUTPUT_DIR,
    prepare_cityengine_project,
    write_cityengine_handoff_v3,
)
from geoplanner.workflow import ROOT, run_geoplanner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the GeoPlanner v2 multi-agent pipeline")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "frontier_town.json")
    parser.add_argument(
        "--tilki",
        type=Path,
        default=ROOT / "inputs" / "tilki_real" / "noise_export_2026-07-01.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Fresh CityEngine project directory; defaults to graduation/output",
    )
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--max-revisions", type=int, choices=(0, 1), default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output
    if output_dir is None:
        output_dir = PROJECT_OUTPUT_DIR / (
            "geoplanner_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        )
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to modify an existing package; choose a new output directory: {output_dir}"
        )
    prepare_cityengine_project(output_dir)
    if args.replay:
        client = ReplayAgentClient(args.replay, output_dir / "agent_trace")
    else:
        client = ChatAgentClient(
            ROOT / "configs" / "local_llm.json",
            ROOT / "configs" / "model_policy.json",
            output_dir / "agent_trace",
        )
    result = run_geoplanner(
        client,
        args.config,
        args.tilki,
        output_dir,
        max_revisions=args.max_revisions,
        export_legacy=False,
    )
    if isinstance(client, ChatAgentClient):
        client.write_replay_bundle(output_dir / "agent_replay.json")
    elif args.replay:
        shutil.copy2(args.replay, output_dir / "agent_replay_source.json")
    if result["city_program"]["status"] == "accepted":
        write_cityengine_handoff_v3(
            output_dir / "data",
            result["terrain"],
            result["geometry"],
        )
    geometry = result.get("geometry")
    if geometry is None:
        print(f"GeoPlanner {result['city_program']['status']}: no exportable geometry -> {output_dir}")
    else:
        summary = geometry.summary()
        print(
            f"GeoPlanner {result['city_program']['status']}: "
            f"{summary['road_count']} roads, {summary['lot_count']} road-defined lots -> {output_dir}"
        )


if __name__ == "__main__":
    main()
