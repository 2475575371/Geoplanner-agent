from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "web"))

import server as web_server  # noqa: E402


STATIC_PRESETS = {
    "frontier": {
        "map_id": web_server.DEFAULT_MAP_ID,
        "layout": {
            "center": [0.73, 0.50],
            "width_m": 380,
            "depth_m": 320,
            "near": "main_town",
            "max_slope": 0.36,
        },
        "player_text": (
            "Build a compact frontier town anchored near the main settlement on gentle terrain. "
            "Preserve nearby forests as green buffers, add a central market and civic buildings, "
            "and route a clear primary spine with local residential streets."
        ),
    },
    "valley": {
        "map_id": web_server.SHOWCASE_RANDOM_MAP_ID,
        "layout": {
            "center": [0.68, 0.48],
            "width_m": 360,
            "depth_m": 300,
            "near": "none",
            "max_slope": 0.42,
        },
        "player_text": (
            "Build a valley settlement on flat land between the lake and river. "
            "Keep residential lots strictly outside explicit water and steep slopes, "
            "preserve the northern forest, and provide civic services near the town core."
        ),
    },
    "clean": {
        "map_id": web_server.TERRAIN_ONLY_MAP_ID,
        "layout": {
            "center": [0.73, 0.50],
            "width_m": 340,
            "depth_m": 280,
            "near": "none",
            "max_slope": 0.36,
        },
        "player_text": (
            "Build a compact frontier settlement on clean terrain following flat contours "
            "with a central market, public square, and green buffer."
        ),
    },
}


def build_site(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    demo_dir = out_dir / "static_demo"
    maps_dir = demo_dir / "maps"
    presets_dir = demo_dir / "presets"
    zips_dir = demo_dir / "zips"
    for d in (out_dir, demo_dir, maps_dir, presets_dir, zips_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Copy web static frontend
    shutil.copy2(ROOT / "web" / "index.html", out_dir / "index.html")
    if (ROOT / "web" / "default_map.js").exists():
        shutil.copy2(ROOT / "web" / "default_map.js", out_dir / "default_map.js")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    # Export built-in terrain maps
    catalog = web_server._map_catalog()
    (demo_dir / "maps_catalog.json").write_text(
        json.dumps({"maps": catalog, "default_map_id": web_server.DEFAULT_MAP_ID}, ensure_ascii=False),
        encoding="utf-8",
    )
    for item in catalog:
        mid = item["id"]
        payload = web_server._map_payload(mid)
        (maps_dir / f"{mid}.json").write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )

    # Precompute real Python LangGraph + Shapely + CityEngine V3 packages for presets
    preset_index = {}
    for key, spec in STATIC_PRESETS.items():
        review = web_server._review(
            {
                "map_id": spec["map_id"],
                "round": 1,
                "layout": spec["layout"],
                "player_text": spec["player_text"],
                "language": "en",
            }
        )
        if not review["passed"]:
            raise RuntimeError(f"Static preset {key!r} failed pre-flight review: {review}")
        gen = web_server._generate(
            {
                "map_id": spec["map_id"],
                "layout": spec["layout"],
                "player_text": spec["player_text"],
                "language": "en",
                "review_history": [review],
            }
        )
        run_id = gen["run_id"]
        zip_name = f"preset_{key}_cityengine_v3.zip"
        zip_bytes = web_server._build_run_zip_bytes(run_id)
        (zips_dir / zip_name).write_bytes(zip_bytes)

        # Strip inline base64 zip to keep JSON lightweight; point download_url to static zip file
        gen.pop("bundle_zip_b64", None)
        gen["download_url"] = f"static_demo/zips/{zip_name}"
        gen["static_preset"] = key
        (presets_dir / f"{key}.json").write_text(
            json.dumps({"review": review, "generation": gen}, ensure_ascii=False),
            encoding="utf-8",
        )
        preset_index[key] = {
            "map_id": spec["map_id"],
            "center": spec["layout"]["center"],
            "width_m": spec["layout"]["width_m"],
            "depth_m": spec["layout"]["depth_m"],
            "file": f"static_demo/presets/{key}.json",
            "zip": f"static_demo/zips/{zip_name}",
            "status": gen["status"],
        }
        print(
            f"[built preset={key}] map={spec['map_id']} status={gen['status']} "
            f"roads={gen['summary']['roads']} lots={gen['summary']['lots']} "
            f"buildings={gen['summary']['visual_buildings']} zip={len(zip_bytes)//1024}KB",
            flush=True,
        )

    (demo_dir / "presets_index.json").write_text(
        json.dumps(preset_index, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Static showcase site written to: {out_dir}", flush=True)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "_site")
    build_site(target)
