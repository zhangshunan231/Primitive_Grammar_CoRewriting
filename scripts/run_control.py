"""Run an ablation or baseline on one or more published cases."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import yaml
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from keyfret.cli import _graph_config, _cover_config, _preprocess_config
from keyfret.experiments.controls import infer_variant
from keyfret.experiments.metrics import evaluate_program
from keyfret.external import polyvector as pv, stitch
from keyfret.graph.cover import generate_initial_covers
from keyfret.graph.primitive_graph import build_overcomplete_graph
from keyfret.preprocess.pipeline import preprocess_image
from keyfret.program.serialization import load_program, save_program
from keyfret.search.pipeline import recover_program
from keyfret.v10 import engine


def baseline(method, features, config, recovery, target, sid, args):
    if method == "flat":
        graph = build_overcomplete_graph(features, _graph_config(config))
        covers = generate_initial_covers(graph, _cover_config(config))
        cover = min(
            covers, key=lambda c: (c.cost, -c.coverage, c.duplicate_ratio, c.id)
        )
        recovery = replace(
            recovery,
            beam=replace(recovery.beam, max_depth=0, beam_width=1),
            rewrite_mode="fixed",
            allow_prototype_rewrites=False,
            allow_boundary_fragment_sharing=False,
            initialize_fixed_prototype_assignments=False,
            use_period_bundle=False,
            final_reflect_factoring=False,
            final_rotate_factoring=False,
        )
    else:
        adapter = pv.PolyVectorFlowConfig(
            repository=args.repository or ROOT,
            vectorize_executable=args.vectorizer,
            checkpoint=args.checkpoint,
        )
        svg = ROOT / "data" / args.dataset / "polyvector" / (sid + ".svg")
        if args.repository:
            raster = target / "canonical_input.png"
            Image.fromarray(
                np.rint(255 * (1 - features.foreground)).astype("uint8")
            ).save(raster)
            svg = target / "polyvector.svg"
            pv.run_official_polyvector(raster, svg, target / "official_work", adapter)
        paths, info, _ = stitch.convert(features, svg, adapter)
        graph, cover = pv._fixed_graph(features, paths, adapter)
        assert cover.candidate_ids == graph.path_ids
    return recover_program(
        features, graph, (cover,), config=recovery, device=config["project"]["device"]
    ).best_state


def main():
    controls = yaml.safe_load(
        (ROOT / "configs/ablations.yaml").read_text(encoding="utf8")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "vector"], default="synthetic")
    parser.add_argument("--id", help="Sample ID or all")
    parser.add_argument(
        "--method",
        choices=[*controls["variants"], "flat", "polyvector", "ablations"],
        required=True,
    )
    parser.add_argument(
        "--repository", type=Path, help="Use the local upstream PolyVector installation"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--vectorizer", type=Path)
    args = parser.parse_args()
    data = json.loads((ROOT / "data" / args.dataset / "split.json").read_text(encoding="utf8"))
    if args.id is None:
        args.id = "syn_0014" if args.dataset == "synthetic" else data[0]["id"]
    selected = [x for x in data if args.id in ("all", x["id"])]
    if not selected:
        parser.error("Unknown ID for the selected dataset")
    study, config, recovery = engine.settings()
    methods = (
        list(controls["variants"]) if args.method == "ablations" else [args.method]
    )
    if args.method.startswith("per_cover_"):
        methods.insert(0, "full")
    for row in selected:
        sid = row["id"]
        image = ROOT / row["image"]
        features = preprocess_image(image, config=_preprocess_config(config, True))
        full = None
        for method in methods:
            target = ROOT / "work/controls" / sid / method
            target.mkdir(exist_ok=True, parents=True)
            if method in ("flat", "polyvector"):
                program = baseline(
                    method, features, config, recovery, target, sid, args
                )
                audit = {}
            else:
                budget = full if method.startswith("per_cover_") else None
                program, audit = infer_variant(method, image, features, budget)
                if method == "full":
                    full = audit
            scores = evaluate_program(
                program,
                load_program(ROOT / row["reference_program"]),
                **study["evaluation"]
            )
            save_program(program, target / "program.json")
            record = dict(
                id=sid,
                method=method,
                metrics=scores,
                objective_evaluations=audit.get("objective_evaluations"),
            )
            (target / "metrics.json").write_text(
                json.dumps(record, indent=2, allow_nan=False), encoding="utf8"
            )
            print(sid, method, scores["operator_f1"], flush=True)


if __name__ == "__main__":
    main()
