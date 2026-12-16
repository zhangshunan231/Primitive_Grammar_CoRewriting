"""Run Full V10 image recovery and evaluate against optional reference programs."""

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

# Prefer this checkout even when another editable keyfret package is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image

from keyfret.cli import _preprocess_config
from keyfret.experiments.runner import _best_reference_metrics, _failed_program_metrics
from keyfret.preprocess.canvas import normalize_crop
from keyfret.preprocess.pipeline import preprocess_image
from keyfret.program.canonicalize import canonicalize_program
from keyfret.program.executor import execute_program
from keyfret.program.serialization import load_program, save_program
from keyfret.program.types import NodeType
from keyfret.program.validation import ProgramValidationError
from keyfret.render.rasterizer import render_hard, save_hard_render
from keyfret.v10 import engine
from keyfret.v10.operators import NAMES, operator_counts

ROOT = engine.ROOT


def infer(image, protocol, config, recovery):
    if protocol == "native":
        observation = engine.algorithm.prepare_observation(image, config)
    else:
        features = preprocess_image(image, config=_preprocess_config(config, True))
        observation = (features, "full", {}, [])
    return engine.v10(image, observation, config, recovery)


def run(task):
    row, protocol, output = task
    study, config, recovery = engine.settings()
    image = ROOT / row["image"]
    target = output / "full" / row["id"]
    target.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    failure = None
    geometry = None
    if row.get("normalize"):
        image, geometry = normalize_crop(image, grid=row.get("grid", False))
        Image.fromarray((image * 255).round().astype("uint8")).save(
            target / "input_normalized.png"
        )
    try:
        state, audit = infer(image, protocol, config, recovery)
    except ProgramValidationError as exc:
        failure = str(exc)
        state = None
    elapsed = perf_counter() - start
    record = {
        "id": row["id"],
        "method": "full",
        "protocol": protocol,
        "runtime_seconds": elapsed,
    }
    if state is not None:
        save_program(state, target / "program.json")
        save_hard_render(state, target / "reconstruction.png", width=512, height=512)
        if geometry is not None:
            record["normalization"] = asdict(geometry)
            side = geometry.canvas_size * 2
            preview = render_hard(state, width=side, height=side, supersampling=2)
            preview.crop(tuple(2 * v for v in geometry.content_box)).save(
                target / "reconstruction_crop.png"
            )
    else:
        if not row.get("reference_program"):
            raise RuntimeError(failure)
        record["failure"] = failure
    if row.get("reference_program"):
        ref = ROOT / row["reference_program"]
        options = study["evaluation"].copy()
        tol = options.pop("boundary_tolerance")
        scores = (
            _best_reference_metrics(state, [ref], tol, **options)
            if state is not None
            else _failed_program_metrics()
        )
        record["metrics"] = {
            k: v if math.isfinite(v) else None for k, v in scores.items()
        }
        if state is not None:
            reference = canonicalize_program(load_program(ref))
            totals = operator_counts(state, reference, study["evaluation"])
            record["operators"] = {
                NAMES[k]: {"TP": t, "FP": p - t, "FN": r - t}
                for k, (t, p, r) in totals.items()
            }
        summary = f"operator_f1={record['metrics']['operator_f1']}"
    else:
        structure = {
            "route": audit["observation_route"],
            "prototypes": len(state.prototypes),
            "paths": len(execute_program(state)),
            "repeats": [
                n.params["count"]
                for n in state.nodes.values()
                if n.node_type is NodeType.REPEAT
            ],
        }
        record["structure"] = structure
        summary = " ".join(f"{k}={v}" for k, v in structure.items())
    (target / "metrics.json").write_text(
        json.dumps(record, indent=2, allow_nan=False), encoding="utf8"
    )
    return row["id"], summary, str(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, help="One rectified input crop instead of a dataset"
    )
    parser.add_argument("--dataset", choices=["synthetic", "vector"], default="synthetic")
    parser.add_argument("--protocol", choices=["common", "native"])
    parser.add_argument(
        "--regularize-grid",
        action="store_true",
        help="Correct stroke spacing on a tight orthogonal --input crop",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Pass --input directly to the original observation pipeline",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--id", nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "work/runs")
    args = parser.parse_args()
    protocol = args.protocol or "common"
    if args.input:
        if args.id or not args.input.is_file():
            parser.error("Provide a readable image and omit --id.")
        if args.regularize_grid and args.no_normalize:
            parser.error("--regularize-grid requires normalization")
        rows = [
            {
                "image": str(args.input.resolve()),
                "id": args.input.stem,
                "normalize": not args.no_normalize,
                "grid": args.regularize_grid,
            }
        ]
    else:
        if args.no_normalize or args.regularize_grid:
            parser.error("--no-normalize and --regularize-grid require --input")
        rows = json.loads(
            (ROOT / "data" / args.dataset / "split.json").read_text(encoding="utf8")
        )
        if args.id:
            missing = set(args.id) - {r["id"] for r in rows}
            if missing:
                parser.error(f"Unknown IDs {sorted(missing)}")
            rows = [r for r in rows if r["id"] in args.id]
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    rows = rows[: args.limit]
    if not args.input:
        for row in rows:
            for key in ("image", "reference_program"):
                path = ROOT / row[key]
                if not path.is_file():
                    parser.error(
                        f"Missing {row[key]}. Restore the file from the repository."
                    )
                digest = row[key + "_sha256"]
                if digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    parser.error(f"Checksum mismatch for {row[key]}")
    folder = args.output / protocol
    if args.input:
        folder = folder / "custom"
    tasks = [(row, protocol, folder) for row in rows]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(run, tasks) if args.workers > 1 else map(run, tasks)
        for count, (sid, summary, path) in enumerate(results, 1):
            print(f"{count}/{len(tasks)} {sid} {summary} {path}", flush=True)


if __name__ == "__main__":
    main()
