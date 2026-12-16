"""Regenerate all 100 frozen Synthetic observations and check pixels and programs."""

import json
from pathlib import Path

from PIL import Image

from keyfret.program.serialization import save_program
from keyfret.render.rasterizer import render_hard
from keyfret.synthetic_dataset import make_dataset_program

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = json.loads((ROOT / "data/synthetic/split.json").read_text(encoding="utf8"))
    if len({r["id"] for r in rows}) != 100 or len(rows) != 100:
        raise ValueError("Unexpected Synthetic cohort")
    output = ROOT / "work/regenerated"
    output.mkdir(exist_ok=True, parents=True)
    for row in rows:
        sid = row["id"]
        program = make_dataset_program(
            row["seed"], row["family"], profile=row["profile"]
        )
        image = render_hard(program, width=256, height=256, supersampling=4).convert(
            "L"
        )
        image.save(output / (sid + ".png"))
        generated = output / (sid + ".json")
        save_program(program, generated)
        with Image.open(ROOT / row["image"]) as original:
            if (
                image.size != original.size
                or image.tobytes() != original.convert("L").tobytes()
            ):
                raise ValueError(f"Pixel mismatch in {sid}")
        saved = json.loads((ROOT / row["reference_program"]).read_text(encoding="utf8"))
        if json.loads(generated.read_text(encoding="utf8")) != saved:
            raise ValueError(f"Program mismatch in {sid}")
    print("Verified 100 regenerated images and references")


if __name__ == "__main__":
    main()
