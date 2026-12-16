# Primitive–Grammar Co-Rewriting

Recover executable programs from rectified images of Chinese key-fret patterns.

| Synthetic input | Reconstructed pattern |
| :---: | :---: |
| <img src="data/synthetic/images/syn_0014.png" width="220" alt="Input pattern syn_0014"> | <img src="examples/syn_0014/reconstruction.png" width="220" alt="Reconstruction of syn_0014"> |

## What's included

- [Program recovery](src/keyfret/) with joint search, Flat vectorization and a [PolyVector interface](src/keyfret/external/).
- [Configurations](configs/) for the full method and [seven ablations](configs/ablations.yaml).
- [Synthetic 100](data/synthetic/) with images, reference programs, PolyVector SVGs, [generation settings and seeds](data/synthetic/split.json).
- [Vector examples](data/vector/) with 24 images, [source SVGs](data/vector/sources/), reference programs, PolyVector paths and a [sample list](data/vector/split.json).
- [Evaluation code](src/keyfret/experiments/metrics.py) for operator, prototype and boundary F1, free parameter counts and centerline distance.
- [Saved predictions and per-image metrics](results/), an [example program](examples/syn_0014/program.json) and [unit tests](tests/unit/).

## Installation

Use Python 3.11 or later. Run the following commands from the project root. The default configuration uses the CPU.

```bash
python -m pip install -r requirements.txt
```

## Run the project

### Recover one pattern

Run the included example.

```bash
python scripts/run_experiment.py --id syn_0014
```

Open `work/runs/common/full/syn_0014/` to view `program.json`, `reconstruction.png` and `metrics.json`.

To process your own rectified image, replace `crop.png` with its path.

```bash
python scripts/run_experiment.py --input crop.png --protocol native
```

For `crop.png`, the output directory is `work/runs/native/custom/full/crop/`. Use `--output PATH` to change the root output directory.

### Run datasets, baselines and ablations

| Task | Command |
| --- | --- |
| Regenerate and verify Synthetic 100 in `work/regenerated/` | `python scripts/generate_dataset.py` |
| Run the full method on Synthetic 100 | `python scripts/run_experiment.py --workers 4` |
| Run the full method on all 24 Vector examples | `python scripts/run_experiment.py --dataset vector --workers 4` |
| Run PolyVector on one Vector image | `python scripts/run_control.py --dataset vector --method polyvector --id vec_0001` |
| Run Flat on one image | `python scripts/run_control.py --method flat --id syn_0014` |
| Run PolyVector with the [included SVG](data/synthetic/polyvector/syn_0014.svg) | `python scripts/run_control.py --method polyvector --id syn_0014` |
| Run the full method and seven ablations | `python scripts/run_control.py --method ablations --id syn_0014` |

`run_control.py` writes to `work/controls/<id>/<method>/`. Add `--dataset vector` to select the Vector examples. Use `--id all` with `run_control.py` to process the selected dataset. To run a single variant, pass its key from [ablations.yaml](configs/ablations.yaml) to `--method`.

To generate new SVGs, add `--repository /path/to/line-drawing-vectorization-polyvector-flow` to the PolyVector command and point it to a local [PolyVector Flow installation](https://github.com/ivanpuhachov/line-drawing-vectorization-polyvector-flow).

### Evaluate and verify saved outputs

| Task | Command |
| --- | --- |
| Rescore saved Synthetic predictions | `python scripts/rescore.py --workers 4` |
| Generate comparison tables in `work/tables/` | `python scripts/reproduce_tables.py` |
| Check ablation summaries and operator counts | `python scripts/check_controls.py` |
| Run reference equivalence checks | `python scripts/equivalence.py` |
| Verify saved scale selections | `python scripts/check_scales.py` |

### Run unit tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```
