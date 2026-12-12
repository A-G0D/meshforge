# Meshforge

Repair meshes for 3D printing and estimate CNC tool access.

[![Meshforge · Browser mesh repair](demo/preview.png)](https://github.com/A-G0D/meshforge/raw/refs/heads/main/demo/index.html)

[Download mesh repair demo](https://github.com/A-G0D/meshforge/raw/refs/heads/main/demo/index.html) · [CNC guide](IMPLEMENTATION.md)

![Synthetic damage (10% of faces deleted) and the output of backend/printprep/repair.py. Red lines are open edges. Rendered with matplotlib from this repo's own code.](docs/repair_before_after.png)

The meshes in the image are damaged on purpose by `scripts/bench_printprep.py` (seeded face deletion), then repaired by `repair.py`. The damage is synthetic, not a real generator failure.

## Quickstart

```bash
pip install -r requirements.txt pytest
python -m pytest tests/ -q                       # 26 tests
python scripts/bench_printprep.py                # writes results/bench_printprep.json
python scripts/render_repair.py                  # writes docs/repair_before_after.png
python -m backend.cli --mesh path/to/model.glb   # repair -> color -> orient -> split -> analyze -> .3mf
```

The CLI writes `<out-dir>/run_<timestamp>/model.3mf` and exits 0 on success, 1 if a stage failed. `--slice` also runs Bambu Studio; it is off by default (see Limits).

## CNC check

`--process cnc` repairs the mesh and then checks it for 3-axis machining. `--process both` does that and the print prep in one run.

```bash
python -m backend.cli --mesh bracket.stl --process cnc --units mm \
  --tool-diameter 6mm --flute-length 20mm --stickout 35mm --holder-diameter 40mm \
  --stock 100mm 60mm 25mm
```

- It reports stock fit, which sides to put up and in what order, and which surfaces the cutter cannot reach and why: undercut, workholding, cutter radius, flute length or holder clearance. It also flags thin walls and sharp internal corners. Each issue comes with something to do about it.
- Units are never guessed. Every length needs a unit (`6mm`, `0.25in`, `1/4in`), and the part needs `--units` (keep the file's real size) or `--size-mm` (resize it).
- The run directory gets `cnc_report.md`, `cnc_report.json`, `cnc_part.stl` (the frame the report's coordinates use) and `cnc_access.ply` (surface samples in green, yellow and red).
- The verdict is `not_ready`, `needs_review` or `no_blockers_found`. Exit code 0 means the check ran, not that the part passed; scripts should read `stages.cnc.verdict` in `manifest.json`.

It writes no toolpaths or machine commands, and no verdict means a job is safe to run. `python -m backend.cli --help` lists the other options.

## How it works

1. `repair.py` merges vertices, drops duplicate and degenerate faces, fixes winding and normals. If the mesh is still open it tries `trimesh.repair.fill_holes`, and keeps that result only if it is watertight. Otherwise it caps each boundary loop with a centroid fan.
2. `color.py` quantizes vertex color to an AMS filament palette.
3. `orient.py` scores the 6 axis poses plus convex-hull facet poses on support-needing area, overhang area, footprint and height, and rests the part on the best one.
4. `split.py` cuts parts that exceed the 256 mm plate and adds dowel/socket joints (manifold3d booleans).
5. `analyze.py` reports print-failure risks (taxonomy in `docs/PRINT_FAILURES.md`); `assemble3mf.py` writes the project.
6. Image to mesh (`backend/generate.py`) is a client for Hunyuan3D-2 running in a free Kaggle or Colab notebook. It is a remote stub here: it was not run for these results. See `NOTEBOOK.md`.

## Results

Command: `python scripts/bench_printprep.py`. Machine: arm64 macOS, Python 3.9.6, trimesh 4.12.2. Meshes: 2 files from trimesh/models (MIT) plus generated icosphere, box, torus, capsule. Each gets 6 seeded defects (2% or 10% faces deleted, 30% faces flipped, 5% duplicated, triangle soup, a combination), 36 cases. A case passes if the result is watertight, winding-consistent and has positive volume. Sources: `results/INDEX.md`.

[Repair results](results/bench_printprep.json) show 35 successes in 36 synthetic cases. Median repair time was 0.04 seconds.

## Limits

- The defects are synthetic. Real generator output has self-intersections and thin shells that this benchmark does not contain.
- One case fails: icosphere with the combined defect (1234 faces).
- Hole capping with a centroid fan adds faces and makes flat, lumpy patches. It closes the mesh; it does not restore the original surface.
- Orientation is a heuristic over about 24 candidate poses. No slicer was run to check the support volume it predicts.
- The slicer step is off by default after concurrent Bambu Studio launches froze the machine once; `slicer.py` now takes a file lock.
- Image-to-3D needs a manually launched notebook with an ephemeral `gradio.live` URL (about 72 h). Not run for these results.
- Bambu's `paint_color` blob is not written. Color goes in as a 3MF `ColorGroup`, which Bambu Studio reads but does not bind to AMS slots.
- The CNC check has not been run or compared with a CAM system yet. It checks one cutter on a grid, from six directions, and does not model clamps, cutting forces or machine travel. See `IMPLEMENTATION.md`.
- Tested on Python 3.9 locally; CI uses 3.12. No real printer was involved.

## Layout

`backend/` (generate, cli, `printprep/`), `scripts/` (bench, render), `results/`, `docs/`, `tests/`, `data/` (two bench meshes, MIT, see `data/README.txt`), `ARCHITECTURE.md`, `NOTEBOOK.md`.

## License

MIT. See `LICENSE`.
