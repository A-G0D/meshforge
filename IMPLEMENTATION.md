# CNC preparation: implementation notes

## Plan

Add one complete path next to print repair: mesh file, repair, 3-axis check, report. Reuse the existing repair stage, orchestrator, manifest and CLI, and leave print-only runs as they were.

Two facts about the project shaped the design:

- trimesh ray queries need `rtree`, which is not in `requirements.txt`. The check uses a heightfield built with numpy and scipy instead, so there are no new dependencies.
- The print path resizes every mesh to 150 mm by default. That is wrong for machining, so the CNC path requires `--units` or `--size-mm`.

## Status

Python syntax and static analysis reviewed. No mesh or CAM run. A coarse grid blocks a positive verdict. Disagreement between nearby wall samples reduces reported reach.

| File | Change |
|---|---|
| `backend/printprep/cnc.py` | New. Part frame, stock fit, reach per tool direction, setup choice, thin walls, sharp internal corners, issues |
| `backend/printprep/cnc_report.py` | New. Writes the Markdown and JSON reports, the part STL and the colored PLY |
| `backend/printprep/units.py` | New. Unit conversion and strict length parsing |
| `backend/printprep/repair.py` | `process()` accepts `unit_scale` to keep a file's real size |
| `backend/printprep/pipeline.py` | Optional CNC stage after repair; `run()` accepts `units`, `cnc`, `do_print` |
| `backend/cli.py` | `--process print\|cnc\|both`, `--units`, CNC options |
| `README.md`, `ARCHITECTURE.md` | Usage, limits, module map |

`--units` also works for print-only runs. One print-side change: `--size-mm` now rejects zero and negative values.

## Usage

```bash
python -m backend.cli --mesh bracket.stl --process cnc --units mm \
  --tool-diameter 6mm --flute-length 20mm --stickout 35mm --holder-diameter 40mm \
  --stock 100mm 60mm 25mm
```

Start with `cnc_report.md` in the run directory. To see the problem areas, open `cnc_part.stl` and `cnc_access.ply` together in a mesh viewer; red samples are unreachable.

Exit code 0 means the check ran. The result for the part is `stages.cnc.verdict` in `manifest.json`.

## How reach is decided

For each of six directions, the part becomes a grid of heights. The check finds how low the cutter can go at each position before the cutter, its flutes or the holder would hit the part, then marks the surface the cutter can get down to. It picks the direction that reaches the most surface, then adds directions that reach more, up to `--max-setups`.

Where the grid cannot settle a spot, it is reported as uncertain, not reachable.

## Limits

- It is a geometric pre-check. It writes no toolpaths or machine commands and does not say a job is safe.
- It checks one cutter, six directions at right angles, and a rectangular block.
- Workholding is only a keep-out band at the bottom of each setup. Clamps, vise jaws and re-locating the part between setups are not modeled.
- Stock around the part is assumed cleared where the holder passes. The report warns when the outside profile is deeper than the stickout.
- Forces, deflection, feeds, material, tolerances and machine travel are not checked.
- Holes and threads are not recognized as features; a hole narrower than the cutter shows up as `tool_radius`.
- Gaps only slightly wider than the cutter can be reported as too tight, because walls are widened by up to a grid cell.
- Curved and diagonal walls may show scattered uncertain samples, because the overhang check looks only one cell out. This could trigger the `uncertain_area` warning on round parts.

## Next validation

1. Run `python -m pytest tests/ -q` to confirm that print prep is unchanged.
2. Run the CNC path on parts with known answers, using a 6 mm cutter, 25 mm flutes, 35 mm stickout and a 40 mm holder unless noted:
   - A 40 x 30 x 20 mm box in 50 x 40 x 30 mm stock: two setups and `no_blockers_found`.
   - The same box with 10 mm flutes and `--max-setups 1`: `flute_length`.
   - A 50 x 50 x 30 mm block with a slot 4 mm wide and 15 mm deep: `tool_radius`.
   - A block with a T-slot: `undercut`.
   - A cylinder: check how much is uncertain (see Limits).
   - The same box exported in inches with `--units in`: the same result as in mm.
3. Repeat one part with `--tool-shape ball`. It relies on scipy's convention for non-flat shapes, which was checked only from memory of its documentation.
4. Time a dense generated mesh (400k faces or more); speed and memory are unmeasured.
5. Compare one real part with a CAM simulation using the same tool and holder before relying on the results.
