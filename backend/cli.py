"""
meshforge :: unified CLI entry point.

Wires Half A (generation, via a notebook's gradio share URL) and Half B
(local print-prep) into one command, so there is a single documented run
command instead of "run generate.py by hand, then call pipeline.run() from
a Python shell."

Usage:
    # Half A + Half B, starting from an image (needs a running notebook):
    python -m backend.cli --image inputs/test_blob.png --server https://xxxx.gradio.live

    # Half B only, starting from an existing mesh:
    python -m backend.cli --mesh outputs/test_blob_20260622_103958.glb

    # Half B, from a model-grabber capture (session dir or manifest.json) —
    # optional bridge, no hard dependency on model-grabber; see
    # backend/grabber_import.py:
    python -m backend.cli --from-grab ../model-grabber/downloads/20260622_101500

    # 3-axis CNC check instead of print-prep (--process both runs the two):
    python -m backend.cli --mesh bracket.stl --process cnc --units mm \
        --tool-diameter 6mm --flute-length 20mm --stickout 35mm \
        --holder-diameter 40mm --stock 100mm 60mm 25mm

do_slice stays off unless --slice is passed explicitly: running the Bambu
Studio slicer concurrently from more than one process froze the machine once
(see ARCHITECTURE.md post-mortem, 2026-06-22). slicer.slice_project now also
refuses a second concurrent launch on its own via a filesystem lock, but the
default here still stays conservative.
"""
from __future__ import annotations

import argparse
import math
import sys

from backend.printprep.pipeline import run
from backend.printprep.units import MM_PER_UNIT, parse_length

_REQUIRED_CNC = ("tool_diameter", "flute_length", "stickout", "holder_diameter")


def _length(text: str) -> float:
    try:
        return parse_length(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _add_cnc_args(ap: argparse.ArgumentParser) -> argparse._ArgumentGroup:
    """CNC options. All default to None so that 'not given' can be told apart."""
    g = ap.add_argument_group(
        "CNC check (--process cnc or both)",
        "Lengths need a unit: 6mm, 0.25in, 1/4in. Geometry check only: no toolpaths or "
        "machine commands, and no statement that a job is safe to run.")
    g.add_argument("--tool-diameter", type=_length, metavar="LEN", help="cutter diameter (required)")
    g.add_argument("--flute-length", type=_length, metavar="LEN", help="cutting length (required)")
    g.add_argument("--stickout", type=_length, metavar="LEN",
                   help="cutter tip to holder face (required)")
    g.add_argument("--holder-diameter", type=_length, metavar="LEN",
                   help="widest part of the holder (required)")
    g.add_argument("--tool-shape", choices=("flat", "ball"), help="cutter end (default: flat)")
    g.add_argument("--stock", type=_length, nargs=3, metavar="LEN",
                   help="block size, three lengths in any order")
    g.add_argument("--stock-margin", type=_length, metavar="LEN",
                   help="extra material needed per side (default: 1mm)")
    g.add_argument("--clamp-height", type=_length, metavar="LEN",
                   help="band at the bottom of each setup the tool must stay out of (default: 3mm)")
    g.add_argument("--holder-clearance", type=_length, metavar="LEN",
                   help="radial gap kept around the holder (default: 1mm)")
    g.add_argument("--min-wall", type=_length, metavar="LEN",
                   help="warn about walls thinner than this (default: 1mm)")
    g.add_argument("--max-setups", type=int, metavar="N", help="1 to 6 (default: 2)")
    g.add_argument("--cnc-resolution", type=_length, metavar="LEN",
                   help="analysis grid (default: derived from cutter and part size)")
    g.add_argument("--cnc-frame", choices=("auto", "file"),
                   help="auto turns the part to the smallest block, file keeps its axes (default: auto)")
    return g


def _build_cnc_config(ap: argparse.ArgumentParser, args: argparse.Namespace):
    """CncConfig from the parsed options, or exit with a usage error."""
    from backend.printprep.cnc import CncConfig  # noqa: PLC0415

    missing = ["--" + n.replace("_", "-") for n in _REQUIRED_CNC if getattr(args, n) is None]
    if missing:
        ap.error(f"--process {args.process} also needs {', '.join(missing)}")
    if args.units is None and args.size_mm is None:
        ap.error(f"--process {args.process} needs the part's real size: pass --units for the "
                 "source file, or --size-mm to resize it")
    values = {
        "tool_diameter_mm": args.tool_diameter,
        "flute_length_mm": args.flute_length,
        "stickout_mm": args.stickout,
        "holder_diameter_mm": args.holder_diameter,
        "tool_shape": args.tool_shape,
        "stock_mm": tuple(args.stock) if args.stock else None,
        "stock_margin_mm": args.stock_margin,
        "clamp_height_mm": args.clamp_height,
        "holder_clearance_mm": args.holder_clearance,
        "min_wall_mm": args.min_wall,
        "max_setups": args.max_setups,
        "resolution_mm": args.cnc_resolution,
        "frame": args.cnc_frame,
    }
    try:
        return CncConfig(**{k: v for k, v in values.items() if v is not None})
    except ValueError as e:
        ap.error(str(e))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="meshforge: image or mesh -> print-ready Bambu .3mf and/or a 3-axis CNC check"
    )
    ap.add_argument("--process", choices=("print", "cnc", "both"), default="print",
                    help="what to prepare the mesh for (default: print)")
    ap.add_argument("--image", help="input image path (requires --server)")
    ap.add_argument("--mesh", help="existing mesh file (.glb/.stl/...) — skips generation")
    ap.add_argument("--from-grab", metavar="PATH",
                    help="model-grabber capture to use as the mesh — a session dir "
                         "(e.g. downloads/<timestamp>/) or manifest.json path; picks "
                         "the best model asset from it. Mutually exclusive with --mesh.")
    ap.add_argument("--server", help="gradio share URL from the notebook (Half A)")
    ap.add_argument("--palette", nargs="+", metavar="HEX",
                    help="up to 4 '#RRGGBB' AMS filament colors (default: color.PALETTE_DEFAULT)")
    ap.add_argument("--size-mm", type=float,
                    help="resize so the longest axis is this many mm (default when printing: 150.0)")
    ap.add_argument("--units", choices=tuple(MM_PER_UNIT),
                    help="units of the source file; keeps its real size instead of resizing")
    ap.add_argument("--out-dir", default="outputs", help="output directory (default: outputs)")
    ap.add_argument("--slice", action="store_true",
                    help="also run the Bambu Studio slicer (default off; only ever run "
                         "this standalone and watched — never from parallel invocations)")
    cnc_group = _add_cnc_args(ap)
    args = ap.parse_args(argv)

    if args.units is not None and args.size_mm is not None:
        ap.error("--units keeps the real size and --size-mm changes it; pass only one")
    if args.size_mm is not None and not (math.isfinite(args.size_mm) and args.size_mm > 0):
        ap.error("--size-mm must be greater than 0")
    cnc_config = None
    if args.process == "print":
        given = [a.option_strings[0] for a in cnc_group._group_actions
                 if getattr(args, a.dest) is not None]
        if given:
            ap.error(f"{', '.join(given)} only apply with --process cnc or --process both")
    else:
        cnc_config = _build_cnc_config(ap, args)
    if args.process == "cnc" and args.slice:
        ap.error("--slice needs --process print or --process both")

    if args.mesh and args.from_grab:
        ap.error("--mesh and --from-grab are mutually exclusive")

    if not args.mesh and not args.from_grab and not (args.image and args.server):
        ap.error("provide --mesh, --from-grab, or --image together with --server")

    mesh_path = args.mesh
    if args.from_grab:
        from backend.grabber_import import resolve_grabbed_mesh  # noqa: PLC0415
        try:
            mesh_path = resolve_grabbed_mesh(args.from_grab)
        except (FileNotFoundError, ValueError) as e:
            ap.error(f"--from-grab: {e}")
        print(f"[cli] resolved model-grabber capture -> {mesh_path}")

    result = run(
        image_path=args.image,
        mesh_path=mesh_path,
        server_url=args.server,
        palette=args.palette,
        size_mm=args.size_mm if args.size_mm is not None else 150.0,
        out_dir=args.out_dir,
        do_slice=args.slice,
        units=args.units,
        cnc=cnc_config,
        do_print=args.process != "cnc",
    )

    print(f"ok={result['ok']}  final_3mf={result['final_3mf']}  manifest={result['manifest_path']}")
    cnc_stage = result["stages"].get("cnc")
    if cnc_stage:
        print(f"cnc verdict={cnc_stage['verdict']}  report={cnc_stage['paths']['report_md']}")
        for issue in cnc_stage["issues"]:
            print(f"  [{issue['severity']}] {issue['message']} {issue['action']}")
    if result["errors"]:
        print(f"stage errors: {list(result['errors'].keys())}", file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
