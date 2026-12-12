"""
meshforge :: write the CNC analysis to disk.

Files, all in millimeters and in the same part frame:
  cnc_report.md    what to fix, in reading order
  cnc_report.json  the same data for scripts
  cnc_part.stl     the part in the frame the report's coordinates refer to
  cnc_access.ply   colored surface samples: green reachable, yellow uncertain, red not
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.printprep.cnc import OK, UNCERTAIN, CncReport, CncResult

_VERDICT_TEXT = {
    "not_ready": "NOT READY: at least one blocking problem",
    "needs_review": "NEEDS REVIEW: no blocking problem found, but there are warnings",
    "no_blockers_found": "NO BLOCKERS FOUND by these checks",
}
_GREEN, _YELLOW, _RED = (60, 170, 80), (240, 190, 40), (210, 40, 40)


def _dims(values) -> str:
    return " x ".join(f"{v:g}" for v in values) + " mm"


def to_markdown(report: CncReport) -> str:
    cfg, part, stock, cov = report.config, report.part, report.stock, report.coverage
    lines = [
        "# CNC preparation report",
        "",
        f"**{_VERDICT_TEXT[report.verdict]}**",
        "",
        report.summary,
        "",
        "This is a geometric pre-check, not a toolpath, and not a statement that the job is safe to run.",
        "Coordinates refer to `cnc_part.stl`.",
        "",
        "## What to fix",
        "",
    ]
    if report.issues:
        for issue in report.issues:
            lines += [f"- **{issue.severity.upper()} `{issue.code}`**: {issue.message}",
                      f"  - Do: {issue.action}"]
    else:
        lines.append("Nothing flagged.")

    lines += ["", "## Part and stock", "",
              f"- Part: {_dims(part['extents_mm'])} (frame: {part['frame']})",
              f"- Scale applied to the source file: {part['scale_to_mm']}",
              f"- Smallest block, with {stock['margin_per_side_mm']:g} mm margin per side: "
              f"{_dims(stock['minimum_block_mm'])}"]
    if stock["given_mm"] is not None:
        lines.append(f"- Your block: {_dims(stock['given_mm'])}, {'fits' if stock['fits'] else 'does not fit'}; "
                     f"placed {_dims(stock['block_along_part_xyz_mm'])} along part X, Y, Z")

    lines += ["", "## Setups", "",
              "| # | Part side facing the spindle | Footprint | Height | Reachable alone | Reachable so far |",
              "|---|---|---|---|---|---|"]
    for s in report.setups:
        lines.append(f"| {s['order']} | {s['tool_comes_from']} | {_dims(s['part_footprint_mm'])} | "
                     f"{s['part_height_mm']:g} mm | {s['reachable_alone']:.1%} | {s['reachable_so_far']:.1%} |")

    if report.blocked_regions:
        lines += ["", "## Largest unreachable regions", "",
                  "| Reason | Area | Center (x, y, z) | Box min | Box max |", "|---|---|---|---|---|"]
        for r in report.blocked_regions:
            lines.append(f"| {r['reason']} | {r['area_mm2']:g} mm2 | {r['center_mm']} | "
                         f"{r['min_mm']} | {r['max_mm']} |")

    lines += ["", "## Tool and settings checked", "",
              f"- {cfg.tool_diameter_mm:g} mm {cfg.tool_shape} cutter, {cfg.flute_length_mm:g} mm flutes, "
              f"{cfg.stickout_mm:g} mm stickout, {cfg.holder_diameter_mm:g} mm holder",
              f"- Workholding band {cfg.clamp_height_mm:g} mm, holder clearance {cfg.holder_clearance_mm:g} mm, "
              f"at most {cfg.max_setups} setup(s)",
              f"- Grid {cov['grid_mm']:g} mm; one surface sample per {cov['area_per_sample_mm2']:g} mm2. "
              "Features smaller than these can be missed.",
              "", "## Assumptions and what is not checked", ""]
    lines += [f"- {a}" for a in report.assumptions]
    return "\n".join(lines) + "\n"


def _write_ply(path: Path, points: np.ndarray, states: np.ndarray) -> None:
    colors = np.full((len(points), 3), _RED)
    colors[states == OK] = _GREEN
    colors[states == UNCERTAIN] = _YELLOW
    header = "\n".join([
        "ply", "format ascii 1.0", f"element vertex {len(points)}",
        "property float x", "property float y", "property float z",
        "property uchar red", "property uchar green", "property uchar blue", "end_header",
    ])
    np.savetxt(str(path), np.column_stack([points, colors]),
               fmt="%.4f %.4f %.4f %d %d %d", header=header, comments="")


def write_outputs(result: CncResult, out_dir: str | Path) -> dict[str, str]:
    """Write all four files and return their paths."""
    out = Path(out_dir)
    paths = {
        "report_md": out / "cnc_report.md",
        "report_json": out / "cnc_report.json",
        "part_stl": out / "cnc_part.stl",
        "access_ply": out / "cnc_access.ply",
    }
    paths["report_md"].write_text(to_markdown(result.report), encoding="utf-8")
    paths["report_json"].write_text(json.dumps(result.report.as_dict(), indent=2), encoding="utf-8")
    result.part_mesh.export(str(paths["part_stl"]))
    _write_ply(paths["access_ply"], result.sample_points, result.sample_states)
    return {k: str(v) for k, v in paths.items()}
