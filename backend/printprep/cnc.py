"""
meshforge :: 3-axis CNC preparation analysis.

Takes the repaired, millimeter-scaled mesh and answers the questions to settle
before opening CAM: does the part fit the stock, which way up should it go, which
surfaces can a given cutter not reach, and why not.

Method, per setup (one of six tool directions):
  1. Rasterize the part into a heightfield H seen along the tool axis. Triangles
     are sampled at cell centers and edges along their length, so a rib narrower
     than a cell still shows up as an obstacle.
  2. Find the lowest tip height at every tool position. Three things can stop the
     tip: the cutter touching the part, a wall taller than the flutes, and the
     holder touching the part.
  3. Sweep the cutter back over those positions. The result is the lowest surface
     the cutter can leave, and a surface sample above it is reachable.

No ray casting is involved: trimesh's ray queries need rtree, which is not a
dependency of this project.

This is a geometric pre-check. It emits no toolpaths or machine commands and says
nothing about forces, feeds, fixture strength or whether a job is safe to run.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

import numpy as np
import trimesh
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Verdicts. Deliberately no "safe" or "approved" value.
NOT_READY = "not_ready"
NEEDS_REVIEW = "needs_review"
NO_BLOCKERS = "no_blockers_found"

# Sample states, ordered by how far a sample got before something stopped it.
# When several setups fail on a sample, the highest state is the one reported,
# because it is the cheapest to fix.
OK, UNCERTAIN, UNDERCUT, WORKHOLDING, TOOL_RADIUS, FLUTE, HOLDER = range(7)
REASONS = {
    UNDERCUT: "undercut",
    WORKHOLDING: "workholding",
    TOOL_RADIUS: "tool_radius",
    FLUTE: "flute_length",
    HOLDER: "holder_clearance",
}

_N_SAMPLES = 20000
_CHUNK = 2_000_000            # (item, cell) pairs rasterized at once; bounds memory
_WALL_OFFSET_CELLS = 2.0      # look up walls this far outside the surface
_Z_SLACK_CELLS = 1.5          # height error allowed on steep faces, taken back off tool reach
_MIN_CELLS_PER_TOOL = 4.0     # below this the cutter's shape is not resolved
_MAX_CELLS_PER_TOOL = 64.0
_MAX_CELLS_PER_AXIS = 1500
_BLOCKED_ERROR_FRAC = 0.005   # unreachable area above this is an error, below it a warning
_UNCERTAIN_WARN_FRAC = 0.05
_MIN_SETUP_GAIN = 0.002       # stop adding setups that reach less new area than this
_SHARP_CORNER_DEG = 30.0

ASSUMPTIONS = [
    "All dimensions are millimeters; the scale applied to the source file is in scale_to_mm.",
    "The part is cut from a rectangular block aligned with the part frame, one tool direction per setup.",
    "One cutter is checked. Its shank is no wider than the cutter, and the holder is a cylinder.",
    "Workholding is modeled only as a band at the bottom of each setup that the tool may not enter. "
    "Clamps, vise jaws, fixtures and datum transfer between setups are not modeled.",
    "Stock around the part is assumed already cleared wherever the holder has to pass.",
    "Forces, deflection, chatter, feeds, speeds, material, finish, tolerances and machine travel are not checked.",
]


@dataclass
class CncConfig:
    """Everything in millimeters. Tool dimensions have no defaults on purpose: an
    assumed holder or flute length would make the clearance result meaningless."""
    tool_diameter_mm: float
    flute_length_mm: float
    stickout_mm: float                 # cutter tip to holder face
    holder_diameter_mm: float
    tool_shape: str = "flat"           # "flat" | "ball"
    stock_mm: tuple[float, float, float] | None = None
    stock_margin_mm: float = 1.0       # extra material required on every side
    clamp_height_mm: float = 3.0       # band at the bottom of each setup kept tool-free
    holder_clearance_mm: float = 1.0   # radial gap kept around the holder
    min_wall_mm: float = 1.0
    max_setups: int = 2
    tolerance_mm: float = 0.1
    resolution_mm: float | None = None  # heightfield cell; None = derived from tool and part
    frame: str = "auto"                # "auto": tightest bounding box, "file": keep file axes

    def __post_init__(self) -> None:
        positive = ["tool_diameter_mm", "flute_length_mm", "stickout_mm",
                    "holder_diameter_mm", "min_wall_mm", "tolerance_mm"]
        if self.resolution_mm is not None:
            positive.append("resolution_mm")
        for name in positive:
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be greater than 0, got {value}")
        for name in ("stock_margin_mm", "clamp_height_mm", "holder_clearance_mm"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be 0 or more, got {value}")
        if self.stock_mm is not None:
            if len(self.stock_mm) != 3 or not all(math.isfinite(s) and s > 0 for s in self.stock_mm):
                raise ValueError(f"stock_mm must be three positive lengths, got {self.stock_mm}")
        if self.stickout_mm < self.flute_length_mm:
            raise ValueError("stickout_mm must be at least flute_length_mm")
        if self.holder_diameter_mm < self.tool_diameter_mm:
            raise ValueError("holder_diameter_mm must be at least tool_diameter_mm")
        if self.tool_shape not in ("flat", "ball"):
            raise ValueError(f"tool_shape must be 'flat' or 'ball', got {self.tool_shape!r}")
        if self.frame not in ("auto", "file"):
            raise ValueError(f"frame must be 'auto' or 'file', got {self.frame!r}")
        if not 1 <= self.max_setups <= 6:
            raise ValueError(f"max_setups must be 1 to 6, got {self.max_setups}")


@dataclass
class Issue:
    severity: str      # "error" | "warning"
    code: str
    message: str
    action: str


@dataclass
class CncReport:
    verdict: str
    summary: str
    issues: list[Issue]
    part: dict[str, Any]
    stock: dict[str, Any]
    setups: list[dict[str, Any]]       # in the recommended order
    coverage: dict[str, Any]
    blocked_regions: list[dict[str, Any]]
    config: CncConfig
    assumptions: list[str] = field(default_factory=lambda: list(ASSUMPTIONS))

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class CncResult:
    report: CncReport
    part_mesh: trimesh.Trimesh         # part frame: every coordinate in the report refers to it
    sample_points: np.ndarray          # (N, 3), part frame
    sample_states: np.ndarray          # (N,), combined over the recommended setups


# ---------------------------------------------------------------------------
# Part frame, sampling, stock
# ---------------------------------------------------------------------------

def _part_frame(mesh: trimesh.Trimesh, frame: str, cfg: CncConfig) -> tuple[np.ndarray, str]:
    """4x4 transform into the part frame (min corner at the origin) and its source."""
    verts = np.asarray(mesh.vertices, dtype=float)
    rot, source = np.eye(3), "file axes"
    if frame == "auto":
        try:
            to_origin, _ = trimesh.bounds.oriented_bounds(mesh)
            cand = np.array(to_origin[:3, :3], dtype=float)
            if np.linalg.det(cand) < 0:
                cand[2] *= -1.0
            # Keep the file's axes unless turning the part clearly saves stock.
            raw, turned = np.ptp(verts, axis=0), np.ptp(verts @ cand.T, axis=0)
            fits_raw = _check_stock(raw, cfg)["fits"]
            fits_turned = _check_stock(turned, cfg)["fits"]
            if fits_turned and not fits_raw or (fits_raw == fits_turned and np.prod(turned) < 0.98 * np.prod(raw)):
                rot, source = cand, "minimum bounding box"
        except Exception as exc:  # degenerate hull: the file axes are still valid
            source = f"file axes (bounding-box search failed: {type(exc).__name__})"
    transform = np.eye(4)
    transform[:3, :3] = rot
    transform[:3, 3] = -(verts @ rot.T).min(axis=0)
    return transform, source


def _sample_surface(mesh: trimesh.Trimesh, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded, area-stratified surface samples. Each stands for area / n."""
    areas = np.asarray(mesh.area_faces, dtype=float)
    cum = np.cumsum(areas)
    rng = np.random.default_rng(42)
    picks = (np.arange(n) + rng.random(n)) / n * cum[-1]
    idx = np.minimum(np.searchsorted(cum, picks, side="right"), len(areas) - 1)
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    weights = np.column_stack([1 - r1, r1 * (1 - r2), r1 * r2])
    points = np.einsum("ij,ijk->ik", weights, np.asarray(mesh.triangles)[idx])
    return points, np.asarray(mesh.face_normals)[idx]


def _check_stock(extents: np.ndarray, cfg: CncConfig) -> dict[str, Any]:
    """Compare the part plus margin with the block, trying every axis assignment."""
    need = extents + 2 * cfg.stock_margin_mm
    out: dict[str, Any] = {
        "minimum_block_mm": need.round(2).tolist(),
        "margin_per_side_mm": cfg.stock_margin_mm,
        "given_mm": None,
        "fits": None,
    }
    if cfg.stock_mm is None:
        return out
    # Matching smallest to smallest is optimal, so it decides all permutations.
    block = np.empty(3)
    block[np.argsort(need)] = np.sort(np.asarray(cfg.stock_mm, dtype=float))
    spare = block - need
    out.update({
        "given_mm": list(cfg.stock_mm),
        "fits": bool((spare >= -1e-6).all()),
        "block_along_part_xyz_mm": block.round(2).tolist(),
        "spare_along_part_xyz_mm": spare.round(2).tolist(),
    })
    return out


# ---------------------------------------------------------------------------
# Heightfield
# ---------------------------------------------------------------------------

def _chunks(counts: np.ndarray) -> Iterator[tuple[int, int]]:
    """Split items into runs whose counts add up to about _CHUNK."""
    cum = np.cumsum(counts)
    start = 0
    while start < len(counts):
        base = cum[start - 1] if start else 0
        stop = max(int(np.searchsorted(cum, base + _CHUNK, side="right")), start + 1)
        yield start, stop
        start = stop


def _expand(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For counts [2, 3] return owners [0,0,1,1,1] and positions [0,1,0,1,2]."""
    owner = np.repeat(np.arange(len(counts)), counts)
    first = np.cumsum(counts) - counts
    return owner, np.arange(len(owner)) - first[owner]


def _rasterize(verts: np.ndarray, faces: np.ndarray, edges: np.ndarray,
               origin: np.ndarray, shape: tuple[int, int], res: float) -> np.ndarray:
    """Highest z per cell, looking down -Z. Cells the part does not cover are -inf."""
    height = np.full(shape[0] * shape[1], -np.inf)

    # Edges, every half cell. Catches ribs and walls that miss all cell centers.
    a, b = verts[edges[:, 0]], verts[edges[:, 1]]
    counts = np.ceil(np.linalg.norm((b - a)[:, :2], axis=1) / (0.5 * res)).astype(int) + 2
    for s, e in _chunks(counts):
        owner, k = _expand(counts[s:e])
        t = (k / (counts[s:e][owner] - 1))[:, None]
        p = a[s:e][owner] * (1 - t) + b[s:e][owner] * t
        ij = np.floor((p[:, :2] - origin) / res).astype(int)
        np.maximum.at(height, ij[:, 0] * shape[1] + ij[:, 1], p[:, 2])

    # Triangles, at the cell centers they cover.
    tri = verts[faces]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    keep = np.abs(det) > 1e-12      # vertical faces have no projection; edges cover them
    tri, e1, e2, det = tri[keep], e1[keep], e2[keep], det[keep]
    lo = np.ceil((tri[:, :, :2].min(axis=1) - origin) / res - 0.5).astype(int)
    hi = np.floor((tri[:, :, :2].max(axis=1) - origin) / res - 0.5).astype(int)
    span = np.clip(hi - lo + 1, 0, None)
    zmax = tri[:, :, 2].max(axis=1)
    counts = span[:, 0] * span[:, 1]
    for s, e in _chunks(counts):
        owner, k = _expand(counts[s:e])
        owner = owner + s
        i = lo[owner, 0] + k // span[owner, 1]
        j = lo[owner, 1] + k % span[owner, 1]
        dx = origin[0] + (i + 0.5) * res - tri[owner, 0, 0]
        dy = origin[1] + (j + 0.5) * res - tri[owner, 0, 1]
        u = (dx * e2[owner, 1] - dy * e2[owner, 0]) / det[owner]
        v = (e1[owner, 0] * dy - e1[owner, 1] * dx) / det[owner]
        inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        o = owner[inside]
        z = tri[o, 0, 2] + u[inside] * e1[o, 2] + v[inside] * e2[o, 2]
        np.maximum.at(height, i[inside] * shape[1] + j[inside], np.minimum(z, zmax[o]))
    return height.reshape(shape)


def _disc_max(height: np.ndarray, radius_cells: float) -> np.ndarray:
    """Maximum over a disc, built from 1D row filters so large holders stay cheap."""
    rows, cols = height.shape
    floor = float(height.min())
    out = height.copy()
    for d in range(min(int(radius_cells), rows - 1) + 1):
        half = min(int(math.sqrt(radius_cells ** 2 - d ** 2)), cols - 1)
        row = ndimage.maximum_filter1d(height, size=2 * half + 1, axis=1,
                                       mode="constant", cval=floor)
        np.maximum(out[:rows - d], row[d:], out=out[:rows - d])
        np.maximum(out[d:], row[:rows - d], out=out[d:])
    return out


def _cutter(cfg: CncConfig, res: float) -> tuple[np.ndarray, np.ndarray]:
    """(footprint, structure) of the cutter for scipy's grey morphology. The
    structure is minus the height of the cutter's underside above its tip."""
    radius = cfg.tool_diameter_mm / 2
    k = int(radius / res)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    dist = np.hypot(xx, yy) * res
    footprint = dist <= radius
    structure = np.zeros(dist.shape)
    if cfg.tool_shape == "ball":
        structure = np.where(
            footprint, np.sqrt(np.clip(radius ** 2 - dist ** 2, 0, None)) - radius, 0.0)
    return footprint, structure


def _choose_resolution(extents: np.ndarray, cfg: CncConfig) -> float:
    longest = float(extents.max())
    if cfg.resolution_mm is not None:
        res = cfg.resolution_mm
        if longest / res > _MAX_CELLS_PER_AXIS or cfg.tool_diameter_mm / res > _MAX_CELLS_PER_TOOL:
            limit = max(longest / _MAX_CELLS_PER_AXIS, cfg.tool_diameter_mm / _MAX_CELLS_PER_TOOL)
            raise ValueError(f"resolution_mm={res} is too fine for this part and tool; "
                             f"use at least {limit:.4f}")
        return res
    return max(min(cfg.tool_diameter_mm / 8, longest / 100),
               max(longest / _MAX_CELLS_PER_AXIS,
                   min(longest / 400, cfg.tool_diameter_mm / _MIN_CELLS_PER_TOOL)),
               cfg.tool_diameter_mm / _MAX_CELLS_PER_TOOL)


class _Setup:
    """The part seen along one tool direction. Local +Z points at the spindle."""

    def __init__(self, part: trimesh.Trimesh, axis: int, sign: int,
                 cfg: CncConfig, res: float) -> None:
        self.name = f"{'+' if sign > 0 else '-'}{'XYZ'[axis]}"
        self.basis = np.zeros((3, 3))        # rows: local x, y, z; right-handed
        self.basis[0, (axis + 1) % 3] = 1
        self.basis[1, (axis + 2) % 3] = sign
        self.basis[2, axis] = sign
        self.direction = self.basis[2]
        self.res, self.tolerance = res, cfg.tolerance_mm

        verts = np.asarray(part.vertices) @ self.basis.T
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        self.extents = hi - lo
        radius = cfg.tool_diameter_mm / 2
        pad = int(math.ceil(radius / res)) + 4
        # The odd fraction keeps walls at round dimensions off the cell borders, where
        # rounding would decide which cell a wall and its neighbors fall in.
        self.origin = lo[:2] - (pad + 0.37) * res
        shape = tuple(int(n) for n in np.ceil(self.extents[:2] / res).astype(int) + 2 * pad + 1)
        raster = _rasterize(verts, np.asarray(part.faces), np.asarray(part.edges_unique),
                            self.origin, shape, res)
        self.top = np.where(np.isfinite(raster), raster, lo[2])
        self.top_near = ndimage.minimum_filter(self.top, size=3, mode="nearest")
        self.clamp_z = lo[2] + cfg.clamp_height_mm
        obstacle = np.maximum(self.top, self.clamp_z)

        # Steep faces are compared with up to this much height slack, so shorten
        # the tool by the same amount to keep the reach limits conservative.
        self.slack = _Z_SLACK_CELLS * res
        # Every tool position that can cut a wall sample has to see that wall, so both
        # discs extend past the cutter by more than the wall lookup offset.
        beside_wall = radius / res + _WALL_OFFSET_CELLS + 1.5
        holder = (cfg.holder_diameter_mm / 2 + cfg.holder_clearance_mm) / res
        self.flute_top = _disc_max(obstacle, beside_wall)
        self.holder_top = _disc_max(obstacle, max(holder + 1.5, beside_wall))

        footprint, structure = _cutter(cfg, res)

        def swept(tip: np.ndarray) -> np.ndarray:
            return ndimage.grey_erosion(tip, footprint=footprint, structure=structure, mode="nearest")

        tip = ndimage.grey_dilation(obstacle, footprint=footprint, structure=structure, mode="nearest")
        self.cut_radius = swept(tip)
        tip = np.maximum(tip, self.flute_top - max(cfg.flute_length_mm - self.slack, 0.0))
        self.cut_flute = swept(tip)
        tip = np.maximum(tip, self.holder_top - max(cfg.stickout_mm - self.slack, 0.0))
        self.cut_all = swept(tip)
        self.cut_near = ndimage.minimum_filter(self.cut_all, size=3, mode="nearest")

    def _cells(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ij = np.floor((xy - self.origin) / self.res).astype(int)
        return (np.clip(ij[:, 0], 0, self.top.shape[0] - 1),
                np.clip(ij[:, 1], 0, self.top.shape[1] - 1))

    def visible(self, points: np.ndarray) -> np.ndarray:
        """True where nothing lies above the (part-frame) point."""
        p = points @ self.basis.T
        return self.top[self._cells(p[:, :2])] <= p[:, 2] + self.tolerance

    def classify(self, points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """State per sample, and the reach (mm) that flute- or holder-limited ones need."""
        p, n = points @ self.basis.T, normals @ self.basis.T
        z = p[:, 2]
        horizontal = np.linalg.norm(n[:, :2], axis=1)
        slope = np.minimum(horizontal / np.maximum(n[:, 2], 1e-6), 1.0)
        limit = z + self.tolerance + self.slack * slope
        # A wall sample sits on a cell boundary; read the open side of it.
        cell = self._cells(p[:, :2] + n[:, :2] * _WALL_OFFSET_CELLS * self.res)

        facing = n[:, 2] > -0.02
        in_clamp = z + self.tolerance < self.clamp_z
        # A floor sample whose cell also holds the foot of a wall looks covered although
        # the next cell over is open. Hence UNCERTAIN first, and top_near for UNDERCUT.
        state = np.select(
            [
                facing & ~in_clamp & (self.cut_all[cell] <= limit),
                facing & ~in_clamp & (self.cut_near[cell] <= limit),
                ~facing | (self.top_near[cell] > limit),
                in_clamp,
                self.cut_radius[cell] > limit,
                self.cut_flute[cell] > limit,
            ],
            [OK, UNCERTAIN, UNDERCUT, WORKHOLDING, TOOL_RADIUS, FLUTE],
            default=HOLDER,
        )
        # A two-cell wall offset can skip a narrow overhang. If the nearer
        # outward cell disagrees, keep the sample out of the reachable tally.
        near_wall = self._cells(p[:, :2] + n[:, :2] * self.res)
        state[(state == OK) & (self.top[near_wall] > limit)] = UNCERTAIN
        reach = np.full(len(z), np.nan)
        for code, top in ((FLUTE, self.flute_top), (HOLDER, self.holder_top)):
            hit = state == code
            reach[hit] = top[cell][hit] - z[hit] + self.slack
        return state, reach


# ---------------------------------------------------------------------------
# Feature checks
# ---------------------------------------------------------------------------

def _thin_walls(points: np.ndarray, normals: np.ndarray, area: float,
                limit: float) -> dict[str, Any]:
    """Find opposing surface samples closer than `limit` with material between them."""
    out: dict[str, Any] = {"limit_mm": limit, "fraction": 0.0, "thinnest_mm": None, "at_mm": None}
    # Thin the samples to about limit/2 apart so 64 neighbors span the search radius.
    n = int(min(len(points), max(area / (0.5 * limit) ** 2, 500)))
    pick = np.random.default_rng(42).permutation(len(points))[:n]
    p, nrm = points[pick], normals[pick]
    lateral_max = 1.5 * math.sqrt(area / n)
    _, idx = cKDTree(p).query(p, k=min(64, n), distance_upper_bound=math.hypot(limit, lateral_max))
    found = idx < n                     # the tree returns n for "no neighbor"
    idx = np.where(found, idx, 0)
    delta = p[:, None, :] - p[idx]
    depth = np.einsum("ijk,ik->ij", delta, nrm)   # positive: neighbor is behind the surface
    lateral = np.sqrt(np.clip((delta ** 2).sum(axis=2) - depth ** 2, 0, None))
    opposed = np.einsum("ijk,ik->ij", nrm[idx], nrm) < -0.9
    hit = found & opposed & (depth > 0.01) & (depth < limit) & (lateral <= lateral_max)
    thickness = np.where(hit, depth, np.inf).min(axis=1)
    thin = np.isfinite(thickness)
    if thin.sum() >= 3:
        at = int(np.argmin(thickness))
        out.update(fraction=round(float(thin.mean()), 5),
                   thinnest_mm=round(float(thickness[at]), 3),
                   at_mm=p[at].round(2).tolist())
    return out


def _sharp_internal_corners(part: trimesh.Trimesh, setups: list[_Setup],
                            cfg: CncConfig, res: float) -> dict[str, Any]:
    """Concave edges that a round cutter leaves a radius in, from every chosen setup."""
    out: dict[str, Any] = {"count": 0, "total_length_mm": 0.0, "longest_at_mm": None}
    pairs = np.asarray(part.face_adjacency)
    if len(pairs) == 0:
        return out
    sharp = (~np.asarray(part.face_adjacency_convex, dtype=bool)
             & (np.asarray(part.face_adjacency_angles) > math.radians(_SHARP_CORNER_DEG)))
    if not sharp.any():
        return out
    ends = np.asarray(part.vertices)[np.asarray(part.face_adjacency_edges)[sharp]]
    n1, n2 = (np.asarray(part.face_normals)[pairs[sharp, i]] for i in (0, 1))
    mid = ends.mean(axis=1)
    length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    cuttable = np.zeros(len(mid), dtype=bool)
    if cfg.tool_shape == "flat":
        # A flat cutter makes a crisp edge only where a floor square to the tool
        # meets a wall, and only if the tool can get down to it.
        out_dir = n1 + n2
        out_dir /= np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-9)
        probe = mid + out_dir * 3 * res
        for s in setups:
            d1, d2 = n1 @ s.direction, n2 @ s.direction
            floor_and_wall = ((d1 > 0.985) & (d2 > -0.02)) | ((d2 > 0.985) & (d1 > -0.02))
            cuttable |= floor_and_wall & s.visible(probe)
    left = ~cuttable
    if left.any():
        longest = int(np.argmax(np.where(left, length, -1.0)))
        out.update(count=int(left.sum()), total_length_mm=round(float(length[left].sum()), 2),
                   longest_at_mm=mid[longest].round(2).tolist())
    return out


def _regions(points: np.ndarray, states: np.ndarray, area_each: float) -> list[dict[str, Any]]:
    """Group blocked samples into connected patches, largest first."""
    regions = []
    radius = 2.5 * math.sqrt(area_each)
    for code, reason in REASONS.items():
        p = points[states == code]
        if len(p) < 3:
            continue
        links = cKDTree(p).query_pairs(radius, output_type="ndarray")
        graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(len(p),) * 2)
        n, labels = connected_components(graph, directed=False)
        for k in range(n):
            q = p[labels == k]
            if len(q) < 3:
                continue
            regions.append({
                "reason": reason,
                "area_mm2": round(len(q) * area_each, 2),
                "center_mm": q.mean(axis=0).round(2).tolist(),
                "min_mm": q.min(axis=0).round(2).tolist(),
                "max_mm": q.max(axis=0).round(2).tolist(),
            })
    regions.sort(key=lambda r: -r["area_mm2"])
    return regions[:12]


# ---------------------------------------------------------------------------
# Setup selection
# ---------------------------------------------------------------------------

def _pick_setups(states: np.ndarray, max_setups: int) -> list[int]:
    """Greedy: repeatedly take the direction that reaches the most new surface."""
    value = np.where(states == OK, 1.0, np.where(states == UNCERTAIN, 0.5, 0.0))
    best = np.zeros(states.shape[1])
    chosen: list[int] = []
    while len(chosen) < max_setups:
        gains = np.maximum(value - best, 0).mean(axis=1)
        k = int(np.argmax(gains))
        if chosen and gains[k] < _MIN_SETUP_GAIN:
            break
        chosen.append(k)
        best = np.maximum(best, value[k])
    return chosen


def _combine(states: np.ndarray) -> np.ndarray:
    """Best outcome per sample over several setups (rows)."""
    return np.where((states == OK).any(axis=0), OK,
                    np.where((states == UNCERTAIN).any(axis=0), UNCERTAIN, states.max(axis=0)))


# ---------------------------------------------------------------------------
# Issues
# ---------------------------------------------------------------------------

def _reach_text(reach: np.ndarray, states: np.ndarray, combined: np.ndarray, code: int) -> str:
    """Tool length that would clear the worst sample, given its easiest setup."""
    hit = combined == code
    need = np.where(states[:, hit] == code, reach[:, hit], np.inf).min(axis=0)
    return f"{float(need.max()):.1f} mm"


def _blocked_issues(states: np.ndarray, reach: np.ndarray, combined: np.ndarray,
                    area: float, cfg: CncConfig) -> list[Issue]:
    issues = []
    for code, reason in REASONS.items():
        frac = float((combined == code).mean())
        if frac == 0:
            continue
        if code == UNDERCUT:
            what = "face away from, or sit underneath other geometry in, every chosen setup"
            action = ("Add a setup if one is suggested, otherwise split the part, remove the undercut, "
                      "or plan a T-slot cutter or a 4/5-axis operation.")
        elif code == WORKHOLDING:
            what = f"lie in the {cfg.clamp_height_mm:g} mm workholding band at the bottom of a setup"
            action = ("Add an opposite setup, or hold the part by extra stock below it and lower the "
                      "clamp height to match.")
        elif code == TOOL_RADIUS:
            what = f"are in gaps or corners too tight for a {cfg.tool_diameter_mm:g} mm {cfg.tool_shape} cutter"
            action = "Use a smaller cutter for these regions, or widen the gap or corner radius."
        elif code == FLUTE:
            what = f"are beside walls taller than the {cfg.flute_length_mm:g} mm flutes"
            action = (f"Use about {_reach_text(reach, states, combined, code)} of flute length "
                      "(or a necked-down shank), or approach from another side.")
        else:
            what = "cannot be reached without the holder touching the part"
            action = (f"Use about {_reach_text(reach, states, combined, code)} of stickout, "
                      "a slimmer holder, or approach from another side.")
        severity = "error" if frac > _BLOCKED_ERROR_FRAC else "warning"
        issues.append(Issue(severity, reason,
                            f"{frac:.1%} of the surface (about {frac * area:.0f} mm2) {what}.", action))
    return issues


def _geometry_issues(part: dict[str, Any], stock: dict[str, Any], cfg: CncConfig,
                     repair_report: Any) -> list[Issue]:
    issues = []
    if not part["watertight"]:
        issues.append(Issue(
            "error", "open_mesh", "The mesh is still open after repair, so inside and outside are ambiguous.",
            "Fix the source model or remesh it, then run this again."))
    if repair_report is not None and repair_report.holes_filled:
        issues.append(Issue(
            "warning", "repaired_holes",
            "Repair closed holes with flat patches. Those surfaces are invented, not designed.",
            "Compare repaired.stl with the source model before machining any patched area."))
    if part["bodies"] > 1:
        issues.append(Issue(
            "warning", "multiple_bodies",
            f"The mesh has {part['bodies']} separate bodies, analyzed here as one fixed arrangement.",
            "Run each body on its own, or join them, unless they really come out of one block."))
    longest = max(part["extents_mm"])
    if longest < 1 or longest > 2000:
        issues.append(Issue(
            "warning", "suspicious_size", f"The longest side is {longest:g} mm.",
            "Check that the source units are right."))
    if stock["fits"] is False:
        short = [f"{axis} by {-s:.2f} mm"
                 for axis, s in zip("XYZ", stock["spare_along_part_xyz_mm"]) if s < 0]
        issues.append(Issue(
            "error", "stock_too_small",
            f"The block is too small along part {', '.join(short) or 'at least one axis'}, "
            f"including {cfg.stock_margin_mm:g} mm margin per side.",
            "Use a block of at least {:g} x {:g} x {:g} mm, reduce the margin, or split the part.".format(
                *stock["minimum_block_mm"])))
    elif stock["fits"] is None:
        issues.append(Issue(
            "warning", "stock_not_given", "No stock size was given, so stock fit was not checked.",
            "Pass the block size; the minimum is {:g} x {:g} x {:g} mm.".format(*stock["minimum_block_mm"])))
    return issues


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_part(mesh: trimesh.Trimesh, cfg: CncConfig, repair_report: Any = None) -> CncResult:
    """Analyze a millimeter-scaled mesh for 3-axis machining. Does not modify it.

    `repair_report` is the RepairReport from repair.process, if there is one; it
    is used to warn about surfaces that repair made up and to record the scale.
    """
    if len(mesh.faces) == 0 or not np.isfinite(mesh.vertices).all():
        raise ValueError("mesh is empty or has non-finite vertices")
    transform, frame_source = _part_frame(mesh, cfg.frame, cfg)
    part = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices) @ transform[:3, :3].T + transform[:3, 3],
        faces=np.asarray(mesh.faces), process=False)
    extents = np.ptp(np.asarray(part.vertices), axis=0)
    area = float(part.area)
    if extents.min() <= 0 or area <= 0:
        raise ValueError(f"mesh has no thickness along at least one axis: extents {extents.tolist()} mm")

    res = _choose_resolution(extents, cfg)
    points, normals = _sample_surface(part, _N_SAMPLES)
    setups = [_Setup(part, axis, sign, cfg, res) for axis, sign in
              ((2, 1), (2, -1), (0, 1), (0, -1), (1, 1), (1, -1))]
    classified = [s.classify(points, normals) for s in setups]
    states = np.array([c[0] for c in classified])
    reach = np.array([c[1] for c in classified])

    chosen = _pick_setups(states, cfg.max_setups)
    combined = _combine(states[chosen])
    blocked = combined >= UNDERCUT
    blocked_frac = float(blocked.mean())
    uncertain_frac = float((combined == UNCERTAIN).mean())
    with_all = float((_combine(states) >= UNDERCUT).mean())

    watertight = bool(part.is_watertight)
    part_info: dict[str, Any] = {
        "extents_mm": extents.round(3).tolist(),
        "surface_area_mm2": round(area, 2),
        "volume_mm3": round(float(part.volume), 2) if watertight else None,
        "watertight": watertight,
        "bodies": int(part.body_count),
        "scale_to_mm": repair_report.scaled_by if repair_report is not None else None,
        "frame": frame_source,
        "transform_from_repaired": transform.round(8).tolist(),
    }
    stock = _check_stock(extents, cfg)
    thin = _thin_walls(points, normals, area, cfg.min_wall_mm)
    corners = _sharp_internal_corners(part, [setups[k] for k in chosen], cfg, res)

    setup_info = []
    for order, k in enumerate(chosen, start=1):
        s = setups[k]
        setup_info.append({
            "order": order,
            "tool_comes_from": s.name,
            "direction_in_repaired_stl": (s.direction @ transform[:3, :3]).round(5).tolist(),
            "part_footprint_mm": s.extents[:2].round(2).tolist(),
            "part_height_mm": round(float(s.extents[2]), 2),
            "reachable_alone": round(float((states[k] == OK).mean()), 4),
            "reachable_so_far": round(float((_combine(states[chosen[:order]]) == OK).mean()), 4),
        })

    issues = _geometry_issues(part_info, stock, cfg, repair_report)
    issues += _blocked_issues(states[chosen], reach[chosen], combined, area, cfg)
    if blocked_frac - with_all > _MIN_SETUP_GAIN:
        everything = _pick_setups(states, 6)
        extra = [setups[k].name for k in everything if k not in chosen]
        issues.append(Issue(
            "warning", "more_setups_help",
            f"Unreachable area would drop from {blocked_frac:.1%} to {with_all:.1%} with more setups.",
            f"Raise the setup limit above {cfg.max_setups}. Directions worth adding: "
            f"{', '.join(extra) or 'see the other sides of the part'}."))
    if uncertain_frac > _UNCERTAIN_WARN_FRAC:
        issues.append(Issue(
            "warning", "uncertain_area",
            f"{uncertain_frac:.1%} of the surface looks unreachable, but the next {res:.3g} mm grid cell is "
            "reachable, so the grid cannot settle it.",
            "Rerun with a finer resolution, or check these areas in CAM."))
    if cfg.tool_diameter_mm / res < _MIN_CELLS_PER_TOOL - 1e-9:
        issues.append(Issue(
            "error", "coarse_grid",
            f"The {res:.3g} mm grid is too coarse to resolve a {cfg.tool_diameter_mm:g} mm cutter.",
            f"Set the resolution to {cfg.tool_diameter_mm / 8:.3g} mm, or the finest the part size allows."))
    deepest = max(float(setups[k].extents[2]) for k in chosen) - cfg.clamp_height_mm
    if deepest > cfg.stickout_mm:
        issues.append(Issue(
            "warning", "deep_profile",
            f"Cutting the full outside profile goes {deepest:.1f} mm deep, past the {cfg.stickout_mm:g} mm stickout.",
            f"Clear the surrounding stock at least {cfg.holder_diameter_mm / 2 + cfg.holder_clearance_mm:g} mm "
            "from the tool axis so the holder can descend, or use a longer tool."))
    if thin["thinnest_mm"] is not None:
        issues.append(Issue(
            "warning", "thin_walls",
            f"{thin['fraction']:.1%} of the surface belongs to walls thinner than {cfg.min_wall_mm:g} mm "
            f"(thinnest found: {thin['thinnest_mm']:g} mm at {thin['at_mm']}).",
            "Thicken them, or plan support and light finishing passes; thin walls deflect under the cutter."))
    if corners["total_length_mm"] > 0.25 * cfg.tool_diameter_mm:
        issues.append(Issue(
            "warning", "sharp_internal_corners",
            f"{corners['count']} internal edges ({corners['total_length_mm']:g} mm in total) are sharper than "
            f"this cutter can leave them, the longest near {corners['longest_at_mm']}.",
            f"Add an internal radius above {cfg.tool_diameter_mm / 2:g} mm or a relief cut, or accept the leftover radius."))
    issues.sort(key=lambda i: i.severity != "error")

    n_errors = sum(i.severity == "error" for i in issues)
    verdict = NOT_READY if n_errors else NEEDS_REVIEW if issues else NO_BLOCKERS
    summary = (
        f"{len(chosen)} setup(s), tool from {', '.join(setups[k].name for k in chosen)}: "
        f"{1 - blocked_frac - uncertain_frac:.1%} of the surface reachable, {uncertain_frac:.1%} uncertain, "
        f"{blocked_frac:.1%} unreachable. {n_errors} error(s), {len(issues) - n_errors} warning(s)."
    )
    coverage = {
        "reachable": round(1 - blocked_frac - uncertain_frac, 4),
        "uncertain": round(uncertain_frac, 4),
        "unreachable": round(blocked_frac, 4),
        "unreachable_with_all_six_directions": round(with_all, 4),
        "unreachable_by_reason": {
            reason: round(float((combined == code).mean()), 4) for code, reason in REASONS.items()},
        "grid_mm": round(res, 4),
        "samples": _N_SAMPLES,
        "area_per_sample_mm2": round(area / _N_SAMPLES, 4),
        "thin_walls": thin,
        "sharp_internal_corners": corners,
    }
    report = CncReport(
        verdict=verdict, summary=summary, issues=issues, part=part_info, stock=stock,
        setups=setup_info, coverage=coverage,
        blocked_regions=_regions(points, combined, area / _N_SAMPLES), config=cfg)
    return CncResult(report=report, part_mesh=part, sample_points=points, sample_states=combined)
