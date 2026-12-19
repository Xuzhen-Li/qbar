"""Concentric circular ancestry figure.

One ring per K, innermost to outermost as K increases. Rows of each
matrix are already in plot order. Column 0 of a Q row is the inner edge
of that ring, the same end of the bar that the rectangular figure treats
as the bottom.

A 22 degree opening is centered on ``start_angle_deg`` (12 o'clock by
default). K labels sit in that opening. When more than one group is
present, contiguous runs become sectors separated by ``gap_deg``.

The radial tree reads a dendrogram spec from ``order.py``:
``{"layers": [{"kind": "samples", "Z", "ranks"}, {"kind": "groups", "Z", "spans"}]}``.
Ranks and span ``start``/``end`` index the plot-order rows.

SVG, PDF, and PNG are written with the standard library, numpy, and
Pillow. The PDF assembler and embedded font come from ``plot_vector``.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .plot_static import hex_rgb, load_font, text_wh

# Opening that keeps K labels off the bars. Centered on start_angle_deg.
K_LABEL_GAP_DEG = 22.0

# Q slices at or below this are not drawn (angles, pie, tree).
SLIVER = 1e-6

# Ancestry mass at or below this is dropped, then the row is renormalized
# so a ring still fills [r_in, r_out] with no white outer gap.
PROP_DROP = 1e-4

# Adjacent samples share one arc when their radial interval matches within
# this fraction, or within PIXEL_SLIVER of the ring thickness. A further
# 0.75 px of radial drift (0.06 mm at 300 dpi) still extends that arc, so
# sub-pixel ADMIXTURE jitter does not become its own path.
MERGE_FRAC = 1e-3
PIXEL_SLIVER = 0.15
RADIAL_MERGE_PX = 0.75

# Polygonal step for short decorative arcs (tree, pie, sector ticks).
ARC_STEP_DEG = 2.0

# No SVG line, including a split path-data line, may reach this length.
SVG_LINE_BUDGET = 80_000

# Post-merge closed subpaths. Matches plot_vector.VECTOR_RECT_CAP.
CIRCULAR_VECTOR_CAP = 200_000

# Point sizes at this canvas width (178 mm at 300 dpi).
PUB_WIDTH = 2100.0

# Bang Wong, Nature Methods 2011, doi:10.1038/nmeth.1618, black omitted
# because it disappears on a dark core. The first eight fills are that
# deuteranopia-safe set, ordered so K=2 starts on blue versus orange
# rather than a red/green pair. Later fills follow Paul Tol's muted
# scheme (https://personal.sron.nl/~pault/), still off pure red and green.
CIRCULAR_PALETTE = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#CC79A7",  # reddish purple
    "#F0E442",  # yellow
    "#009E73",  # bluish green
    "#D55E00",  # vermillion
    "#332288",  # indigo
    "#88CCEE",  # cyan
    "#AA4499",  # purple
    "#44AA99",  # teal
    "#882255",  # wine
    "#DDCC77",  # sand
    "#117733",  # dark green
    "#999933",  # olive
    "#666666",  # grey
)

SUPERSAMPLE = 2

INK = "#1f2937"
TREE = "#1f2937"
HIGHLIGHT = "#9f1239"
PAPER = "#ffffff"
PIE_EMPTY = "#e5e7eb"

TREE_WIDTH = 1.35
ARC_WIDTH = 1.35
CORE_ARC_WIDTH = 3.6

_FONTS = {}


def write_circular_files(
    outdir: str | Path,
    *,
    ks: list[int],
    aligned: dict[int, np.ndarray],
    colors_by_k: dict[int, list[str]],
    groups: list[str] | None = None,
    group_order: list[str] | None = None,
    dendrogram: dict | None = None,
    core_group: str | None = None,
    column_labels_by_k: dict[int, list[str]] | None = None,
    vector: str = "both",
    png: bool = True,
    width: int = 1600,
    dpi: int = 300,
    start_angle_deg: float = 90.0,
    gap_deg: float = 1.5,
    title: str | None = None,
    vector_cap: int = CIRCULAR_VECTOR_CAP,
) -> list[Path]:
    """Write ``circular.svg``, ``circular.pdf``, and ``circular.png``.

    ``vector`` is ``off``, ``svg``, ``pdf``, or ``both``. ``png`` toggles
    the raster. The raster is drawn at twice ``width`` and downsampled
    with Lanczos. PDF pages use ``dpi`` so  ``width`` pixels match the PNG.

    ``aligned[k]`` has shape ``(n, k)`` in plot order. ``groups``, when
    given, has one label per row. ``group_order`` is a list of those labels
    and does not reorder rows. ``core_group`` must occur in ``groups``.
    With a core group and no dendrogram, the centre is that group's mean
    profile at the largest K. With both, the tree keeps the centre and the
    core sector is marked on the rim.

    ``column_labels_by_k`` draws a swatch legend for the highest listed K.
    Existing output files raise ``FileExistsError`` and are not replaced.
    ``colors_by_k`` is used as given. ``CIRCULAR_PALETTE`` is only the
    fallback for :func:`guard_circular_vector_run` and :func:`circular_palette`.
    Returns the paths that were written, SVG then PDF then PNG.

    When ``vector`` is ``svg``, ``pdf``, or ``both``, the merged-subpath
    budget is checked before the output directory is created.
    """
    if vector not in ("off", "svg", "pdf", "both"):
        raise ValueError("vector must be off, svg, pdf, or both")
    figure = _prepare(
        ks=ks,
        aligned=aligned,
        colors_by_k=colors_by_k,
        groups=groups,
        group_order=group_order,
        dendrogram=dendrogram,
        core_group=core_group,
        column_labels_by_k=column_labels_by_k,
        width=width,
        start_angle_deg=start_angle_deg,
        gap_deg=gap_deg,
        title=title,
    )
    if vector in ("svg", "pdf", "both"):
        guard_circular_vector_run(
            ks,
            aligned,
            vector,
            cap=vector_cap,
            groups=groups,
            group_order=group_order,
            colors_by_k=colors_by_k,
            width=figure.width,
            gap_deg=gap_deg,
            start_angle_deg=start_angle_deg,
            column_labels_by_k=column_labels_by_k,
            title=title,
            core_group=core_group,
            dendrogram=dendrogram,
            _figure=figure,
        )
    width = figure.width
    dpi = int(dpi)
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    folder = Path(outdir)
    folder.mkdir(parents=True, exist_ok=True)
    planned = []
    if vector in ("svg", "both"):
        planned.append(("svg", folder / "circular.svg"))
    if vector in ("pdf", "both"):
        planned.append(("pdf", folder / "circular.pdf"))
    if png:
        planned.append(("png", folder / "circular.png"))
    blocked = [path for _kind, path in planned if path.exists()]
    if blocked:
        names = ", ".join(str(path) for path in blocked)
        raise FileExistsError("circular output already exists: %s" % names)
    payloads = {}
    if any(kind == "svg" for kind, _path in planned):
        payloads["svg"] = _svg_bytes(figure)
    if any(kind == "pdf" for kind, _path in planned):
        payloads["pdf"] = _pdf_bytes(figure, dpi)
    if any(kind == "png" for kind, _path in planned):
        payloads["png"] = _png_bytes(figure, dpi)
    written = []
    for kind, path in planned:
        with open(path, "xb") as handle:
            handle.write(payloads[kind])
        written.append(path)
    return written


def circular_palette(k):
    """First ``k`` deuteranopia-safe fills from :data:`CIRCULAR_PALETTE`.

    ``write_circular_files`` does not call this. Pass the returned list in
    ``colors_by_k`` when you want it; a caller-supplied palette is kept.
    """
    count = int(k)
    if count < 1:
        raise ValueError("K must be >= 1")
    colors = list(CIRCULAR_PALETTE)
    hue = 15.0
    while len(colors) < count:
        colors.append(_hsl_hex(hue, 0.55, 0.40))
        hue = (hue + 137.508) % 360.0
    return colors[:count]


def circular_label_px(width, kind="group"):
    """Pixel size of a circular label at canvas ``width``.

    At ``width`` 2100 (178 mm at 300 dpi) the sizes are 8 pt for group and
    core labels, 7 pt for K-ring labels, 7.5 pt for the legend, and 10 pt
    for the title. Other widths scale in proportion.
    """
    points = {
        "group": 8.0,
        "k": 7.0,
        "legend": 7.5,
        "core": 8.0,
        "title": 10.0,
    }
    if kind not in points:
        raise ValueError("unknown circular label kind %r" % (kind,))
    return points[kind] * (300.0 / 72.0) * (float(width) / PUB_WIDTH)


def guard_circular_vector_run(
    ks,
    aligned,
    vector_mode,
    *,
    cap=CIRCULAR_VECTOR_CAP,
    groups=None,
    group_order=None,
    colors_by_k=None,
    width=1600,
    gap_deg=1.5,
    start_angle_deg=90.0,
    column_labels_by_k=None,
    title=None,
    core_group=None,
    dendrogram=None,
    _figure=None,
):
    """Refuse an SVG or PDF whose merged subpath count is above ``cap``.

    The count is taken after sliver dropping, renormalizing, and merging
    adjacent samples that share a colour and radial interval. ``vector_mode``
    ``off`` returns 0. Over-budget ``svg``, ``pdf``, and ``both`` raise
    ``SystemExit`` before any output file is created. ``write_circular_files``
    calls this before it creates the output directory.
    """
    if vector_mode in ("off", None):
        return 0
    if vector_mode not in ("svg", "pdf", "both"):
        raise SystemExit(
            "circular vector mode %r is not svg, pdf, or both. "
            "Pass --vector off for PNG only, or a smaller K range."
            % (vector_mode,)
        )
    if _figure is None:
        if colors_by_k is None:
            colors_by_k = {int(k): circular_palette(int(k)) for k in list(ks)}
        _figure = _prepare(
            ks=ks,
            aligned=aligned,
            colors_by_k=colors_by_k,
            groups=groups,
            group_order=group_order,
            dendrogram=dendrogram,
            core_group=core_group,
            column_labels_by_k=column_labels_by_k,
            width=width,
            start_angle_deg=start_angle_deg,
            gap_deg=gap_deg,
            title=title,
        )
    count = int(_figure.subpath_count)
    if count > int(cap):
        raise SystemExit(
            "circular vector figure has %d subpaths after merging, above the cap of %d. "
            "Pass --vector off for PNG only, or a smaller K range."
            % (count, int(cap))
        )
    return count


def _hsl_hex(hue, saturation, lightness):
    hue = hue % 360.0
    chroma = (1.0 - abs(2.0 * lightness - 1.0)) * saturation
    channel = chroma * (1.0 - abs((hue / 60.0) % 2.0 - 1.0))
    match = lightness - chroma / 2.0
    if hue < 60.0:
        red, green, blue = chroma, channel, 0.0
    elif hue < 120.0:
        red, green, blue = channel, chroma, 0.0
    elif hue < 180.0:
        red, green, blue = 0.0, chroma, channel
    elif hue < 240.0:
        red, green, blue = 0.0, channel, chroma
    elif hue < 300.0:
        red, green, blue = channel, 0.0, chroma
    else:
        red, green, blue = chroma, 0.0, channel
    return "#%02x%02x%02x" % (
        int(round((red + match) * 255.0)),
        int(round((green + match) * 255.0)),
        int(round((blue + match) * 255.0)),
    )


@dataclass
class _Span:
    color: str
    t0: float
    t1: float
    r_in: float
    r_out: float


@dataclass
class _Ring:
    k: int
    r0: float
    r1: float
    bounds: np.ndarray
    colors: list
    palette: np.ndarray
    chains: list = field(default_factory=list)


@dataclass
class _Sector:
    name: object
    t0: float
    t1: float
    core: bool


@dataclass
class _Text:
    x: float
    y: float
    text: str
    size: float
    color: str
    rot: float


@dataclass
class _Figure:
    width: int
    height: int
    cx: float
    cy: float
    start: float
    t_origin: float
    t0: np.ndarray
    t1: np.ndarray
    rings: list
    sectors: list
    grouped: bool
    r_arc: float
    tree: list = field(default_factory=list)
    pie: list = field(default_factory=list)
    pie_disc: tuple | None = None
    badge: tuple | None = None
    k_labels: list = field(default_factory=list)
    group_labels: list = field(default_factory=list)
    legend_title: _Text | None = None
    legend_rows: list = field(default_factory=list)
    title: _Text | None = None
    family: str = "sans-serif"
    subpath_count: int = 0
    legend_px: float = 13.0


def _prepare(
    *,
    ks,
    aligned,
    colors_by_k,
    groups,
    group_order,
    dendrogram,
    core_group,
    column_labels_by_k,
    width,
    start_angle_deg,
    gap_deg,
    title,
):
    ks, matrices, colors = _matrices(ks, aligned, colors_by_k)
    n = int(matrices[ks[0]].shape[0])
    labels = _labels(n, groups, group_order, core_group)
    if title is not None:
        title = str(title)
        if title == "":
            title = None
    width = int(width)
    if width < 200:
        raise ValueError("width must be at least 200")
    start = float(start_angle_deg)
    gap_deg = float(gap_deg)
    if not math.isfinite(start):
        raise ValueError("start_angle_deg must be finite")
    if not math.isfinite(gap_deg) or gap_deg < 0.0:
        raise ValueError("gap_deg must be a finite number >= 0")
    grouped = _distinct_count(labels) > 1
    legend = _legend(column_labels_by_k, ks, colors)
    layout = _frame(width, grouped, legend, title)
    t0, t1, sectors = _angles(labels, grouped, gap_deg, core_group)
    rings = _rings(ks, matrices, colors, layout, t0, t1)
    figure = _Figure(
        width=width,
        height=width,
        cx=layout["cx"],
        cy=layout["cy"],
        start=start,
        t_origin=start + K_LABEL_GAP_DEG / 2.0,
        t0=t0,
        t1=t1,
        rings=rings,
        sectors=sectors,
        grouped=grouped,
        r_arc=layout["r_arc"],
        family=_font_family(),
        subpath_count=sum(len(ring.chains) for ring in rings),
        legend_px=float(layout["fonts"]["legend"]),
    )
    _add_k_labels(figure, layout)
    _add_group_labels(figure, layout)
    _add_legend(figure, layout, legend)
    if title:
        figure.title = _Text(
            layout["cx"], layout["title_y"], title, float(layout["fonts"]["title"]), INK, 0.0,
        )
    has_tree = dendrogram is not None
    if has_tree:
        figure.tree = _tree_shapes(dendrogram, n, t0, t1, layout)
    if core_group is not None and not has_tree:
        _add_pie(figure, labels, core_group, matrices, colors, ks, layout)
    if core_group is not None and has_tree:
        _add_badge(figure)
    return figure


def _matrices(ks, aligned, colors_by_k):
    if isinstance(ks, (str, bytes)) or not isinstance(ks, (list, tuple)):
        raise TypeError("ks must be a list of K values")
    if not isinstance(aligned, dict):
        raise TypeError("aligned must be a dict of K to arrays")
    if not isinstance(colors_by_k, dict):
        raise TypeError("colors_by_k must be a dict of K to colour lists")
    order = []
    for item in ks:
        k = int(item)
        if k < 1:
            raise ValueError("K must be >= 1")
        order.append(k)
    if not order:
        raise ValueError("ks is empty")
    if len(set(order)) != len(order):
        raise ValueError("ks contains a duplicate K")
    matrices = {}
    colors = {}
    n = None
    for k in order:
        if k not in aligned:
            raise ValueError("aligned has no matrix for K=%d" % k)
        q = np.asarray(aligned[k], dtype=float)
        if q.ndim != 2 or q.shape[1] != k:
            raise ValueError("aligned[%d] must have shape (n, %d)" % (k, k))
        if n is None:
            n = int(q.shape[0])
        elif int(q.shape[0]) != n:
            raise ValueError("aligned matrices have different sample counts")
        if k not in colors_by_k:
            raise ValueError("colors_by_k has no colours for K=%d" % k)
        listed = list(colors_by_k[k])
        if len(listed) != k:
            raise ValueError("colors_by_k[%d] must contain %d colours" % (k, k))
        matrices[k] = q
        colors[k] = listed
    if not n:
        raise ValueError("aligned has no samples")
    return order, matrices, colors


def _labels(n, groups, group_order, core_group):
    if groups is None:
        if group_order is not None:
            raise ValueError("group_order was given but groups is missing")
        if core_group is not None:
            raise ValueError("core_group %r is not present in groups" % (core_group,))
        return [None] * n
    if isinstance(groups, (str, bytes)):
        raise TypeError("groups must be a list of labels, one per sample")
    labels = list(groups)
    if len(labels) != n:
        raise ValueError("groups has %d rows but the matrices have %d" % (len(labels), n))
    if group_order is not None:
        if isinstance(group_order, (str, bytes)) or not isinstance(group_order, (list, tuple)):
            raise TypeError("group_order must be a list of group names")
        present = set(labels)
        for name in group_order:
            if name not in present:
                raise ValueError("group_order name %r is not present in groups" % (name,))
    if core_group is not None and core_group not in labels:
        raise ValueError("core_group %r is not present in groups" % (core_group,))
    return labels


def _distinct_count(labels):
    seen = set()
    for label in labels:
        seen.add(label)
    return len(seen)


def _legend(column_labels_by_k, ks, colors):
    if column_labels_by_k is None:
        return None
    if not isinstance(column_labels_by_k, dict):
        raise TypeError("column_labels_by_k must be a dict of K to labels")
    candidates = [k for k in column_labels_by_k if k in colors]
    if not candidates:
        return None
    k = max(int(item) for item in candidates)
    names = list(column_labels_by_k[k])
    entries = []
    for index, color in enumerate(colors[k]):
        if index < len(names) and names[index] is not None and str(names[index]) != "":
            text = str(names[index])
        else:
            text = str(index + 1)
        entries.append((color, text))
    return k, entries


def _font(size):
    key = int(round(size))
    if key < 1:
        key = 1
    font = _FONTS.get(key)
    if font is None:
        font = load_font(key)
        _FONTS[key] = font
    return font


def _font_family():
    from .plot_static import FONT_CANDIDATES
    for path in FONT_CANDIDATES:
        if os.path.isfile(path):
            family, _style = ImageFont.truetype(path, 32).getname()
            return str(family).replace('"', "").replace("'", "")
    return "sans-serif"


def _text_size(size, text):
    return text_wh(_font(size), text)


def _type_px(width):
    return {
        kind: max(8.0, circular_label_px(width, kind))
        for kind in ("group", "k", "legend", "core", "title")
    }


def _frame(width, grouped, legend, title):
    fonts = _type_px(width)
    margin = max(14.0, fonts["group"] * 0.35)
    title_h = (fonts["title"] + 16.0) if title else 0.0
    legend_px = fonts["legend"]
    legend_w = 0.0
    legend_line = legend_px * 1.28
    if legend:
        _k, entries = legend
        longest = 0
        for _color, text in entries:
            longest = max(longest, _text_size(legend_px, text)[0])
        heading = _text_size(legend_px, "K=%d" % _k)[0]
        swatch = max(8.0, legend_px * 0.78)
        legend_w = 12.0 + swatch + 10.0 + max(longest, heading) + 18.0
        block = legend_line * (len(entries) + 1)
        if block > width - 2.0 * margin:
            legend_line = max(legend_px, (width - 2.0 * margin) / float(len(entries) + 1))
    left = margin
    right = width - margin - legend_w
    top = margin + title_h
    bottom = width - margin
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    r_max = min(cx - left, right - cx, cy - top, bottom - cy)
    label_room = 0.0
    if grouped:
        label_room = fonts["group"] + 18.0
    r_arc = r_max - label_room - 2.0
    r_ring_outer = r_arc - (8.0 if grouped else 4.0)
    if r_ring_outer < 48.0:
        raise ValueError("width is too small for this circular layout")
    return {
        "cx": cx,
        "cy": cy,
        "r_max": r_max,
        "r_arc": r_arc,
        "r_ring_outer": r_ring_outer,
        "legend_w": legend_w,
        "legend_line": legend_line,
        "legend_x": right + 8.0,
        "title_y": margin + (title_h / 2.0 if title_h else 0.0),
        "grouped": grouped,
        "fonts": fonts,
    }


def _angles(labels, grouped, gap_deg, core_group):
    n = len(labels)
    spans = []
    start = 0
    for index in range(1, n + 1):
        if index == n or labels[index] != labels[start]:
            spans.append((labels[start], start, index))
            start = index
    n_gap = (len(spans) - 1) if grouped and len(spans) > 1 else 0
    usable = 360.0 - K_LABEL_GAP_DEG - n_gap * gap_deg
    if usable <= 1.0:
        raise ValueError("angular gaps leave no room for samples")
    sample_w = usable / float(n)
    t = K_LABEL_GAP_DEG
    t0 = np.empty(n, dtype=np.float64)
    t1 = np.empty(n, dtype=np.float64)
    sectors = []
    for slot, (name, left, right) in enumerate(spans):
        if slot > 0 and n_gap:
            t += gap_deg
        sector_t0 = t
        for index in range(left, right):
            t0[index] = t
            t += sample_w
            t1[index] = t
        sectors.append(_Sector(name, sector_t0, t, name == core_group and name is not None))
    t1[-1] = 360.0
    if sectors:
        sectors[-1].t1 = 360.0
    return t0, t1, sectors


def _rings(ks, matrices, colors, layout, t0, t1):
    ascending = sorted(ks)
    n_rings = len(ascending)
    outer = layout["r_ring_outer"]
    gap_r = max(3.0, outer * 0.012)
    hole = outer * (0.42 if n_rings > 1 else 0.50)
    avail = outer - hole - gap_r * (n_rings - 1)
    thick = avail / float(n_rings)
    cap = outer * (0.16 if n_rings > 1 else 0.28)
    if thick > cap:
        thick = cap
    if thick < 4.0:
        raise ValueError("width is too small for %d rings" % n_rings)
    inner_edge = outer - n_rings * thick - (n_rings - 1) * gap_r
    layout["r_tree_outer"] = inner_edge - max(4.0, gap_r)
    layout["r_tree_inner"] = max(12.0, layout["r_tree_outer"] * 0.16)
    layout["ring_thick"] = thick
    drop = max(PROP_DROP, PIXEL_SLIVER / thick)
    step = max(MERGE_FRAC, PIXEL_SLIVER / thick)
    rings = []
    for slot, k in enumerate(ascending):
        r0 = inner_edge + slot * (thick + gap_r)
        r1 = r0 + thick
        bounds = _matrix_bounds(matrices[k], drop=drop, renormalize=True)
        snapped = _snap_bounds(bounds, step)
        palette = np.array([_rgb(item) for item in colors[k]], dtype=np.uint8)
        ring = _Ring(k, r0, r1, bounds, list(colors[k]), palette)
        ring.chains = _build_chains(snapped, ring.colors, t0, t1, r0, r1)
        rings.append(ring)
    return rings


def _matrix_bounds(q, drop=SLIVER, renormalize=False):
    vals = np.array(q, dtype=np.float64, copy=True)
    np.nan_to_num(vals, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if drop > 0.0:
        vals[vals <= drop] = 0.0
    if renormalize:
        totals = vals.sum(axis=1, keepdims=True)
        np.divide(vals, totals, out=vals, where=totals > 0)
    return np.cumsum(vals, axis=1)


def _snap_bounds(bounds, step):
    snapped = np.round(np.array(bounds, dtype=np.float64, copy=True) / step) * step
    np.clip(snapped, 0.0, 1.0, out=snapped)
    if snapped.shape[1] > 1:
        np.maximum.accumulate(snapped, axis=1, out=snapped)
    full = bounds[:, -1] >= 1.0 - 1e-8
    snapped[full, -1] = 1.0
    return snapped


def _build_chains(bounds, colors, t0, t1, r0, r1):
    """One chain per contiguous colour run inside a group sector.

    Samples that share the snapped radial interval extend a single arc.
    A group gap, or a sample that lacks the colour, starts a new chain.
    """
    n, k = bounds.shape
    height = r1 - r0
    chains = []
    for col in range(k):
        lo = bounds[:, col - 1] if col else np.zeros(n, dtype=np.float64)
        hi = bounds[:, col]
        chain = []
        for index in range(n):
            gap = index > 0 and (float(t0[index]) - float(t1[index - 1])) > 1e-4
            present = float(hi[index] - lo[index]) > 1e-6
            if gap and chain:
                chains.append(chain)
                chain = []
            if not present:
                if chain:
                    chains.append(chain)
                    chain = []
                continue
            rin = r0 + float(lo[index]) * height
            rout = r0 + float(hi[index]) * height
            if (
                chain
                and abs(chain[-1].r_in - rin) <= RADIAL_MERGE_PX
                and abs(chain[-1].r_out - rout) <= RADIAL_MERGE_PX
            ):
                chain[-1].t1 = float(t1[index])
            else:
                chain.append(_Span(
                    colors[col], float(t0[index]), float(t1[index]), rin, rout,
                ))
        if chain:
            chains.append(chain)
    return chains


def _intervals(bounds_row, r0, r1):
    """Visible radial intervals. Column 0 starts at the inner radius."""
    height = r1 - r0
    prev = 0.0
    found = []
    for column, bound in enumerate(bounds_row):
        lo = prev
        hi = float(bound)
        prev = hi
        vis_lo = 0.0 if lo < 0.0 else (1.0 if lo > 1.0 else lo)
        vis_hi = 0.0 if hi < 0.0 else (1.0 if hi > 1.0 else hi)
        if vis_hi - vis_lo <= SLIVER:
            continue
        found.append((column, r0 + vis_lo * height, r0 + vis_hi * height))
    return found


def _add_k_labels(figure, layout):
    thick = layout["ring_thick"]
    t_label = K_LABEL_GAP_DEG / 2.0
    ang = _math_of(figure, t_label)
    target = float(layout["fonts"]["k"])
    # 7 pt at 178 mm / 300 dpi (canvas width 2100). A crowded inner ring
    # may shrink, but not below that print size.
    floor = min(target, circular_label_px(figure.width, "k"))
    for ring in figure.rings:
        text = "K=%d" % ring.k
        radius = (ring.r0 + ring.r1) / 2.0
        chord = 2.0 * radius * math.sin(math.radians(K_LABEL_GAP_DEG * 0.42))
        size = target
        width_px, height_px = _text_size(size, text)
        while size > floor and (width_px > chord * 0.98 or height_px > thick * 0.98):
            size = max(floor, size - 0.5)
            width_px, height_px = _text_size(size, text)
        x, y = _xy(figure.cx, figure.cy, radius, ang)
        figure.k_labels.append(_Text(x, y, text, float(size), INK, 0.0))


def _add_group_labels(figure, layout):
    if not figure.grouped:
        return
    size = float(layout["fonts"]["group"])
    for sector in figure.sectors:
        text = str(sector.name)
        if text == "":
            continue
        mid = (sector.t0 + sector.t1) / 2.0
        ang = _math_of(figure, mid)
        rot = _upright(ang - 90.0)
        radius = figure.r_arc + 6.0 + size * 0.35
        limit = min(
            figure.cx, figure.cy, figure.width - figure.cx, figure.height - figure.cy,
        ) - 4.0
        if radius + size * 0.55 > limit:
            radius = max(figure.r_arc + 2.0, limit - size * 0.55)
        x, y = _xy(figure.cx, figure.cy, radius, ang)
        color = HIGHLIGHT if sector.core else INK
        figure.group_labels.append(_Text(x, y, text, size, color, rot))


def _add_legend(figure, layout, legend):
    if not legend:
        return
    k, entries = legend
    line = layout["legend_line"]
    x = layout["legend_x"]
    block = line * (len(entries) + 1)
    y = figure.cy - block / 2.0
    if y < 14.0:
        y = 14.0
    size = float(layout["fonts"]["legend"])
    figure.legend_title = _Text(x, y + line * 0.5, "K=%d" % k, size, INK, 0.0)
    swatch = max(8.0, size * 0.78)
    for index, (color, text) in enumerate(entries):
        row_y = y + line * (index + 1)
        figure.legend_rows.append((x, row_y, swatch, color, text))


def _tree_shapes(dendrogram, n, t0, t1, layout):
    if not isinstance(dendrogram, dict):
        raise ValueError("dendrogram must be a dict with a layers list")
    layers = dendrogram.get("layers") or []
    if isinstance(layers, (str, bytes)) or not isinstance(layers, (list, tuple)):
        raise TypeError("dendrogram layers must be a list")
    r_outer = float(layout["r_tree_outer"])
    r_inner = float(layout["r_tree_inner"])
    if r_outer <= r_inner + 1.0:
        return []
    shapes = []
    for layer in layers:
        if not isinstance(layer, dict) or "kind" not in layer or "Z" not in layer:
            raise ValueError("a dendrogram layer needs kind and Z")
        kind = layer["kind"]
        z = np.asarray(layer["Z"], dtype=float)
        if z.size == 0:
            z = np.zeros((0, 4), dtype=float)
        if z.ndim != 2 or z.shape[1] != 4:
            raise ValueError("dendrogram Z must have shape (n-1, 4)")
        if z.shape[0] == 0:
            continue
        if kind == "samples":
            if "ranks" not in layer:
                raise ValueError("a sample dendrogram layer needs ranks")
            ranks = [int(round(float(rank))) for rank in layer["ranks"]]
            if len(ranks) != z.shape[0] + 1:
                raise ValueError(
                    "sample dendrogram has %d leaves but Z implies %d"
                    % (len(ranks), z.shape[0] + 1)
                )
            leaf_t = []
            for rank in ranks:
                if rank < 0 or rank >= n:
                    raise ValueError("dendrogram rank %d is outside 0..%d" % (rank, n - 1))
                leaf_t.append((float(t0[rank]) + float(t1[rank])) / 2.0)
        elif kind == "groups":
            if "spans" not in layer:
                raise ValueError("a group dendrogram layer needs spans")
            spans = list(layer["spans"])
            if len(spans) != z.shape[0] + 1:
                raise ValueError(
                    "group dendrogram has %d leaves but Z implies %d"
                    % (len(spans), z.shape[0] + 1)
                )
            leaf_t = []
            for span in spans:
                left = int(span["start"])
                right = int(span["end"])
                if left < 0 or right > n or right <= left:
                    raise ValueError("dendrogram group span is outside the plotted samples")
                leaf_t.append((float(t0[left]) + float(t1[right - 1])) / 2.0)
        else:
            raise ValueError("dendrogram kind %r is not 'samples' or 'groups'" % (kind,))
        shapes.extend(_linkage_shapes(leaf_t, z, r_outer, r_inner))
    return shapes


def _linkage_shapes(leaf_t, z, r_outer, r_inner):
    n = len(leaf_t)
    if z.shape != (n - 1, 4):
        raise ValueError(
            "dendrogram Z has %d rows for %d leaves; expected %d"
            % (z.shape[0], n, n - 1)
        )
    ts = [0.0] * (2 * n - 1)
    hs = [0.0] * (2 * n - 1)
    for index, position in enumerate(leaf_t):
        ts[index] = float(position)
    finite = z[:, 2][np.isfinite(z[:, 2])]
    max_h = float(finite.max()) if finite.size else 0.0
    if max_h < 0.0:
        max_h = 0.0
    span = r_outer - r_inner

    def radius(height):
        # A flat or empty tree stays on the outer rim. No division by zero.
        if max_h <= 0.0 or span <= 0.0:
            return r_outer
        frac = float(height) / max_h
        if frac < 0.0:
            frac = 0.0
        elif frac > 1.0:
            frac = 1.0
        return r_outer - frac * span

    shapes = []
    for index in range(z.shape[0]):
        left = int(round(float(z[index, 0])))
        right = int(round(float(z[index, 1])))
        limit = n + index
        if left < 0 or right < 0 or left >= limit or right >= limit:
            raise ValueError("dendrogram Z refers to an unknown node")
        dist = float(z[index, 2])
        if not math.isfinite(dist):
            dist = 0.0
        node = n + index
        ts[node] = (ts[left] + ts[right]) / 2.0
        hs[node] = dist
        shapes.append((
            ts[left], radius(hs[left]), ts[right], radius(hs[right]), radius(dist),
        ))
    return shapes


def _add_pie(figure, labels, core_group, matrices, colors, ks, layout):
    k = max(ks)
    chosen = [index for index, label in enumerate(labels) if label == core_group]
    mean = np.mean(matrices[k][chosen], axis=0)
    bounds = _matrix_bounds(mean.reshape(1, -1))[0]
    total = float(bounds[-1]) if bounds.size else 0.0
    radius = max(18.0, layout["r_tree_outer"] * 0.78)
    figure.pie = []
    if total <= SLIVER:
        figure.pie.append((0.0, 360.0, radius, PIE_EMPTY))
    else:
        prev = 0.0
        for column, bound in enumerate(bounds):
            lo = prev / total
            hi = float(bound) / total
            prev = float(bound)
            if hi - lo <= SLIVER:
                continue
            figure.pie.append((lo * 360.0, hi * 360.0, radius, colors[k][column]))
    name = str(core_group)
    size = float(layout["fonts"]["core"])
    while size > 8.0 and _text_size(size, name)[0] > radius * 1.25:
        size -= 0.5
    text_w, text_h = _text_size(size, name)
    disc_r = min(radius * 0.72, max(text_w, text_h) * 0.62 + 3.0)
    figure.pie_disc = (figure.cx, figure.cy, disc_r, name, float(size))


def _add_badge(figure):
    cores = [sector for sector in figure.sectors if sector.core]
    if not cores:
        return
    sector = max(cores, key=lambda item: item.t1 - item.t0)
    mid = (sector.t0 + sector.t1) / 2.0
    ang = _math_of(figure, mid)
    x, y = _xy(figure.cx, figure.cy, figure.r_arc, ang)
    figure.badge = (x, y, 6.5)


def _math_of(figure, t):
    return figure.t_origin - t


def _xy(cx, cy, radius, math_deg):
    rad = math.radians(math_deg)
    return cx + radius * math.cos(rad), cy - radius * math.sin(rad)


def _norm_deg(rot):
    rot = math.fmod(float(rot), 360.0)
    if rot > 180.0:
        rot -= 360.0
    elif rot <= -180.0:
        rot += 360.0
    return rot


def _upright(rot):
    """Rotate a baseline so glyph tops do not point downward.

    Tangential labels on the lower half, and radial labels whose outward
    direction would print upside down, are flipped by 180 degrees.
    """
    rot = _norm_deg(rot)
    if rot > 90.0 or rot < -90.0:
        rot = _norm_deg(rot + 180.0)
    return rot


def _rgb(color):
    if isinstance(color, str):
        channels = hex_rgb(color)
        return int(channels[0]), int(channels[1]), int(channels[2])
    return tuple(int(channel) for channel in list(color)[:3])


def _hex(color):
    red, green, blue = _rgb(color)
    return "#%02x%02x%02x" % (red, green, blue)


def _fmt(value):
    text = "%.2f" % float(value)
    if text == "-0.00":
        return "0.00"
    return text


def _xml(text):
    cleaned = []
    for ch in text:
        if ch >= " " or ch == "\t":
            cleaned.append(ch)
    raw = "".join(cleaned)
    return (
        raw.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _arc_points(cx, cy, radius, a0, a1, step):
    """Points from math angle ``a0`` clockwise to ``a1``."""
    sweep = a0 - a1
    if sweep < 0.0:
        sweep += 360.0
    if sweep < 1e-6:
        return [_xy(cx, cy, radius, a0)]
    if sweep > 359.999:
        sweep = 360.0
    count = max(1, int(math.ceil(sweep / step)))
    if count > 720:
        count = 720
    return [
        _xy(cx, cy, radius, a0 - sweep * index / count)
        for index in range(count + 1)
    ]


def _annulus_points(cx, cy, t_origin, t0, t1, r0, r1):
    a0 = t_origin - t0
    a1 = t_origin - t1
    outer = _arc_points(cx, cy, r1, a0, a1, ARC_STEP_DEG)
    if r0 <= 0.25:
        return [(cx, cy)] + outer
    inner = _arc_points(cx, cy, r0, a0, a1, ARC_STEP_DEG)
    return outer + inner[-2::-1]


def _svg_annulus(cx, cy, t_origin, t0, t1, r0, r1):
    sweep = t1 - t0
    if sweep <= SLIVER or r1 <= r0:
        return None
    a0 = t_origin - t0
    a1 = t_origin - t1
    if r0 <= 0.25 and sweep >= 359.9:
        return "circle:%s" % _fmt(r1)
    large = 1 if sweep > 180.0 else 0
    if r0 <= 0.25:
        p0 = _xy(cx, cy, r1, a0)
        p1 = _xy(cx, cy, r1, a1)
        if sweep >= 359.9:
            return "circle:%s" % _fmt(r1)
        return "M %s %s L %s %s A %s %s 0 %d 1 %s %s Z" % (
            _fmt(cx), _fmt(cy), _fmt(p0[0]), _fmt(p0[1]),
            _fmt(r1), _fmt(r1), large, _fmt(p1[0]), _fmt(p1[1]),
        )
    p_out0 = _xy(cx, cy, r1, a0)
    p_out1 = _xy(cx, cy, r1, a1)
    p_in1 = _xy(cx, cy, r0, a1)
    p_in0 = _xy(cx, cy, r0, a0)
    if sweep >= 359.9:
        amid = t_origin - (t0 + t1) / 2.0
        p_outm = _xy(cx, cy, r1, amid)
        p_inm = _xy(cx, cy, r0, amid)
        return (
            "M %s %s A %s %s 0 0 1 %s %s A %s %s 0 0 1 %s %s "
            "L %s %s A %s %s 0 0 0 %s %s A %s %s 0 0 0 %s %s Z"
            % (
                _fmt(p_out0[0]), _fmt(p_out0[1]),
                _fmt(r1), _fmt(r1), _fmt(p_outm[0]), _fmt(p_outm[1]),
                _fmt(r1), _fmt(r1), _fmt(p_out1[0]), _fmt(p_out1[1]),
                _fmt(p_in1[0]), _fmt(p_in1[1]),
                _fmt(r0), _fmt(r0), _fmt(p_inm[0]), _fmt(p_inm[1]),
                _fmt(r0), _fmt(r0), _fmt(p_in0[0]), _fmt(p_in0[1]),
            )
        )
    return "M %s %s A %s %s 0 %d 1 %s %s L %s %s A %s %s 0 %d 0 %s %s Z" % (
        _fmt(p_out0[0]), _fmt(p_out0[1]),
        _fmt(r1), _fmt(r1), large, _fmt(p_out1[0]), _fmt(p_out1[1]),
        _fmt(p_in1[0]), _fmt(p_in1[1]),
        _fmt(r0), _fmt(r0), large, _fmt(p_in0[0]), _fmt(p_in0[1]),
    )


def _svg_arc(cx, cy, t_origin, t0, t1, radius):
    sweep = t1 - t0
    if sweep <= SLIVER or radius <= 0.0:
        return None
    a0 = t_origin - t0
    a1 = t_origin - t1
    p0 = _xy(cx, cy, radius, a0)
    p1 = _xy(cx, cy, radius, a1)
    if sweep >= 359.9:
        mid = _xy(cx, cy, radius, t_origin - (t0 + t1) / 2.0)
        return "M %s %s A %s %s 0 0 1 %s %s A %s %s 0 0 1 %s %s" % (
            _fmt(p0[0]), _fmt(p0[1]), _fmt(radius), _fmt(radius),
            _fmt(mid[0]), _fmt(mid[1]), _fmt(radius), _fmt(radius),
            _fmt(p1[0]), _fmt(p1[1]),
        )
    large = 1 if sweep > 180.0 else 0
    return "M %s %s A %s %s 0 %d 1 %s %s" % (
        _fmt(p0[0]), _fmt(p0[1]), _fmt(radius), _fmt(radius), large,
        _fmt(p1[0]), _fmt(p1[1]),
    )


def _svg_u(cx, cy, t_origin, shape):
    ta, ra, tb, rb, rm = shape
    if ta > tb:
        ta, ra, tb, rb = tb, rb, ta, ra
    sweep = tb - ta
    if sweep < 0.02 and abs(ra - rm) < 0.05 and abs(rb - rm) < 0.05:
        return None
    a0 = t_origin - ta
    a1 = t_origin - tb
    p0 = _xy(cx, cy, ra, a0)
    p1 = _xy(cx, cy, rm, a0)
    p2 = _xy(cx, cy, rm, a1)
    p3 = _xy(cx, cy, rb, a1)
    parts = ["M %s %s L %s %s" % (_fmt(p0[0]), _fmt(p0[1]), _fmt(p1[0]), _fmt(p1[1]))]
    if sweep >= 0.05 and rm > 0.25:
        if sweep >= 359.9:
            mid = _xy(cx, cy, rm, t_origin - (ta + tb) / 2.0)
            parts.append("A %s %s 0 0 1 %s %s A %s %s 0 0 1 %s %s" % (
                _fmt(rm), _fmt(rm), _fmt(mid[0]), _fmt(mid[1]),
                _fmt(rm), _fmt(rm), _fmt(p2[0]), _fmt(p2[1]),
            ))
        else:
            large = 1 if sweep > 180.0 else 0
            parts.append("A %s %s 0 %d 1 %s %s" % (
                _fmt(rm), _fmt(rm), large, _fmt(p2[0]), _fmt(p2[1]),
            ))
    else:
        parts.append("L %s %s" % (_fmt(p2[0]), _fmt(p2[1])))
    parts.append("L %s %s" % (_fmt(p3[0]), _fmt(p3[1])))
    return " ".join(parts)


def _svg_text(item):
    if item.rot == 0.0:
        transform = "translate(%s %s)" % (_fmt(item.x), _fmt(item.y))
    else:
        transform = "translate(%s %s) rotate(%s)" % (
            _fmt(item.x), _fmt(item.y), _fmt(-item.rot),
        )
    return (
        '<text x="0" y="0" font-size="%s" fill="%s" text-anchor="middle" '
        'dominant-baseline="middle" transform="%s">%s</text>'
        % (_fmt(item.size), _hex(item.color), transform, _xml(item.text))
    )


def _svg_bytes(figure):
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" font-family="%s, sans-serif">' % (
            figure.width, figure.height, figure.width, figure.height, _xml(figure.family),
        ),
        '<rect x="0" y="0" width="%d" height="%d" fill="%s"/>' % (
            figure.width, figure.height, PAPER,
        ),
    ]
    _svg_rings(lines, figure)
    _svg_tree(lines, figure)
    _svg_pie(lines, figure)
    _svg_sectors(lines, figure)
    _svg_badge(lines, figure)
    if figure.k_labels:
        lines.append('<g id="k-labels">')
        for item in figure.k_labels:
            lines.append(_svg_text(item))
        lines.append("</g>")
    if figure.group_labels:
        lines.append('<g id="group-labels">')
        for item in figure.group_labels:
            lines.append(_svg_text(item))
        lines.append("</g>")
    _svg_legend(lines, figure)
    if figure.title is not None:
        lines.append(_svg_text(figure.title))
    lines.append("</svg>")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _svg_rings(lines, figure):
    body = []
    for ring in figure.rings:
        grouped = {}
        order = []
        for chain in ring.chains:
            color = chain[0].color
            path = _svg_chain(figure.cx, figure.cy, figure.t_origin, chain)
            if not path:
                continue
            if color not in grouped:
                grouped[color] = []
                order.append(color)
            grouped[color].append(path)
        for color in order:
            _emit_ring_path(body, ring.k, color, grouped[color])
    if not body:
        return
    lines.append('<g id="rings">')
    lines.extend(body)
    lines.append("</g>")


def _emit_ring_path(lines, k, color, subpaths):
    """One ``<path>`` per ring per colour.

    Path data is wrapped so every line, including the one that carries the
    closing ``"/>``, is at most ``SVG_LINE_BUDGET`` bytes.
    """
    close = '"/>'
    budget = SVG_LINE_BUDGET - len(close)
    lines.append('<path data-k="%d" fill="%s" d="' % (int(k), _hex(color)))
    buf = []
    size = 0
    for subpath in subpaths:
        for piece in _svg_pieces(subpath, budget):
            if buf and size + len(piece) > budget:
                lines.append("".join(buf))
                buf = [piece]
                size = len(piece)
            else:
                buf.append(piece)
                size += len(piece)
    if buf:
        lines.append("".join(buf) + close)
    else:
        lines.append(close)


def _svg_pieces(text, limit):
    """Yield pieces of at most ``limit`` characters, breaking on commands."""
    if limit < 1:
        raise ValueError("SVG line budget is too small")
    start = 0
    length = len(text)
    while start < length:
        if length - start <= limit:
            yield text[start:]
            return
        end = start + limit
        cut = end
        while cut > start and text[cut] not in "MlAZ":
            cut -= 1
        if cut == start:
            cut = end
        yield text[start:cut]
        start = cut


def _svg_chain(cx, cy, t_origin, spans):
    parts = []
    cursor = [None, None]

    def move(px, py):
        cursor[0], cursor[1] = int(round(px)), int(round(py))
        parts.append("M%d,%d" % (cursor[0], cursor[1]))

    def line(px, py):
        nx, ny = int(round(px)), int(round(py))
        if cursor[0] is None:
            move(nx, ny)
            return
        if nx == cursor[0] and ny == cursor[1]:
            return
        parts.append("l%d,%d" % (nx - cursor[0], ny - cursor[1]))
        cursor[0], cursor[1] = nx, ny

    def arc(radius, large, sweep_flag, px, py):
        nx, ny = int(round(px)), int(round(py))
        if cursor[0] is None:
            move(nx, ny)
            return
        if nx == cursor[0] and ny == cursor[1]:
            return
        r = max(1, int(round(radius)))
        parts.append("A%d,%d,0,%d,%d,%d,%d" % (r, r, large, sweep_flag, nx, ny))
        cursor[0], cursor[1] = nx, ny

    def edge(t_from, t_to, radius, sweep_flag):
        sweep = abs(t_to - t_from)
        if sweep <= 1e-6 or radius <= 0.25:
            return
        x0, y0 = _xy(cx, cy, radius, t_origin - t_from)
        line(x0, y0)
        x1, y1 = _xy(cx, cy, radius, t_origin - t_to)
        if sweep >= 359.9:
            mid = t_from + (t_to - t_from) * 0.5
            xm, ym = _xy(cx, cy, radius, t_origin - mid)
            arc(radius, 0, sweep_flag, xm, ym)
            arc(radius, 0, sweep_flag, x1, y1)
        elif sweep >= 4.0:
            arc(radius, 1 if sweep > 180.0 else 0, sweep_flag, x1, y1)
        else:
            line(x1, y1)

    first = spans[0]
    sx, sy = _xy(cx, cy, first.r_out, t_origin - first.t0)
    move(sx, sy)
    for span in spans:
        edge(span.t0, span.t1, span.r_out, 1)
    for span in reversed(spans):
        edge(span.t1, span.t0, span.r_in, 0)
    if len(parts) < 2:
        return ""
    parts.append("Z")
    return "".join(parts)


def _svg_tree(lines, figure):
    if not figure.tree:
        return
    parts = []
    for shape in figure.tree:
        path = _svg_u(figure.cx, figure.cy, figure.t_origin, shape)
        if path:
            parts.append(path)
    if not parts:
        return
    lines.append(
        '<g id="dendrogram" fill="none" stroke="%s" stroke-width="%s" '
        'stroke-linecap="round" stroke-linejoin="round">' % (TREE, _fmt(TREE_WIDTH))
    )
    lines.append('<path d="%s"/>' % " ".join(parts))
    lines.append("</g>")


def _svg_pie(lines, figure):
    if not figure.pie and figure.pie_disc is None:
        return
    lines.append('<g id="core-pie">')
    for t0, t1, radius, color in figure.pie:
        path = _svg_annulus(figure.cx, figure.cy, figure.t_origin, t0, t1, 0.0, radius)
        if path is None:
            continue
        if path.startswith("circle:"):
            lines.append(
                '<circle cx="%s" cy="%s" r="%s" fill="%s"/>'
                % (_fmt(figure.cx), _fmt(figure.cy), path.split(":", 1)[1], _hex(color))
            )
        else:
            lines.append('<path fill="%s" d="%s"/>' % (_hex(color), path))
    if figure.pie_disc is not None:
        x, y, radius, name, size = figure.pie_disc
        lines.append(
            '<circle cx="%s" cy="%s" r="%s" fill="%s"/>'
            % (_fmt(x), _fmt(y), _fmt(radius), PAPER)
        )
        lines.append(_svg_text(_Text(x, y, name, size, INK, 0.0)))
    lines.append("</g>")


def _svg_sectors(lines, figure):
    if not figure.grouped:
        return
    plain = []
    core = []
    for sector in figure.sectors:
        path = _svg_arc(
            figure.cx, figure.cy, figure.t_origin, sector.t0, sector.t1, figure.r_arc,
        )
        if not path:
            continue
        if sector.core:
            core.append(path)
        else:
            plain.append(path)
    if not plain and not core:
        return
    lines.append('<g id="sectors" fill="none" stroke-linecap="round">')
    if plain:
        lines.append(
            '<path stroke="%s" stroke-width="%s" d="%s"/>'
            % (INK, _fmt(ARC_WIDTH), " ".join(plain))
        )
    if core:
        lines.append(
            '<path id="core-arc" stroke="%s" stroke-width="%s" d="%s"/>'
            % (HIGHLIGHT, _fmt(CORE_ARC_WIDTH), " ".join(core))
        )
    lines.append("</g>")


def _svg_badge(lines, figure):
    if figure.badge is None:
        return
    x, y, radius = figure.badge
    lines.append('<g id="core-badge">')
    lines.append(
        '<circle cx="%s" cy="%s" r="%s" fill="%s"/>'
        % (_fmt(x), _fmt(y), _fmt(radius + 2.2), PAPER)
    )
    lines.append(
        '<circle cx="%s" cy="%s" r="%s" fill="%s"/>'
        % (_fmt(x), _fmt(y), _fmt(radius), HIGHLIGHT)
    )
    lines.append("</g>")


def _svg_legend(lines, figure):
    if figure.legend_title is None:
        return
    lines.append('<g id="legend">')
    heading = figure.legend_title
    heading_w = _text_size(heading.size, heading.text)[0]
    lines.append(_svg_text(_Text(
        heading.x + heading_w / 2.0, heading.y, heading.text, heading.size, heading.color, 0.0,
    )))
    for x, y, swatch, color, text in figure.legend_rows:
        lines.append(
            '<rect x="%s" y="%s" width="%s" height="%s" fill="%s"/>'
            % (_fmt(x), _fmt(y), _fmt(swatch), _fmt(swatch), _hex(color))
        )
        lines.append(_svg_text(_Text(
            x + swatch + 6.0 + _text_size(figure.legend_px, text)[0] / 2.0,
            y + swatch / 2.0, text, figure.legend_px, INK, 0.0,
        )))
    lines.append("</g>")


def _pdf_bytes(figure, dpi):
    from .plot_vector import (
        _assemble_pdf,
        _font_resource,
        _num,
        _pdf_rgb,
        _pdf_string,
        font_file,
    )
    scale = 72.0 / float(dpi)
    page_h = float(figure.height)
    font_path = font_file()
    content = _pdf_content(figure, scale, page_h, _num, _pdf_rgb, _pdf_string)
    compressed = zlib_compress(content)
    font = _font_resource(font_path)
    font_stream = zlib_compress(font["bytes"])
    page_w_pt = float(figure.width) * scale
    page_h_pt = page_h * scale
    widths = " ".join(str(item) for item in font["widths"])
    x_min, y_min, x_max, y_max = font["bbox"]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>\n",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>\n",
        (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %s %s] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>\n"
            % (_num(page_w_pt), _num(page_h_pt))
        ).encode("ascii"),
        (
            b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(compressed)
            + compressed
            + b"\nendstream\n"
        ),
        (
            "<< /Type /Font /Subtype /TrueType /BaseFont /%s /Encoding /WinAnsiEncoding "
            "/FirstChar 32 /LastChar 126 /Widths [%s] /FontDescriptor 6 0 R >>\n"
            % (font["ps"], widths)
        ).encode("ascii"),
        (
            "<< /Type /FontDescriptor /FontName /%s /Flags 32 /FontBBox [%d %d %d %d] "
            "/ItalicAngle 0 /Ascent %d /Descent %d /CapHeight %d /StemV 80 "
            "/FontFile2 7 0 R >>\n" % (
                font["ps"], x_min, y_min, x_max, y_max,
                font["ascent"], font["descent"], font["cap"],
            )
        ).encode("ascii"),
        (
            b"<< /Length %d /Length1 %d /Filter /FlateDecode >>\nstream\n" % (
                len(font_stream), len(font["bytes"]),
            )
            + font_stream
            + b"\nendstream\n"
        ),
    ]
    return _assemble_pdf(objects)


def zlib_compress(payload):
    import zlib
    return zlib.compress(payload, 6)


def _pdf_content(figure, scale, page_h, num, pdf_rgb, pdf_string):
    lines = ["1 J", "1 j"]
    # White page. Coordinates below are converted from y-down pixels.
    _pdf_rect(lines, 0.0, 0.0, figure.width, figure.height, PAPER, scale, page_h, num, pdf_rgb)
    _pdf_rings(lines, figure, scale, page_h, num, pdf_rgb)
    if figure.tree:
        lines.append("% qbar-dendrogram")
        _pdf_tree(lines, figure, scale, page_h, num, pdf_rgb)
    _pdf_pie(lines, figure, scale, page_h, num, pdf_rgb)
    _pdf_sectors(lines, figure, scale, page_h, num, pdf_rgb)
    _pdf_badge(lines, figure, scale, page_h, num, pdf_rgb)
    for item in figure.k_labels:
        _pdf_text(lines, item, scale, page_h, num, pdf_rgb, pdf_string)
    for item in figure.group_labels:
        _pdf_text(lines, item, scale, page_h, num, pdf_rgb, pdf_string)
    _pdf_legend(lines, figure, scale, page_h, num, pdf_rgb, pdf_string)
    if figure.title is not None:
        _pdf_text(lines, figure.title, scale, page_h, num, pdf_rgb, pdf_string)
    return ("\n".join(lines) + "\n").encode("ascii")


def _pt(x, y_down, scale, page_h):
    return x * scale, (page_h - y_down) * scale


def _pdf_xy(points, scale, page_h, num):
    ops = []
    x0, y0 = _pt(points[0][0], points[0][1], scale, page_h)
    ops.append("%s %s m" % (num(x0), num(y0)))
    for x, y in points[1:]:
        xp, yp = _pt(x, y, scale, page_h)
        ops.append("%s %s l" % (num(xp), num(yp)))
    return ops


def _pdf_rect(lines, x, y, w, h, color, scale, page_h, num, pdf_rgb):
    x0, y0 = _pt(x, y + h, scale, page_h)
    lines.append("%s rg" % pdf_rgb(color))
    lines.append("%s %s %s %s re" % (num(x0), num(y0), num(w * scale), num(h * scale)))
    lines.append("f*")


def _pdf_fill(lines, points, color, scale, page_h, num, pdf_rgb):
    if len(points) < 3:
        return
    lines.append("%s rg" % pdf_rgb(color))
    lines.extend(_pdf_xy(points, scale, page_h, num))
    lines.append("h")
    lines.append("f*")


def _pdf_stroke(lines, points, color, width, scale, page_h, num, pdf_rgb, close=False):
    if len(points) < 2:
        return
    lines.append("%s RG" % pdf_rgb(color))
    lines.append("%s w" % num(width * scale))
    lines.extend(_pdf_xy(points, scale, page_h, num))
    if close:
        lines.append("h")
    lines.append("S")


def _chord_step(sweep, radius):
    """Adaptive chord. Sweeps under 4° are a single segment; longer arcs stay near 0.6 px."""
    sweep = abs(float(sweep))
    if sweep <= 4.0:
        return sweep if sweep > 1e-6 else 1.0
    if radius <= 1.0:
        return min(4.0, sweep / 2.0)
    ratio = min(0.25, 0.6 / float(radius))
    half = math.acos(max(-1.0, 1.0 - ratio))
    step = math.degrees(2.0 * half)
    if step < 0.5:
        step = 0.5
    if step > 8.0:
        step = 8.0
    if sweep <= 16.0:
        return max(step, sweep / 4.0)
    return step


def _pdf_chain_points(cx, cy, t_origin, spans):
    points = []

    def add(pt):
        if points and abs(points[-1][0] - pt[0]) < 0.05 and abs(points[-1][1] - pt[1]) < 0.05:
            return
        points.append(pt)

    def edge(t_from, t_to, radius, reverse_points):
        sweep = abs(t_to - t_from)
        if sweep <= 1e-6 or radius <= 0.25:
            return
        step = _chord_step(sweep, radius)
        arc = _arc_points(cx, cy, radius, t_origin - t_from, t_origin - t_to, step)
        if reverse_points:
            arc = list(reversed(arc))
        for pt in arc:
            add(pt)

    for span in spans:
        edge(span.t0, span.t1, span.r_out, False)
    for span in reversed(spans):
        edge(span.t0, span.t1, span.r_in, True)
    return points


def _pdf_rings(lines, figure, scale, page_h, num, pdf_rgb):
    for ring in figure.rings:
        grouped = {}
        order = []
        for chain in ring.chains:
            color = chain[0].color
            points = _pdf_chain_points(figure.cx, figure.cy, figure.t_origin, chain)
            if len(points) < 3:
                continue
            if color not in grouped:
                grouped[color] = []
                order.append(color)
            grouped[color].append(points)
        for color in order:
            lines.append("%s rg" % pdf_rgb(color))
            for points in grouped[color]:
                lines.extend(_pdf_xy(points, scale, page_h, num))
                lines.append("h")
                lines.append("f*")


def _pdf_tree(lines, figure, scale, page_h, num, pdf_rgb):
    lines.append("%s RG" % pdf_rgb(TREE))
    lines.append("%s w" % num(TREE_WIDTH * scale))
    for shape in figure.tree:
        points = _u_points(figure.cx, figure.cy, figure.t_origin, shape)
        if len(points) < 2:
            continue
        lines.extend(_pdf_xy(points, scale, page_h, num))
        lines.append("S")


def _u_points(cx, cy, t_origin, shape):
    ta, ra, tb, rb, rm = shape
    if ta > tb:
        ta, ra, tb, rb = tb, rb, ta, ra
    sweep = tb - ta
    if sweep < 0.02 and abs(ra - rm) < 0.05 and abs(rb - rm) < 0.05:
        return []
    a0 = t_origin - ta
    a1 = t_origin - tb
    points = [_xy(cx, cy, ra, a0)]
    if abs(ra - rm) >= 0.05:
        points.append(_xy(cx, cy, rm, a0))
    if sweep >= 0.05 and rm > 0.25:
        arc = _arc_points(cx, cy, rm, a0, a1, ARC_STEP_DEG)
        if points and arc and _close(points[-1], arc[0]):
            points.extend(arc[1:])
        else:
            points.extend(arc)
    else:
        points.append(_xy(cx, cy, rm, a1))
    end = _xy(cx, cy, rb, a1)
    if not points or not _close(points[-1], end):
        points.append(end)
    return points


def _close(a, b):
    return abs(a[0] - b[0]) < 0.05 and abs(a[1] - b[1]) < 0.05


def _pdf_pie(lines, figure, scale, page_h, num, pdf_rgb):
    for t0, t1, radius, color in figure.pie:
        points = _annulus_points(figure.cx, figure.cy, figure.t_origin, t0, t1, 0.0, radius)
        _pdf_fill(lines, points, color, scale, page_h, num, pdf_rgb)
    if figure.pie_disc is not None:
        x, y, radius, name, size = figure.pie_disc
        _pdf_circle(lines, x, y, radius, PAPER, scale, page_h, num, pdf_rgb)
        _pdf_text(lines, _Text(x, y, name, size, INK, 0.0), scale, page_h, num, pdf_rgb, _pdf_string_safe)


def _pdf_string_safe(text):
    from .plot_vector import _pdf_string
    _require_ascii(text)
    return _pdf_string(text)


def _require_ascii(text):
    for ch in text:
        code = ord(ch)
        if code < 32 or code > 126:
            raise ValueError("PDF text must be ASCII, got %r" % (text,))


def _pdf_circle(lines, cx, cy, radius, color, scale, page_h, num, pdf_rgb):
    points = _arc_points(cx, cy, radius, 0.0, -360.0, ARC_STEP_DEG)
    _pdf_fill(lines, points, color, scale, page_h, num, pdf_rgb)


def _pdf_sectors(lines, figure, scale, page_h, num, pdf_rgb):
    if not figure.grouped:
        return
    for sector in figure.sectors:
        a0 = figure.t_origin - sector.t0
        a1 = figure.t_origin - sector.t1
        points = _arc_points(figure.cx, figure.cy, figure.r_arc, a0, a1, ARC_STEP_DEG)
        if sector.core:
            _pdf_stroke(lines, points, HIGHLIGHT, CORE_ARC_WIDTH, scale, page_h, num, pdf_rgb)
        else:
            _pdf_stroke(lines, points, INK, ARC_WIDTH, scale, page_h, num, pdf_rgb)


def _pdf_badge(lines, figure, scale, page_h, num, pdf_rgb):
    if figure.badge is None:
        return
    x, y, radius = figure.badge
    _pdf_circle(lines, x, y, radius + 2.2, PAPER, scale, page_h, num, pdf_rgb)
    _pdf_circle(lines, x, y, radius, HIGHLIGHT, scale, page_h, num, pdf_rgb)


def _pdf_legend(lines, figure, scale, page_h, num, pdf_rgb, pdf_string):
    if figure.legend_title is None:
        return
    # The heading is centered by _pdf_text; swatch labels are centered on
    # their own anchors, which already include half the text width.
    anchor = figure.legend_title
    heading_w = _text_size(anchor.size, anchor.text)[0]
    _pdf_text(
        lines,
        _Text(anchor.x + heading_w / 2.0, anchor.y, anchor.text, anchor.size, anchor.color, 0.0),
        scale, page_h, num, pdf_rgb, pdf_string,
    )
    for x, y, swatch, color, text in figure.legend_rows:
        _pdf_rect(lines, x, y, swatch, swatch, color, scale, page_h, num, pdf_rgb)
        label_w = _text_size(figure.legend_px, text)[0]
        _pdf_text(
            lines,
            _Text(x + swatch + 6.0 + label_w / 2.0, y + swatch / 2.0, text, figure.legend_px, INK, 0.0),
            scale, page_h, num, pdf_rgb, pdf_string,
        )


def _pdf_text(lines, item, scale, page_h, num, pdf_rgb, pdf_string):
    _require_ascii(item.text)
    font = _font(item.size)
    ascent, descent = font.getmetrics()
    width = float(font.getlength(item.text))
    cx = width / 2.0
    cy = (float(ascent) - float(descent)) / 2.0
    rad = math.radians(item.rot)
    cos = math.cos(rad)
    sin = math.sin(rad)
    rx = cx * cos - cy * sin
    ry = cx * sin + cy * cos
    x_pt = (item.x - rx) * scale
    y_pt = (page_h - (item.y + ry)) * scale
    size_pt = item.size * scale
    lines.append("BT")
    lines.append("/F1 %s Tf" % num(size_pt))
    lines.append("%s rg" % pdf_rgb(item.color))
    lines.append("%s %s %s %s %s %s Tm" % (
        num(cos), num(sin), num(-sin), num(cos), num(x_pt), num(y_pt),
    ))
    lines.append("%s Tj" % pdf_string(item.text))
    lines.append("ET")


def _png_bytes(figure, dpi):
    scale = SUPERSAMPLE
    canvas = _raster_rings(figure, scale)
    image = Image.fromarray(canvas)
    _paint_overlays(image, figure, scale)
    if scale != 1:
        image = image.resize((figure.width, figure.height), Image.Resampling.LANCZOS)
    buf = BytesIO()
    image.save(buf, format="PNG", dpi=(int(dpi), int(dpi)))
    return buf.getvalue()


def _raster_rings(figure, scale):
    height = figure.height * scale
    width = figure.width * scale
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    cx = figure.cx * scale
    cy = figure.cy * scale
    origin = figure.t_origin
    t0 = figure.t0
    t1 = figure.t1
    n = int(t0.shape[0])
    xs = np.arange(width, dtype=np.float64)[None, :]
    for y0 in range(0, height, 512):
        y1 = min(height, y0 + 512)
        ys = np.arange(y0, y1, dtype=np.float64)[:, None]
        dx = xs - cx
        dy = cy - ys
        rad = np.hypot(dx, dy)
        ang = np.degrees(np.arctan2(dy, dx))
        tee = np.mod(origin - ang, 360.0)
        rmin = float(rad.min())
        rmax = float(rad.max())
        for ring in figure.rings:
            r0 = ring.r0 * scale
            r1 = ring.r1 * scale
            if rmax < r0 or rmin >= r1 or r1 <= r0:
                continue
            band = (rad >= r0) & (rad < r1)
            if not np.any(band):
                continue
            tb = tee[band]
            pos = np.searchsorted(t0, tb, side="right") - 1
            clipped = np.clip(pos, 0, n - 1)
            ok = (pos >= 0) & (tb >= t0[clipped]) & (tb < t1[clipped])
            if not np.any(ok):
                continue
            yy, xx = np.nonzero(band)
            yy = yy[ok] + y0
            xx = xx[ok]
            sample = clipped[ok]
            key = (rad[band][ok] - r0) / (r1 - r0)
            chosen = np.sum(ring.bounds[sample] <= key[:, None], axis=1)
            k = ring.bounds.shape[1]
            good = chosen < k
            if not np.any(good):
                continue
            image[yy[good], xx[good]] = ring.palette[chosen[good]]
    return image


def _paint_overlays(image, figure, scale):
    draw = ImageDraw.Draw(image)
    _paint_tree(draw, figure, scale)
    _paint_pie(draw, figure, scale)
    _paint_sectors(draw, figure, scale)
    _paint_badge(draw, figure, scale)
    for item in figure.k_labels:
        _paint_text(image, item, scale)
    for item in figure.group_labels:
        _paint_text(image, item, scale)
    _paint_legend(image, draw, figure, scale)
    if figure.title is not None:
        _paint_text(image, figure.title, scale)


def _paint_tree(draw, figure, scale):
    color = _rgb(TREE)
    width = max(1, int(round(TREE_WIDTH * scale)))
    for shape in figure.tree:
        points = [
            (x * scale, y * scale)
            for x, y in _u_points(figure.cx, figure.cy, figure.t_origin, shape)
        ]
        if len(points) >= 2:
            draw.line(points, fill=color, width=width, joint="curve")


def _paint_pieslice(draw, figure, t0, t1, radius, color, scale):
    sweep = t1 - t0
    if sweep <= SLIVER:
        return
    if sweep >= 359.9:
        _paint_disc(draw, figure.cx, figure.cy, radius, _rgb(color), scale)
        return
    cx = figure.cx * scale
    cy = figure.cy * scale
    r = radius * scale
    box = [cx - r, cy - r, cx + r, cy + r]
    # PIL angles start at 3 o'clock and increase clockwise in y-down space,
    # which is the negative of a standard math angle.
    a0 = figure.t_origin - t0
    pil = (-a0) % 360.0
    draw.pieslice(box, pil, pil + sweep, fill=_rgb(color))


def _paint_disc(draw, x, y, radius, color, scale):
    cx = x * scale
    cy = y * scale
    r = radius * scale
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)


def _paint_sectors(draw, figure, scale):
    if not figure.grouped:
        return
    for sector in figure.sectors:
        color = _rgb(HIGHLIGHT if sector.core else INK)
        width = CORE_ARC_WIDTH if sector.core else ARC_WIDTH
        _paint_arc(draw, figure, sector.t0, sector.t1, figure.r_arc, color, width, scale)


def _paint_arc(draw, figure, t0, t1, radius, color, width, scale):
    sweep = t1 - t0
    if sweep <= SLIVER:
        return
    cx = figure.cx * scale
    cy = figure.cy * scale
    r = radius * scale
    box = [cx - r, cy - r, cx + r, cy + r]
    a0 = figure.t_origin - t0
    pil = (-a0) % 360.0
    draw.arc(box, pil, pil + sweep, fill=color, width=max(1, int(round(width * scale))))


def _paint_badge(draw, figure, scale):
    if figure.badge is None:
        return
    x, y, radius = figure.badge
    _paint_disc(draw, x, y, radius + 2.2, _rgb(PAPER), scale)
    _paint_disc(draw, x, y, radius, _rgb(HIGHLIGHT), scale)


def _paint_legend(image, draw, figure, scale):
    if figure.legend_title is None:
        return
    anchor = figure.legend_title
    heading_w = _text_size(anchor.size, anchor.text)[0]
    _paint_text(
        image,
        _Text(anchor.x + heading_w / 2.0, anchor.y, anchor.text, anchor.size, anchor.color, 0.0),
        scale,
    )
    for x, y, swatch, color, text in figure.legend_rows:
        box = [
            x * scale, y * scale, (x + swatch) * scale, (y + swatch) * scale,
        ]
        draw.rectangle(box, fill=_rgb(color))
        label_w = _text_size(figure.legend_px, text)[0]
        _paint_text(
            image,
            _Text(x + swatch + 6.0 + label_w / 2.0, y + swatch / 2.0, text, figure.legend_px, INK, 0.0),
            scale,
        )


def _glyph_plate(text, font, color):
    """RGBA glyph with the same anchor on the bbox and the draw call.

    The default bbox anchor is ``la``. Drawing that offset with
    ``anchor='lt'`` shifts the glyph above the plate and clips the top.
    ``pad`` clear pixels sit on every side before rotation.
    """
    left, top, right, bottom = font.getbbox(text, anchor="lt")
    pad = 2
    width = int(math.ceil(float(right) - float(left))) + pad * 2
    height = int(math.ceil(float(bottom) - float(top))) + pad * 2
    plate = Image.new("RGBA", (max(width, 1), max(height, 1)), (0, 0, 0, 0))
    ImageDraw.Draw(plate).text(
        (pad - float(left), pad - float(top)),
        text,
        font=font,
        fill=_rgb(color) + (255,),
        anchor="lt",
    )
    return plate


def _paint_text(image, item, scale, image_override=None):
    # ``image`` is the RGB canvas. Rotation is counterclockwise from east,
    # matching the math angle used for the baseline.
    base = image if image is not None else image_override
    if base is None or item.text == "":
        return
    size = max(8, int(round(item.size * scale)))
    font = _font(size)
    plate = _glyph_plate(item.text, font, item.color)
    if item.rot != 0.0:
        plate = plate.rotate(item.rot, expand=True, resample=Image.Resampling.BICUBIC)
    rw, rh = plate.size
    px = int(round(item.x * scale - rw / 2.0))
    py = int(round(item.y * scale - rh / 2.0))
    base.paste(plate, (px, py), plate)


# Keep the pie-label call site from reaching for a private Draw attribute.
def _paint_pie(draw, figure, scale):
    image = draw.im if hasattr(draw, "im") else None
    # Pillow's ImageDraw keeps the destination on ``_image``.
    image = getattr(draw, "_image", image)
    for t0, t1, radius, color in figure.pie:
        _paint_pieslice(draw, figure, t0, t1, radius, color, scale)
    if figure.pie_disc is not None:
        x, y, radius, name, size = figure.pie_disc
        _paint_disc(draw, x, y, radius, _rgb(PAPER), scale)
        _paint_text(image, _Text(x, y, name, size, INK, 0.0), scale)
