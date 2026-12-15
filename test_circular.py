"""Circular multi-K figure. Draws with numpy and Pillow, not matplotlib."""
import math
import os
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

# A script run puts this file's directory on sys.path, so import qbar loads
# the checkout launcher. Installed mode removes that directory first.
if os.environ.get("QBAR_TEST_INSTALLED") == "1":
    _checkout = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [
        entry for entry in sys.path
        if os.path.abspath(entry or os.getcwd()) != _checkout
    ]
    del _checkout

from qbar.plot_circular import (
    CIRCULAR_PALETTE,
    circular_label_px,
    circular_palette,
    guard_circular_vector_run,
    write_circular_files,
)

RED = "#e41a1c"
BLUE = "#377eb8"
GREEN = "#4daf4a"
ORANGE = "#ff7f00"
PURPLE = "#984ea3"
GOLD = "#ffd92f"

PALETTE = [RED, BLUE, GREEN, ORANGE, PURPLE, GOLD, "#a65628", "#f781bf"]


def _q(n, k, rng):
    raw = rng.random((n, k))
    raw /= raw.sum(axis=1, keepdims=True)
    return raw


def _colors(ks):
    return {k: PALETTE[:k] for k in ks}


def _pdf_streams(data):
    streams = []
    cursor = 0
    token = b"stream"
    while True:
        start = data.find(token, cursor)
        if start < 0:
            break
        body = start + len(token)
        if data[body:body + 2] == b"\r\n":
            body += 2
        elif data[body:body + 1] in (b"\n", b"\r"):
            body += 1
        end = data.find(b"endstream", body)
        if end < 0:
            break
        raw = data[body:end]
        # The writer adds one newline before endstream. The compressed
        # bytes themselves may end in CR, so only that separator is removed.
        if raw.endswith(b"\n"):
            raw = raw[:-1]
        try:
            streams.append(zlib.decompress(raw))
        except zlib.error:
            streams.append(raw)
        cursor = end + len(b"endstream")
    return streams


def _assert_pdf(testcase, path):
    data = Path(path).read_bytes()
    testcase.assertTrue(data.startswith(b"%PDF-"))
    testcase.assertTrue(data.rstrip().endswith(b"%%EOF"))
    testcase.assertGreater(len(data), 100)
    return data


def _assert_svg(testcase, path):
    text = Path(path).read_text(encoding="utf-8")
    ET.fromstring(text)
    testcase.assertIn("<svg", text)
    testcase.assertTrue(text.rstrip().endswith("</svg>"))
    return text


def _assert_png(testcase, path, width=1600):
    with Image.open(path) as image:
        testcase.assertEqual(image.size, (width, width))
        testcase.assertGreater(Path(path).stat().st_size, 1000)
        return image.convert("RGB")


class CircularTests(unittest.TestCase):
    def tearDown(self):
        self.assertNotIn("matplotlib", sys.modules)

    def test_grouped_multik_outputs(self):
        rng = np.random.default_rng(0)
        ks = [2, 3, 4]
        n = 30
        groups = ["G1"] * 10 + ["G2"] * 10 + ["G3"] * 10
        aligned = {k: _q(n, k, rng) for k in ks}
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_circular_files(
                tmp, ks=ks, aligned=aligned, colors_by_k=_colors(ks), groups=groups,
                group_order=["G1", "G2", "G3"], title="cohort",
            )
            by_name = {path.name: path for path in paths}
            self.assertEqual(set(by_name), {"circular.svg", "circular.pdf", "circular.png"})
            _assert_png(self, by_name["circular.png"])
            svg = _assert_svg(self, by_name["circular.svg"])
            self.assertIn('id="rings"', svg)
            self.assertIn('id="sectors"', svg)
            self.assertIn("G1", svg)
            self.assertIn("K=2", svg)
            self.assertIn("K=4", svg)
            _assert_pdf(self, by_name["circular.pdf"])

    def test_core_group_highlight_and_invalid(self):
        rng = np.random.default_rng(1)
        ks = [2, 3, 4]
        n = 30
        groups = ["G1"] * 10 + ["G2"] * 10 + ["G3"] * 10
        aligned = {k: _q(n, k, rng) for k in ks}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as caught:
                write_circular_files(
                    tmp, ks=ks, aligned=aligned, colors_by_k=_colors(ks),
                    groups=groups, core_group="NOPE",
                )
            self.assertIn("NOPE", str(caught.exception))
            self.assertEqual(list(Path(tmp).iterdir()), [])
            paths = write_circular_files(
                tmp, ks=ks, aligned=aligned, colors_by_k=_colors(ks),
                groups=groups, core_group="G1",
            )
            svg = _assert_svg(self, paths[0])
            self.assertIn('id="core-pie"', svg)
            self.assertIn('id="core-arc"', svg)
            self.assertNotIn('id="core-badge"', svg)
            self.assertIn(">G1<", svg)
            _assert_png(self, Path(tmp) / "circular.png")
            _assert_pdf(self, Path(tmp) / "circular.pdf")

    def test_core_group_with_dendrogram_uses_badge(self):
        from scipy.cluster.hierarchy import linkage
        rng = np.random.default_rng(2)
        n = 24
        k = 3
        q = _q(n, k, rng)
        groups = ["G1"] * 8 + ["G2"] * 8 + ["G3"] * 8
        spans = [
            {"name": "G1", "start": 0, "end": 8},
            {"name": "G2", "start": 8, "end": 16},
            {"name": "G3", "start": 16, "end": 24},
        ]
        means = np.vstack([q[span["start"]:span["end"]].mean(axis=0) for span in spans])
        z = linkage(means, method="average", metric="euclidean")
        dendrogram = {"layers": [{"kind": "groups", "Z": z, "spans": spans}]}
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_circular_files(
                tmp, ks=[k], aligned={k: q}, colors_by_k=_colors([k]),
                groups=groups, dendrogram=dendrogram, core_group="G1",
            )
            svg = _assert_svg(self, paths[0])
            self.assertIn('id="dendrogram"', svg)
            self.assertIn('id="core-badge"', svg)
            self.assertIn('id="core-arc"', svg)
            self.assertNotIn('id="core-pie"', svg)
            streams = b"\n".join(_pdf_streams(_assert_pdf(self, Path(tmp) / "circular.pdf")))
            self.assertIn(b"qbar-dendrogram", streams)
            _assert_png(self, Path(tmp) / "circular.png")

    def test_ungrouped_sample_dendrogram(self):
        from scipy.cluster.hierarchy import linkage
        rng = np.random.default_rng(3)
        n = 12
        k = 3
        q = _q(n, k, rng)
        z = linkage(q, method="average", metric="euclidean")
        dendrogram = {
            "layers": [{"kind": "samples", "Z": z, "ranks": list(range(n))}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_circular_files(
                tmp, ks=[k], aligned={k: q}, colors_by_k=_colors([k]),
                groups=["NA"] * n, dendrogram=dendrogram,
            )
            svg = _assert_svg(self, paths[0])
            self.assertIn('id="dendrogram"', svg)
            self.assertIn("<path ", svg[svg.index('id="dendrogram"'):])
            self.assertNotIn('id="sectors"', svg)
            streams = b"\n".join(_pdf_streams(_assert_pdf(self, Path(tmp) / "circular.pdf")))
            self.assertIn(b"qbar-dendrogram", streams)
            self.assertIn(b" S", streams)
            image = _assert_png(self, Path(tmp) / "circular.png")
            self.assertGreater(_dark_inner(image), 30)

    def test_grouped_group_dendrogram(self):
        from scipy.cluster.hierarchy import linkage
        rng = np.random.default_rng(4)
        n = 24
        k = 4
        q = _q(n, k, rng)
        groups = ["G1"] * 8 + ["G2"] * 8 + ["G3"] * 8
        spans = [
            {"name": "G1", "start": 0, "end": 8},
            {"name": "G2", "start": 8, "end": 16},
            {"name": "G3", "start": 16, "end": 24},
        ]
        means = np.vstack([q[span["start"]:span["end"]].mean(axis=0) for span in spans])
        z = linkage(means, method="average", metric="euclidean")
        dendrogram = {"layers": [{"kind": "groups", "Z": z, "spans": spans}]}
        with tempfile.TemporaryDirectory() as tmp:
            write_circular_files(
                tmp, ks=[k], aligned={k: q}, colors_by_k=_colors([k]),
                groups=groups, dendrogram=dendrogram,
            )
            svg = _assert_svg(self, Path(tmp) / "circular.svg")
            self.assertIn('id="dendrogram"', svg)
            self.assertIn('id="sectors"', svg)
            streams = b"\n".join(_pdf_streams(_assert_pdf(self, Path(tmp) / "circular.pdf")))
            self.assertIn(b"qbar-dendrogram", streams)
            image = _assert_png(self, Path(tmp) / "circular.png")
            self.assertGreater(_dark_inner(image), 10)

    def test_single_k_donor_legend(self):
        rng = np.random.default_rng(5)
        k = 4
        n = 16
        q = _q(n, k, rng)
        donors = ["donor-a", "donor-b", "donor-c", "donor-d"]
        with tempfile.TemporaryDirectory() as tmp:
            write_circular_files(
                tmp, ks=[k], aligned={k: q}, colors_by_k=_colors([k]),
                column_labels_by_k={k: donors},
            )
            svg = _assert_svg(self, Path(tmp) / "circular.svg")
            self.assertIn('id="legend"', svg)
            for name in donors:
                self.assertIn(name, svg)
            self.assertIn("K=4", svg)
            _assert_pdf(self, Path(tmp) / "circular.pdf")
            _assert_png(self, Path(tmp) / "circular.png")

    def test_smoke_n500(self):
        rng = np.random.default_rng(6)
        ks = [2, 3, 4, 5, 6]
        n = 500
        groups = ["A"] * 125 + ["B"] * 125 + ["C"] * 125 + ["D"] * 125
        aligned = {k: _q(n, k, rng) for k in ks}
        with tempfile.TemporaryDirectory() as tmp:
            started = time.perf_counter()
            paths = write_circular_files(
                tmp, ks=ks, aligned=aligned, colors_by_k=_colors(ks), groups=groups,
            )
            elapsed = time.perf_counter() - started
            self.assertLess(elapsed, 3.0, "N=500 circular figure took %.3fs" % elapsed)
            svg_path = Path(tmp) / "circular.svg"
            pdf_path = Path(tmp) / "circular.pdf"
            png_path = Path(tmp) / "circular.png"
            self.assertLess(svg_path.stat().st_size, 4_000_000)
            self.assertLess(pdf_path.stat().st_size, 6_000_000)
            _assert_svg(self, svg_path)
            _assert_pdf(self, pdf_path)
            _assert_png(self, png_path)
            self.assertEqual({path.name for path in paths}, {
                "circular.svg", "circular.pdf", "circular.png",
            })

    def test_degenerate_linkage(self):
        from scipy.cluster.hierarchy import linkage
        rng = np.random.default_rng(7)
        n = 8
        k = 2
        q = _q(n, k, rng)
        empty = {
            "layers": [{"kind": "samples", "Z": np.zeros((0, 4)), "ranks": list(range(n))}],
        }
        # Valid topology, every merge height 0. Must not divide by that height.
        flat_z = np.array(linkage(q, method="average", metric="euclidean"), copy=True)
        flat_z[:, 2] = 0.0
        flat = {"layers": [{"kind": "samples", "Z": flat_z, "ranks": list(range(n))}]}
        blank = {"layers": [{"kind": "samples", "Z": np.zeros((n - 1, 4)), "ranks": list(range(n))}]}
        with tempfile.TemporaryDirectory() as tmp:
            write_circular_files(
                tmp, ks=[k], aligned={k: q}, colors_by_k=_colors([k]), dendrogram=empty,
            )
            _assert_svg(self, Path(tmp) / "circular.svg")
        with tempfile.TemporaryDirectory() as tmp:
            write_circular_files(
                tmp, ks=[k], aligned={k: q}, colors_by_k=_colors([k]), dendrogram=blank,
            )
            _assert_svg(self, Path(tmp) / "circular.svg")
            _assert_pdf(self, Path(tmp) / "circular.pdf")
        with tempfile.TemporaryDirectory() as tmp:
            write_circular_files(
                tmp, ks=[k], aligned={k: q}, colors_by_k=_colors([k]), dendrogram=flat,
            )
            svg = _assert_svg(self, Path(tmp) / "circular.svg")
            self.assertIn('id="dendrogram"', svg)
            _assert_pdf(self, Path(tmp) / "circular.pdf")
            _assert_png(self, Path(tmp) / "circular.png")

    def test_ring_order_and_label_gap(self):
        # Inner ring is column 0 (red). Outer ring is the last column (blue).
        # The opening centered on 12 o'clock stays empty of those bars.
        ks = [2, 3]
        aligned = {
            2: np.array([[1.0, 0.0]]),
            3: np.array([[0.0, 0.0, 1.0]]),
        }
        colors = {2: [RED, BLUE], 3: [RED, GREEN, BLUE]}
        with tempfile.TemporaryDirectory() as tmp:
            write_circular_files(tmp, ks=ks, aligned=aligned, colors_by_k=colors)
            image = _assert_png(self, Path(tmp) / "circular.png")
            runs = _ray_runs(image, 270.0)
            kinds = [kind for kind, _count in runs if kind in ("red", "blue")]
            self.assertEqual(kinds, ["red", "blue"])
            red_count = next(count for kind, count in runs if kind == "red")
            blue_count = next(count for kind, count in runs if kind == "blue")
            self.assertGreater(red_count, 15)
            self.assertGreater(blue_count, 15)
            blue_at = _first_distance(image, 270.0, "blue")
            gap = _pixel_at(image, blue_at, 98.0)
            self.assertTrue(_is_white(gap), "label gap pixel is %s" % (gap,))
        split = {2: np.array([[0.25, 0.75]])}
        split_colors = {2: [RED, BLUE]}
        with tempfile.TemporaryDirectory() as tmp:
            write_circular_files(tmp, ks=[2], aligned=split, colors_by_k=split_colors)
            image = _assert_png(self, Path(tmp) / "circular.png")
            runs = _ray_runs(image, 270.0)
            kinds = [kind for kind, _count in runs if kind in ("red", "blue")]
            self.assertEqual(kinds, ["red", "blue"])
            red_count = next(count for kind, count in runs if kind == "red")
            blue_count = next(count for kind, count in runs if kind == "blue")
            self.assertGreater(blue_count, red_count * 2)

    def test_does_not_overwrite(self):
        rng = np.random.default_rng(8)
        k = 2
        q = _q(4, k, rng)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "circular.svg"
            path.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_circular_files(
                    tmp, ks=[k], aligned={k: q}, colors_by_k=_colors([k]),
                )
            self.assertEqual(path.read_text(encoding="utf-8"), "keep")
            self.assertFalse((Path(tmp) / "circular.png").exists())

    def test_admixture_scale_vector_is_compact(self):
        # N=2448, K=2..12, 12 contiguous groups. Within a group the profile
        # is shared, plus 1e-5 slivers and noise below the merge tolerance.
        rng = np.random.default_rng(2448)
        n = 2448
        n_groups = 12
        names = ["G%02d" % index for index in range(n_groups)]
        edges = np.linspace(0, n, n_groups + 1, dtype=int)
        groups = []
        for name, left, right in zip(names, edges[:-1], edges[1:]):
            groups.extend([name] * int(right - left))
        ks = list(range(2, 13))
        palette = circular_palette(12)
        aligned = {}
        colors = {}
        for k in ks:
            base = np.zeros((n_groups, k), dtype=float)
            for group_index in range(n_groups):
                first = group_index % k
                second = (group_index * 3 + 1) % k
                if second == first:
                    second = (first + 1) % k
                base[group_index, first] = 0.62
                base[group_index, second] = 0.38
            q = np.repeat(base, np.diff(edges), axis=0)
            q[np.arange(n), np.arange(n) % k] += 1e-5
            q += rng.normal(0.0, 0.0004, size=q.shape)
            q[q < 0.0] = 0.0
            q /= q.sum(axis=1, keepdims=True)
            aligned[k] = q
            colors[k] = palette[:k]
        started = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            count = guard_circular_vector_run(
                ks, aligned, "both", groups=groups, colors_by_k=colors,
            )
            self.assertGreater(count, 0)
            self.assertLessEqual(count, 200_000)
            write_circular_files(
                tmp, ks=ks, aligned=aligned, colors_by_k=colors, groups=groups,
                vector="both", png=False, width=1600,
            )
            elapsed = time.perf_counter() - started
            svg_path = Path(tmp) / "circular.svg"
            pdf_path = Path(tmp) / "circular.pdf"
            svg = svg_path.read_text(encoding="utf-8")
            pdf = pdf_path.read_bytes()
            self.assertLess(svg_path.stat().st_size, 2_000_000)
            self.assertLess(max(len(line) for line in svg.splitlines()), 100_000)
            self.assertTrue(all(
                len(line.encode("utf-8")) <= 80_000 for line in svg.splitlines()
            ))
            self.assertTrue(svg.rstrip().endswith("</svg>"))
            ET.fromstring(svg)
            self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))
            ns = "{http://www.w3.org/2000/svg}"
            paths = [
                el for el in ET.fromstring(svg).iter(ns + "path") if el.get("data-k")
            ]
            present = {}
            for el in paths:
                present.setdefault(int(el.get("data-k")), 0)
                present[int(el.get("data-k"))] += 1
            for k in ks:
                self.assertGreaterEqual(present.get(k, 0), 1)
            self.assertGreaterEqual(len(paths), len(ks) * 2)
            self.assertLess(elapsed, 20.0)

    def test_guard_refuses_before_any_file(self):
        aligned = {2: np.array([[0.7, 0.3], [0.2, 0.8]])}
        colors = {2: [RED, BLUE]}
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "not-yet")
            with self.assertRaises(SystemExit) as caught:
                write_circular_files(
                    out, ks=[2], aligned=aligned, colors_by_k=colors,
                    groups=["A", "B"], vector="both", png=True, vector_cap=0,
                )
            self.assertIn("--vector off", str(caught.exception))
            self.assertIn("smaller K range", str(caught.exception))
            self.assertFalse(os.path.exists(out))
        self.assertEqual(guard_circular_vector_run([2], aligned, "off", colors_by_k=colors), 0)
        kept = guard_circular_vector_run(
            [2], aligned, "svg", colors_by_k=colors, groups=["A", "B"], cap=200_000,
        )
        self.assertGreater(kept, 0)

    def test_label_fonts_scale_with_width(self):
        rng = np.random.default_rng(22)
        ks = [2, 3]
        n = 24
        groups = ["North"] * 12 + ["South"] * 12
        aligned = {k: _q(n, k, rng) for k in ks}
        colors = _colors(ks)
        ns = "{http://www.w3.org/2000/svg}"
        sizes = {}
        for width in (2200, 3000):
            with tempfile.TemporaryDirectory() as tmp:
                write_circular_files(
                    tmp, ks=ks, aligned=aligned, colors_by_k=colors, groups=groups,
                    vector="svg", png=True, width=width,
                )
                with Image.open(Path(tmp) / "circular.png") as image:
                    self.assertEqual(image.size, (width, width))
                root = ET.fromstring(Path(tmp, "circular.svg").read_text(encoding="utf-8"))
                def font_sizes(element_id):
                    node = root.find(".//%sg[@id='%s']" % (ns, element_id))
                    self.assertIsNotNone(node)
                    found = [
                        float(el.get("font-size"))
                        for el in node.iter(ns + "text")
                    ]
                    self.assertTrue(found)
                    return min(found)
                sizes[width] = (font_sizes("group-labels"), font_sizes("k-labels"))
        group_2200, k_2200 = sizes[2200]
        group_3000, k_3000 = sizes[3000]
        self.assertGreaterEqual(group_2200, 34.0)
        self.assertGreaterEqual(k_2200, 30.0)
        self.assertGreaterEqual(group_2200, circular_label_px(2200, "group") - 0.6)
        self.assertGreaterEqual(k_2200, circular_label_px(2200, "k") - 0.6)
        self.assertGreater(group_3000, group_2200)
        self.assertGreater(k_3000, k_2200)
        self.assertGreaterEqual(group_3000, circular_label_px(3000, "group") - 0.6)

    def test_k_labels_hold_7pt_on_eleven_rings(self):
        # 178 mm at 300 dpi, K=2..12, the same ring count as demo/2448.
        dpi = 300
        width = int(round(178.0 / 25.4 * dpi))
        n_groups = 12
        per_group = 8
        n = n_groups * per_group
        ks = list(range(2, 13))
        groups = []
        for index in range(n_groups):
            groups.extend(["G%02d" % index] * per_group)
        palette = circular_palette(12)
        aligned = {}
        colors = {}
        for k in ks:
            q = np.zeros((n, k))
            q[:, 0] = 0.62
            q[:, 1 % k] = 0.38
            aligned[k] = q
            colors[k] = palette[:k]
        with tempfile.TemporaryDirectory() as tmp:
            write_circular_files(
                tmp, ks=ks, aligned=aligned, colors_by_k=colors, groups=groups,
                vector="svg", png=False, width=width, dpi=dpi,
            )
            root = ET.fromstring(Path(tmp, "circular.svg").read_text(encoding="utf-8"))
            ns = "{http://www.w3.org/2000/svg}"
            node = root.find(".//%sg[@id='k-labels']" % ns)
            self.assertIsNotNone(node)
            sizes = [
                float(el.get("font-size"))
                for el in node.iter(ns + "text")
            ]
            self.assertEqual(len(sizes), 11)
            points = [px * 72.0 / float(dpi) for px in sizes]
            self.assertGreaterEqual(min(points), 7.0)

    def test_svg_path_lines_reserve_the_closing_quote(self):
        from qbar.plot_circular import SVG_LINE_BUDGET, _emit_ring_path
        # Long enough that appending "/> on the same line would pass 80_000.
        path = "M0,0" + ("l1,0" * (SVG_LINE_BUDGET // 4))
        lines = []
        _emit_ring_path(lines, 12, "#0072B2", [path, path])
        self.assertGreater(len(lines), 2)
        for line in lines:
            self.assertLessEqual(len(line.encode("utf-8")), SVG_LINE_BUDGET)
        self.assertTrue(lines[-1].endswith('"/>'))

    def test_default_palette_is_deuteranopia_safe(self):
        colors = circular_palette(8)
        self.assertEqual(list(CIRCULAR_PALETTE[:8]), colors)
        self.assertEqual(colors[0].lower(), "#0072b2")
        self.assertEqual(colors[1].lower(), "#e69f00")
        lowered = [item.lower() for item in colors]
        self.assertNotIn("#e41a1c", lowered)
        self.assertNotIn("#4daf4a", lowered)
        self.assertEqual(len(set(lowered)), 8)
        with tempfile.TemporaryDirectory() as tmp:
            write_circular_files(
                tmp, ks=[2], aligned={2: np.array([[1.0, 0.0]])},
                colors_by_k={2: [RED, BLUE]}, vector="svg", png=False,
            )
            svg = Path(tmp, "circular.svg").read_text(encoding="utf-8")
            self.assertIn(RED, svg.lower())

    def test_matplotlib_not_imported(self):
        self.assertNotIn("matplotlib", sys.modules)


def _dark_inner(image):
    arr = np.asarray(image)
    height, width = arr.shape[:2]
    cy = (height - 1) / 2.0
    cx = (width - 1) / 2.0
    ys, xs = np.ogrid[:height, :width]
    distance = np.hypot(xs - cx, ys - cy)
    region = (distance > 40) & (distance < 280)
    pix = arr[region]
    dark = (pix[:, 0] < 80) & (pix[:, 1] < 90) & (pix[:, 2] < 110)
    return int(dark.sum())


def _pixel_at(image, distance, math_deg):
    width, height = image.size
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    rad = math.radians(math_deg)
    x = int(round(cx + distance * math.cos(rad)))
    y = int(round(cy - distance * math.sin(rad)))
    return image.getpixel((x, y))


def _first_distance(image, math_deg, kind):
    width, height = image.size
    for distance in range(1, int(min(width, height) / 2)):
        if _kind(_pixel_at(image, distance, math_deg)) == kind:
            return distance + 8
    raise AssertionError("no %s pixel on the ray" % kind)


def _ray_runs(image, math_deg):
    width, height = image.size
    runs = []
    current = None
    count = 0
    for distance in range(0, int(min(width, height) / 2) - 2):
        kind = _kind(_pixel_at(image, distance, math_deg))
        if kind == current:
            count += 1
        else:
            if current is not None and count >= 8:
                runs.append((current, count))
            current = kind
            count = 1
    if current is not None and count >= 8:
        runs.append((current, count))
    return runs


def _kind(pixel):
    if _is_white(pixel):
        return "white"
    if _near(pixel, (228, 26, 28)):
        return "red"
    if _near(pixel, (55, 126, 184)):
        return "blue"
    return "other"


def _near(pixel, target, tol=18):
    return all(abs(int(channel) - int(goal)) <= tol for channel, goal in zip(pixel, target))


def _is_white(pixel):
    return all(int(channel) >= 245 for channel in pixel[:3])


class CircularCliTests(unittest.TestCase):
    def _q(self, folder, name, rows):
        path = os.path.join(folder, name)
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(" ".join("%.6f" % value for value in row) + "\n")
        return path

    def test_cli_grouped_circular_core_group(self):
        import os
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            q2 = self._q(folder, "t.2.Q", [[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
            q3 = self._q(folder, "t.3.Q", [
                [0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.1, 0.1, 0.8],
            ])
            ids = os.path.join(folder, "ids.txt")
            groups = os.path.join(folder, "groups.tsv")
            with open(ids, "w", encoding="utf-8") as handle:
                handle.write("s1\ns2\ns3\ns4\n")
            with open(groups, "w", encoding="utf-8") as handle:
                handle.write("id\tgroup\ns1\tA\ns2\tA\ns3\tB\ns4\tB\n")
            out = os.path.join(folder, "out")
            code = qbar.main([
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--id-col", "id", "--group-col", "group",
                "--align-method", "greedy",
                "--circular", "--circular-core-group", "A",
                "--vector", "off", "--outdir", out,
            ])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.isfile(os.path.join(out, "panel.png")))
            self.assertTrue(os.path.isfile(os.path.join(out, "circular.png")))

    def test_cli_ungrouped_global_hclust_draws_sample_tree(self):
        import os
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            q2 = self._q(folder, "t.2.Q", [
                [0.95, 0.05], [0.90, 0.10], [0.10, 0.90], [0.05, 0.95],
            ])
            q3 = self._q(folder, "t.3.Q", [
                [0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.1, 0.2, 0.7],
            ])
            q4 = self._q(folder, "t.4.Q", [
                [0.7, 0.1, 0.1, 0.1], [0.6, 0.2, 0.1, 0.1],
                [0.1, 0.1, 0.2, 0.6], [0.1, 0.1, 0.1, 0.7],
            ])
            ids = os.path.join(folder, "ids.txt")
            with open(ids, "w", encoding="utf-8") as handle:
                handle.write("s1\ns2\ns3\ns4\n")
            out = os.path.join(folder, "out")
            code = qbar.main([
                "--q", q2, q3, q4, "--ids", ids,
                "--order-mode", "global-hclust", "--dendrogram", "top",
                "--circular", "--vector", "svg", "--outdir", out,
            ])
            self.assertEqual(code, 0)
            svg = Path(out, "circular.svg").read_text(encoding="utf-8")
            ET.fromstring(svg)
            self.assertIn('id="dendrogram"', svg)
            self.assertTrue(os.path.isfile(os.path.join(out, "panel.png")))


if __name__ == "__main__":
    unittest.main()
