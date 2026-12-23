"""Round-3 fixes: circular glyph padding and clumpp-full fail-fast.

From a checkout: python3 -m unittest test_mer_r3_fixes.py
"""
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

if os.environ.get("QBAR_TEST_INSTALLED") == "1":
    _checkout = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [
        entry for entry in sys.path
        if os.path.abspath(entry or os.getcwd()) != _checkout
    ]
    del _checkout

import qbar
import qbar.align as align
from qbar.messages import text as qbar_text
from qbar.plot_circular import _Text, _font, _glyph_plate, _paint_text, _rgb


_GLYPHS = ("K=12", "C12")
_FONT_PX = 58
_PAD = 2


def _ink(alpha):
    ys, xs = np.nonzero(alpha)
    return alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _reference_ink(text, font, fill):
    canvas = Image.new("RGBA", (400, 200), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((40, 40), text, font=font, fill=fill, anchor="lt")
    return _ink(np.asarray(canvas)[:, :, 3])


def _legacy_plate(text, font, fill):
    """The old mix: default getbbox offset, then anchor='lt'."""
    bbox = font.getbbox(text)
    width = int(bbox[2] - bbox[0]) + _PAD * 2
    height = int(bbox[3] - bbox[1]) + _PAD * 2
    plate = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(plate).text(
        (_PAD - bbox[0], _PAD - bbox[1]), text, font=font, fill=fill, anchor="lt",
    )
    return plate


def _ladder(ks, n=2):
    q_by_k = {}
    for k in ks:
        matrix = np.zeros((n, k), dtype=float)
        matrix[:, 0] = 1.0
        q_by_k[k] = matrix
    return q_by_k, ["A"] * n


def _limit_message(method, k1=9):
    return qbar_text("clumpp_perm_limit", "en", method=method, k1=k1)


class GlyphPlateTests(unittest.TestCase):
    def test_k12_and_c12_stay_inside_with_a_clear_margin(self):
        font = _font(_FONT_PX)
        fill = _rgb("#000000") + (255,)
        for text in _GLYPHS:
            legacy_y = _PAD - font.getbbox(text)[1]
            self.assertLess(legacy_y, 0)
            plate = _glyph_plate(text, font, "#000000")
            alpha = np.asarray(plate)[:, :, 3]
            self.assertGreater(int(alpha.sum()), 0)
            self.assertEqual(int(alpha[0].sum()), 0)
            self.assertEqual(int(alpha[-1].sum()), 0)
            self.assertEqual(int(alpha[:, 0].sum()), 0)
            self.assertEqual(int(alpha[:, -1].sum()), 0)
            ys, xs = np.nonzero(alpha)
            self.assertGreaterEqual(int(ys.min()), 1)
            self.assertGreaterEqual(int(xs.min()), 1)
            self.assertLessEqual(int(ys.max()), alpha.shape[0] - 2)
            self.assertLessEqual(int(xs.max()), alpha.shape[1] - 2)
            reference = _reference_ink(text, font, fill)
            self.assertTrue(np.array_equal(_ink(alpha), reference))
            legacy = np.asarray(_legacy_plate(text, font, fill))[:, :, 3]
            self.assertGreater(int(legacy[0].sum()), 0)
            self.assertFalse(np.array_equal(_ink(legacy), reference))

    def test_paint_text_pastes_the_unclipped_plate(self):
        font = _font(_FONT_PX)
        plate = _glyph_plate("K=12", font, "#000000")
        item = _Text(250.0, 150.0, "K=12", float(_FONT_PX), "#000000", 0.0)
        canvas = Image.new("RGB", (500, 300), (255, 255, 255))
        _paint_text(canvas, item, 1.0)
        expected = Image.new("RGB", (500, 300), (255, 255, 255))
        rw, rh = plate.size
        px = int(round(item.x - rw / 2.0))
        py = int(round(item.y - rh / 2.0))
        expected.paste(plate, (px, py), plate)
        self.assertTrue(np.array_equal(np.asarray(canvas), np.asarray(expected)))

    def test_rotation_uses_the_padded_plate(self):
        canvas = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
        seen = []
        real_rotate = Image.Image.rotate

        def spy(self, angle, *args, **kwargs):
            seen.append(np.array(self))
            return real_rotate(self, angle, *args, **kwargs)

        item = _Text(200.0, 120.0, "C12", float(_FONT_PX), "#000000", 90.0)
        with mock.patch.object(Image.Image, "rotate", spy):
            _paint_text(canvas, item, 1.0)
        self.assertEqual(len(seen), 1)
        alpha = seen[0][:, :, 3]
        self.assertEqual(int(alpha[0].sum()), 0)
        self.assertEqual(int(alpha[-1].sum()), 0)
        self.assertEqual(int(alpha[:, 0].sum()), 0)
        self.assertEqual(int(alpha[:, -1].sum()), 0)
        self.assertGreater(int(alpha.sum()), 0)
        self.assertTrue(np.array_equal(
            seen[0], np.asarray(_glyph_plate("C12", _font(_FONT_PX), "#000000")),
        ))


class ClumppFailFastTests(unittest.TestCase):
    def test_over_limit_ladder_does_not_search(self):
        q_by_k, groups = _ladder(range(2, 10))
        for method in ("clumpp-full", "clumpp-greedy"):
            with mock.patch.object(align, "_best_gprime_perm", wraps=align._best_gprime_perm) as spy:
                started = time.perf_counter()
                with self.assertRaises(SystemExit) as caught:
                    qbar.align_qs(
                        q_by_k, groups, "", "all", [], 0.75, True, method,
                    )
                elapsed = time.perf_counter() - started
            self.assertEqual(spy.call_count, 0)
            self.assertLess(elapsed, 0.1)
            self.assertEqual(caught.exception.code, _limit_message(method))

    def test_cli_over_limit_ladder_does_not_search(self):
        q_by_k, _groups = _ladder(range(2, 10))
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for k in range(2, 10):
                path = os.path.join(tmp, "t.%d.Q" % k)
                np.savetxt(path, q_by_k[k], fmt="%.6f")
                paths.append(path)
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w", encoding="utf-8") as handle:
                handle.write("a\nb\n")
            out = os.path.join(tmp, "out")
            argv = [
                "--q", *paths, "--ids", ids,
                "--align-method", "clumpp-full", "--outdir", out,
            ]
            with mock.patch.object(align, "_best_gprime_perm", wraps=align._best_gprime_perm) as spy:
                started = time.perf_counter()
                with self.assertRaises(SystemExit) as caught:
                    qbar.main(argv)
                elapsed = time.perf_counter() - started
        self.assertEqual(spy.call_count, 0)
        self.assertLess(elapsed, 0.1)
        self.assertEqual(caught.exception.code, _limit_message("clumpp-full"))

    def test_inside_limit_still_aligns(self):
        n = 4
        q2 = np.zeros((n, 2))
        q2[:2, 0] = 1.0
        q2[2:, 1] = 1.0
        q3 = np.zeros((n, 3))
        q3[:2, 1] = 1.0
        q3[2:, 0] = 1.0
        mask = np.ones(n, dtype=bool)
        expect, _scores = qbar.match_next(q2, q3, mask, "clumpp-full")
        with mock.patch.object(align, "_best_gprime_perm", wraps=align._best_gprime_perm) as spy:
            _aligned, perm, _meta = qbar.align_qs(
                {2: q2, 3: q3}, ["A"] * n, "", "all", [], 0.75, True, "clumpp-full",
            )
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(list(perm[3]), list(expect))
        self.assertEqual(sorted(perm[3]), [0, 1, 2])

    def test_cli_inside_limit_writes_perm(self):
        n = 4
        q2 = np.zeros((n, 2))
        q2[:2, 0] = 1.0
        q2[2:, 1] = 1.0
        q3 = np.zeros((n, 3))
        q3[:2, 1] = 1.0
        q3[2:, 0] = 1.0
        with tempfile.TemporaryDirectory() as tmp:
            np.savetxt(os.path.join(tmp, "t.2.Q"), q2, fmt="%.6f")
            np.savetxt(os.path.join(tmp, "t.3.Q"), q3, fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w", encoding="utf-8") as handle:
                handle.write("".join("s%d\n" % i for i in range(n)))
            out = os.path.join(tmp, "out")
            code = qbar.main([
                "--q", os.path.join(tmp, "t.2.Q"), os.path.join(tmp, "t.3.Q"),
                "--ids", ids, "--align-method", "clumpp-full", "--outdir", out,
            ])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.isfile(os.path.join(out, "perm_K3.tsv")))

    def test_no_align_does_not_apply_the_limit(self):
        q_by_k, groups = _ladder(range(2, 10))
        with mock.patch.object(align, "_best_gprime_perm", wraps=align._best_gprime_perm) as spy:
            aligned, _perm, meta = qbar.align_qs(
                q_by_k, groups, "", "all", [], 0.75, False, "clumpp-full",
            )
        self.assertEqual(spy.call_count, 0)
        self.assertEqual(meta, {})
        self.assertEqual(sorted(aligned), list(range(2, 10)))
