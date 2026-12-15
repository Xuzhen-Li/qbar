#!/usr/bin/env python3
"""Small checks for qbar.

From a checkout: python3 -m unittest test_qbar.py
That imports the repository's qbar.py launcher.

Set QBAR_TEST_INSTALLED=1 to import the installed qbar package instead.
The directory that contains this file is removed from sys.path first, so the
root qbar.py launcher does not shadow the installed package. Run that with
the interpreter that has qbar installed, from the checkout or from another
directory:

    QBAR_TEST_INSTALLED=1 python -m unittest test_qbar.py
"""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

if os.environ.get("QBAR_TEST_INSTALLED") == "1":
    _checkout = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [
        entry for entry in sys.path
        if os.path.abspath(entry or os.getcwd()) != _checkout
    ]
    del _checkout

import qbar


def _read_checkout(name):
    """Read a file next to this test. Skip when the checkout file is absent."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if not os.path.isfile(path):
        raise unittest.SkipTest("checkout file is not next to the test: %s" % name)
    with open(path, encoding="utf-8") as handle:
        return handle.read()


class SortTests(unittest.TestCase):
    def test_blocks_iid_and_hclust_only_moves_its_group(self):
        iids = ["b", "a", "d", "c"]
        groups = ["A", "A", "B", "B"]
        q = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ])
        order, spans = qbar.build_order(
            iids, groups, ["A", "B"], "iid", {"B": "hclust"}, "NA",
            q, q, None, None,
        )
        names = [iids[i] for i in order]
        self.assertEqual(names[:2], ["a", "b"])
        self.assertEqual(set(names[2:]), {"c", "d"})
        self.assertEqual([s["name"] for s in spans], ["A", "B"])

    def test_within_q_uses_the_group_majority_column(self):
        iids = ["low", "high", "other"]
        groups = ["A", "A", "B"]
        q = np.array([
            [0.2, 0.8],
            [0.9, 0.1],
            [0.0, 1.0],
        ])
        order, _spans = qbar.build_order(
            iids, groups, ["A", "B"], "q", {}, "NA",
            q, q, None, None,
        )
        self.assertEqual([iids[i] for i in order], ["high", "low", "other"])

    def test_sort_col_overrides_every_block(self):
        iids = ["low", "high"]
        groups = ["A", "A"]
        q = np.array([[0.2, 0.8], [0.9, 0.1]])
        order, _spans = qbar.build_order(
            iids, groups, ["A"], "q", {}, "NA",
            q, q, 2, None,
        )
        self.assertEqual([iids[i] for i in order], ["low", "high"])

    def test_order_file_exact_and_leftover_keeps_input_order(self):
        iids = ["a", "b", "c"]
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "ord.txt")
            with open(path, "w") as f:
                f.write("# comment\nb\n")
            order = qbar.order_from_file(path, iids)
            table = os.path.join(td, "order.tsv")
            with open(table, "w") as f:
                f.write("rank\tiid\tgroup\n2\tb\tA\n")
            order_tbl = qbar.order_from_file(table, iids)
        self.assertEqual([iids[i] for i in order], ["b", "a", "c"])
        self.assertEqual([iids[i] for i in order_tbl], ["b", "a", "c"])

    def test_unlisted_groups_follow_blocks_by_name(self):
        iids = ["x", "y", "z"]
        groups = ["C", "A", "B"]
        order, spans = qbar.build_order(
            iids, groups, ["A"], "input", {}, "NA",
            None, None, None, None,
        )
        self.assertEqual([iids[i] for i in order], ["y", "z", "x"])
        self.assertEqual([s["name"] for s in spans], ["A", "B", "C"])


class AlignTests(unittest.TestCase):
    def test_anchor_puts_pure_column_first(self):
        q = np.array([
            [0.1, 0.9],
            [0.8, 0.2],
        ])
        perm = qbar.anchor_perm(q, ["W", "E"], "W")
        self.assertEqual(perm, [1, 0])

    def test_new_column_is_last(self):
        n = 20
        q2 = np.zeros((n, 2))
        q2[:10, 0] = 1.0
        q2[10:, 1] = 1.0
        q3 = np.zeros((n, 3))
        q3[:10, 2] = 1.0
        q3[10:15, 0] = 1.0
        q3[15:, 1] = 1.0
        perm, _rs = qbar.match_next(q2, q3, np.ones(n, dtype=bool))
        self.assertEqual(perm[0], 2)
        self.assertEqual(sorted(perm), [0, 1, 2])
        self.assertEqual(len(perm), 3)

    def test_core_mask_keeps_high_qmax_and_group_fallback(self):
        q = np.array([
            [0.99, 0.01],
            [0.96, 0.04],
            [0.50, 0.50],
            [0.20, 0.80],
            [0.10, 0.90],
        ])
        groups = ["W", "W", "W", "X", "E"]
        mask = qbar.core_mask(q, q, groups, ["W", "E"], 0.75)
        self.assertEqual(mask.tolist(), [True, True, False, False, True])

    def _greedy_vs_hungarian_case(self):
        # raw K=3 columns are blocks A (rows 0-9), B (10-19), C (20-29).
        # aligned K=2: C1 = A 1.0 + B 0.8; C2 = A 0.5 + C 0.2.
        # r = [[0.65, 0.33, -0.98], [0.92, -0.80, -0.11]]
        n = 30
        q3 = np.zeros((n, 3))
        q3[:10, 0] = 1.0
        q3[10:20, 1] = 1.0
        q3[20:, 2] = 1.0
        q2 = np.zeros((n, 2))
        q2[:10, 0] = 1.0
        q2[10:20, 0] = 0.8
        q2[:10, 1] = 0.5
        q2[20:, 1] = 0.2
        return q2, q3, np.ones(n, dtype=bool)

    def test_greedy_and_hungarian_differ(self):
        q2, q3, mask = self._greedy_vs_hungarian_case()
        r = qbar.pearson_matrix(q2, q3, mask)
        g, g_rs = qbar.match_next(q2, q3, mask, "greedy")
        h, h_rs = qbar.match_next(q2, q3, mask, "hungarian")
        self.assertEqual(g, [0, 2, 1])
        self.assertEqual(h, [1, 0, 2])
        self.assertIsNone(h_rs[-1])
        self.assertGreater(sum(h_rs[:-1]), sum(g_rs[:-1]))
        for c in range(2):
            self.assertAlmostEqual(h_rs[c], r[c, h[c]])

    def test_hungarian_is_optimal_by_brute_force(self):
        import itertools
        rng = np.random.default_rng(7)
        for _ in range(20):
            k = int(rng.integers(2, 6))
            q_prev = rng.dirichlet(np.ones(k), size=40)
            q_new = rng.dirichlet(np.ones(k + 1), size=40)
            mask = np.ones(40, dtype=bool)
            r = qbar.pearson_matrix(q_prev, q_new, mask)
            best = max(sum(r[c, p[c]] for c in range(k)) for p in itertools.permutations(range(k + 1), k))
            h, h_rs = qbar.match_next(q_prev, q_new, mask, "hungarian")
            self.assertAlmostEqual(sum(h_rs[:-1]), best)
            self.assertEqual(sorted(h), list(range(k + 1)))

    def test_hungarian_runs_without_scipy(self):
        import builtins
        from unittest import mock
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name.startswith("scipy"):
                raise ImportError("no scipy")
            return real_import(name, *args, **kwargs)

        q2, q3, mask = self._greedy_vs_hungarian_case()
        with mock.patch("builtins.__import__", side_effect=fake_import):
            self.assertEqual(qbar.match_next(q2, q3, mask, "hungarian")[0], [1, 0, 2])
            self.assertEqual(qbar.match_next(q2, q3, mask, "greedy")[0], [0, 2, 1])

    def test_default_method_is_greedy(self):
        q2, q3, mask = self._greedy_vs_hungarian_case()
        self.assertEqual(qbar.match_next(q2, q3, mask), qbar.match_next(q2, q3, mask, "greedy"))
        args = qbar.build_parser().parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertEqual(args.align_method, "greedy")

    def test_cli_align_method_hungarian(self):
        q2, q3, _ = self._greedy_vs_hungarian_case()
        with tempfile.TemporaryDirectory() as tmp:
            for k, q in ((2, q2), (3, q3)):
                np.savetxt(os.path.join(tmp, "t.%d.Q" % k), q + 1e-6, fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w") as f:
                f.write("".join("s%d\n" % i for i in range(30)))
            got = {}
            for m in ("greedy", "hungarian"):
                out = os.path.join(tmp, m)
                qbar.main(["--q", os.path.join(tmp, "t.2.Q"), os.path.join(tmp, "t.3.Q"),
                           "--ids", ids, "--align-method", m, "--outdir", out])
                with open(os.path.join(out, "perm_K3.tsv")) as f:
                    got[m] = [line.split("\t")[1] for line in f.read().splitlines()[1:]]
            self.assertEqual(got["greedy"], ["1", "3", "2"])
            self.assertEqual(got["hungarian"], ["2", "1", "3"])

    def _split_case(self):
        # K=2: C1 = rows 0-9, C2 = rows 10-29. K=3 raw: col 1 = rows 0-9,
        # C2 splits into raw col 2 (0.9 on rows 10-19) and raw col 0 (0.1 on rows 10-19, 1 on 20-29).
        # Against C2, pong_sim is 0.497 for raw 2 and 0.550 for raw 0, so raw 0 keeps C2.
        n = 30
        q2 = np.zeros((n, 2))
        q2[:10, 0] = 1.0
        q2[10:, 1] = 1.0
        q3 = np.zeros((n, 3))
        q3[:10, 1] = 1.0
        q3[10:20, 2] = 0.9
        q3[10:20, 0] = 0.1
        q3[20:, 0] = 1.0
        return q2, q3, np.ones(n, dtype=bool)

    def test_pong_sim_matches_manual_formula(self):
        a = np.array([1.0, 0.5, 0.0, 0.0])
        b = np.array([0.5, 0.5, 0.5, 0.0])
        # N* = first three; sum sq = 0.25 + 0 + 0.25
        self.assertAlmostEqual(qbar.pong_sim(a, b), 1 - np.sqrt(0.5 / 6))
        self.assertAlmostEqual(qbar.pong_sim(a, a), 1.0)

    def test_pong_without_scipy_exits(self):
        import builtins
        from unittest import mock
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name.startswith("scipy"):
                raise ImportError("no scipy")
            return real_import(name, *args, **kwargs)

        q2, q3, mask = self._split_case()
        with mock.patch("builtins.__import__", side_effect=fake_import):
            with self.assertRaises(SystemExit) as cm:
                qbar.match_next_pong(q2, q3, mask)
        self.assertIn("pong", str(cm.exception.code))
        self.assertIn("scipy", str(cm.exception.code))

    def test_pong_split_records_parent(self):
        q2, q3, mask = self._split_case()
        perm, sims, split = qbar.match_next_pong(q2, q3, mask)
        self.assertEqual(perm, [1, 0, 2])
        self.assertEqual(split, {"parent": 1, "pair": (0, 2)})
        self.assertAlmostEqual(sims[0], 1.0)
        self.assertAlmostEqual(sims[1], 1.0)
        self.assertIsNone(sims[2])

    def test_pong_align_tsv_has_split_parent(self):
        q2, q3, _ = self._split_case()
        with tempfile.TemporaryDirectory() as tmp:
            for k, q in ((2, q2), (3, q3)):
                np.savetxt(os.path.join(tmp, "t.%d.Q" % k), q, fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w") as f:
                f.write("".join("s%d\n" % i for i in range(30)))
            out = os.path.join(tmp, "o")
            qbar.main(["--q", os.path.join(tmp, "t.2.Q"), os.path.join(tmp, "t.3.Q"),
                       "--ids", ids, "--align-method", "pong", "--outdir", out])
            with open(os.path.join(out, "align.tsv")) as f:
                lines = f.read().splitlines()
            self.assertEqual(lines[0], "K_to\tn_mask\tpong_sim\tsplit_parent")
            self.assertEqual(lines[1], "3\t30\t1.000 1.000\tC2")

    def test_member_sets_and_jaccard_matrix(self):
        q = np.array([[0.7, 0.3], [0.5, 0.5], [0.2, 0.8]])
        m = np.ones(3, dtype=bool)
        self.assertEqual(qbar.member_sets(q, m, "dominant", 0.5).tolist(),
                         [[True, False], [True, False], [False, True]])
        self.assertEqual(qbar.member_sets(q, m, "threshold", 0.5).tolist(),
                         [[True, False], [True, True], [False, True]])
        q3 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        j = qbar.jaccard_matrix(q, q3, m, "dominant")
        self.assertEqual(j.tolist(), [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])

    def test_jaccard_threshold_differs_from_greedy(self):
        q2, q3, mask = self._greedy_vs_hungarian_case()
        # threshold 0.5 sets: C1 = rows 0-19, C2 = rows 0-9; raw cols are blocks A, B, C
        j = qbar.jaccard_matrix(q2, q3, mask, "threshold", 0.5)
        self.assertEqual(j.tolist(), [[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
        perm, sims = qbar.match_next_jaccard(q2, q3, mask, "threshold", 0.5)
        self.assertEqual(perm, [1, 0, 2])
        self.assertEqual(sims, [0.5, 1.0, None])
        self.assertEqual(qbar.match_next(q2, q3, mask)[0], [0, 2, 1])

    def test_jaccard_is_optimal_by_brute_force(self):
        import itertools
        rng = np.random.default_rng(11)
        for kind in ("dominant", "threshold"):
            for _ in range(10):
                k = int(rng.integers(2, 5))
                q_prev = rng.dirichlet(np.ones(k) * 0.5, size=30)
                q_new = rng.dirichlet(np.ones(k + 1) * 0.5, size=30)
                mask = np.ones(30, dtype=bool)
                j = qbar.jaccard_matrix(q_prev, q_new, mask, kind, 0.3)
                best = max(sum(j[c, p[c]] for c in range(k)) for p in itertools.permutations(range(k + 1), k))
                perm, sims = qbar.match_next_jaccard(q_prev, q_new, mask, kind, 0.3)
                self.assertAlmostEqual(sum(sims[:-1]), best)
                self.assertEqual(sorted(perm), list(range(k + 1)))

    def test_jaccard_without_scipy_exits(self):
        import builtins
        from unittest import mock
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name.startswith("scipy"):
                raise ImportError("no scipy")
            return real_import(name, *args, **kwargs)

        q2, q3, mask = self._greedy_vs_hungarian_case()
        with mock.patch("builtins.__import__", side_effect=fake_import):
            with self.assertRaises(SystemExit) as cm:
                qbar.match_next_jaccard(q2, q3, mask)
        self.assertIn("jaccard", str(cm.exception.code))
        self.assertIn("scipy", str(cm.exception.code))

    def test_cli_jaccard_writes_jaccard_column(self):
        q2, q3, _ = self._greedy_vs_hungarian_case()
        with tempfile.TemporaryDirectory() as tmp:
            for k, q in ((2, q2), (3, q3)):
                np.savetxt(os.path.join(tmp, "t.%d.Q" % k), q, fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w") as f:
                f.write("".join("s%d\n" % i for i in range(30)))
            out = os.path.join(tmp, "o")
            qbar.main(["--q", os.path.join(tmp, "t.2.Q"), os.path.join(tmp, "t.3.Q"), "--ids", ids,
                       "--align-method", "jaccard", "--jaccard-set", "threshold", "--outdir", out])
            with open(os.path.join(out, "align.tsv")) as f:
                self.assertEqual(f.read().splitlines(), ["K_to\tn_mask\tjaccard", "3\t30\t0.500 1.000"])
            with open(os.path.join(out, "perm_K3.tsv")) as f:
                self.assertEqual([l.split("\t")[1] for l in f.read().splitlines()[1:]], ["2", "1", "3"])
        args = qbar.build_parser().parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertEqual((args.jaccard_set, args.jaccard_cut), ("dominant", 0.5))

    def _report(self, method, q2, q3, low=None):
        groups = ["A"] * 10 + ["B"] * 10 + ["C"] * (q2.shape[0] - 20)
        aligned, perm, meta = qbar.align_qs({2: q2, 3: q3}, groups, "", "all", [], 0.75, True, method)
        rows, cut = qbar.align_report_rows(aligned, meta, groups, method, perm, low)
        return rows, cut, aligned

    def test_report_greedy_and_hungarian(self):
        q2, q3, _ = self._greedy_vs_hungarian_case()
        for method, raws, parent in (("greedy", [1, 3, 2], "C1"), ("hungarian", [2, 1, 3], "C2")):
            rows, cut, aligned = self._report(method, q2, q3)
            self.assertEqual(cut, 0.5)
            self.assertEqual([r["raw_column"] for r in rows], raws)
            self.assertEqual([r["matched_from"] for r in rows], ["C1", "C2", "new"])
            self.assertEqual(rows[0]["similarity"], rows[0]["pearson"])
            self.assertEqual(rows[2]["split_parent"], parent)
            self.assertEqual(rows[2]["runner_up"], "C2" if parent == "C1" else "C1")
            self.assertEqual(rows[0]["runner_up"], "")
            self.assertEqual(rows[2]["low_confidence"], "NA")
        rows, _cut, _a = self._report("greedy", q2, q3)
        self.assertEqual(rows[1]["low_confidence"], "yes")  # r = -0.11
        self.assertEqual(rows[0]["top_groups_mean"].split(";")[0], "A:1.000")

    def test_report_split_parent_share(self):
        prev = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
        c, share, ru, ru_share = qbar.split_parent_of(prev, np.array([0.0, 1.0, 1.0]), np.ones(3, dtype=bool))
        self.assertEqual((c, ru), (1, 0))
        self.assertAlmostEqual(share, 0.75)
        self.assertAlmostEqual(ru_share, 0.25)
        # tie goes to the lower column
        c, share, ru, ru_share = qbar.split_parent_of(prev, np.array([0.0, 1.0, 0.0]), np.ones(3, dtype=bool))
        self.assertEqual((c, ru, share, ru_share), (0, 1, 0.5, 0.5))

    def test_report_zero_new_column_is_na(self):
        prev = np.array([[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(qbar.split_parent_of(prev, np.zeros(2), np.ones(2, dtype=bool)), (None, None, None, None))
        n = 30
        q2 = np.zeros((n, 2))
        q2[:15, 0] = 1.0
        q2[15:, 1] = 1.0
        q3 = np.zeros((n, 3))
        q3[:15, 0] = 1.0
        q3[15:, 1] = 1.0
        for method in qbar.ALIGN_METHODS:
            rows, _cut, _a = self._report(method, q2, q3)
            new = rows[2]
            self.assertEqual(new["matched_from"], "new")
            self.assertEqual((new["split_parent"], new["parent_share"], new["runner_up"], new["runner_up_share"]),
                             ("NA", "NA", "NA", "NA"), method)

    def test_report_txt_zero_new_column_prints_na(self):
        n = 30
        q2 = np.zeros((n, 2))
        q2[:15, 0] = 1.0
        q2[15:, 1] = 1.0
        q3 = np.zeros((n, 3))
        q3[:15, 0] = 1.0
        q3[15:, 1] = 1.0
        groups = ["A"] * 10 + ["B"] * 10 + ["C"] * (n - 20)
        for method in qbar.ALIGN_METHODS:
            aligned, perm, meta = qbar.align_qs({2: q2, 3: q3}, groups, "", "all", [], 0.75, True, method)
            with tempfile.TemporaryDirectory() as d:
                qbar.write_align_report(d, aligned, meta, groups, method, perm)
                with open(os.path.join(d, "align_report.txt")) as f:
                    line = [x for x in f if " new, split from " in x][0]
            self.assertIn("C3 new, split from NA (parent share NA; runner-up NA NA)", line, method)

    def test_report_pong_uses_split_pair(self):
        q2, q3, _ = self._split_case()
        rows, cut, _a = self._report("pong", q2, q3)
        self.assertEqual(cut, 0.8)
        self.assertEqual(rows[2]["split_parent"], "C2")
        self.assertEqual(rows[2]["parent_share"], "1.000")
        self.assertEqual((rows[2]["runner_up"], rows[2]["runner_up_share"]), ("C1", "0.000"))
        self.assertEqual(rows[0]["similarity"], "1.000")
        self.assertEqual(rows[2]["top_groups_dominant"], "B:10")

    def test_report_jaccard_and_low_override(self):
        q2, q3, _ = self._greedy_vs_hungarian_case()
        rows, cut, _a = self._report("jaccard", q2, q3, low=0.6)
        self.assertEqual(cut, 0.6)
        self.assertEqual([r["low_confidence"] for r in rows], ["yes", "no", "NA"])
        self.assertNotEqual(rows[0]["similarity"], rows[0]["pearson"])

    def test_low_confidence_matches_printed_similarity(self):
        # 0.4996 prints as 0.500. The stored flag must follow that printed number.
        sim = 0.4996
        self.assertEqual("%.3f" % sim, "0.500")
        self.assertLess(sim, 0.5)
        prev = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        new = np.array([[1.0, 0.0, 0.0], [0.8, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.2, 0.8]])
        mask = np.ones(4, dtype=bool)
        aligned = {2: prev, 3: new}
        perm = {3: [0, 1, 2]}
        groups = ["A", "A", "B", "B"]
        meta = {3: {"n_mask": 4, "pearson": [sim, 0.9, None], "mask": mask}}
        rows, cut = qbar.align_report_rows(aligned, meta, groups, "greedy", perm, 0.5)
        self.assertEqual(cut, 0.5)
        self.assertEqual(rows[0]["similarity"], "0.500")
        self.assertEqual(rows[0]["low_confidence"], "no")
        below = 0.4944
        self.assertEqual("%.3f" % below, "0.494")
        self.assertLess(below, 0.5)
        meta_below = {3: {"n_mask": 4, "pearson": [below, 0.9, None], "mask": mask}}
        rows_below, _cut = qbar.align_report_rows(aligned, meta_below, groups, "greedy", perm, 0.5)
        self.assertEqual(rows_below[0]["similarity"], "0.494")
        self.assertEqual(rows_below[0]["low_confidence"], "yes")

    def test_tied_or_low_confidence_new_column_is_not_called_a_split(self):
        # Shares [0.5, 0.5]. The lower column stays in the TSV. The text must not say "split from".
        prev = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
        new_col = np.array([0.0, 1.0, 0.0])
        parent, share, runner, runner_share = qbar.split_parent_of(prev, new_col, np.ones(3, dtype=bool))
        self.assertEqual((parent, share, runner, runner_share), (0, 0.5, 1, 0.5))
        new = np.column_stack([prev, new_col])
        groups = ["A", "B", "C"]
        meta = {3: {"n_mask": 3, "pearson": [1.0, 1.0, None], "mask": np.ones(3, dtype=bool)}}
        with tempfile.TemporaryDirectory() as d:
            qbar.write_align_report(d, {2: prev, 3: new}, meta, groups, "greedy", {3: [0, 1, 2]})
            with open(os.path.join(d, "align_report.tsv")) as f:
                tied_row = f.read().splitlines()[-1].split("\t")
            with open(os.path.join(d, "align_report.txt")) as f:
                tied_txt = f.read()
        self.assertEqual(tied_row[8], "C1")
        self.assertEqual((tied_row[9], tied_row[11]), ("0.500", "0.500"))
        self.assertIn("parent not identified", tied_txt)
        self.assertNotIn("split from", tied_txt)

        # New column is exactly old column 1. A matched similarity of 0 is under the 0.5 cut.
        prev2 = np.array([[1.0, 0.0], [0.0, 1.0]])
        new2 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        parent2, share2, runner2, runner_share2 = qbar.split_parent_of(
            prev2, new2[:, 2], np.ones(2, dtype=bool))
        self.assertEqual((parent2, share2, runner2, runner_share2), (1, 1.0, 0, 0.0))
        meta2 = {3: {"n_mask": 2, "pearson": [0.0, 1.0, None], "mask": np.ones(2, dtype=bool)}}
        with tempfile.TemporaryDirectory() as d:
            rows = qbar.write_align_report(
                d, {2: prev2, 3: new2}, meta2, ["A", "B"], "greedy", {3: [0, 1, 2]})
            with open(os.path.join(d, "align_report.tsv")) as f:
                low_row = f.read().splitlines()[-1].split("\t")
            with open(os.path.join(d, "align_report.txt")) as f:
                low_txt = f.read()
        self.assertEqual(rows[0]["low_confidence"], "yes")
        self.assertEqual(low_row[8], "C2")
        self.assertIn("not a split", low_txt)
        self.assertNotIn("split from", low_txt)

    def test_cli_report_is_opt_in(self):
        q2, q3, _ = self._greedy_vs_hungarian_case()
        with tempfile.TemporaryDirectory() as tmp:
            for k, q in ((2, q2), (3, q3)):
                np.savetxt(os.path.join(tmp, "t.%d.Q" % k), q, fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w") as f:
                f.write("".join("s%d\n" % i for i in range(30)))
            base = ["--q", os.path.join(tmp, "t.2.Q"), os.path.join(tmp, "t.3.Q"), "--ids", ids]
            qbar.main(base + ["--outdir", os.path.join(tmp, "a")])
            self.assertFalse(os.path.exists(os.path.join(tmp, "a", "align_report.tsv")))
            for m in qbar.ALIGN_METHODS:
                out = os.path.join(tmp, m)
                qbar.main(base + ["--align-method", m, "--align-report", "--outdir", out])
                with open(os.path.join(out, "align_report.tsv")) as f:
                    lines = f.read().splitlines()
                self.assertEqual(lines[0].split("\t"), list(qbar.REPORT_COLS))
                self.assertEqual(len(lines), 4)
                with open(os.path.join(out, "align_report.txt")) as f:
                    txt = f.read()
                self.assertIn("method: %s" % m, txt)
                self.assertIn("K=2 -> K=3", txt)
                self.assertIn("runner-up", txt)

    def _hc_q(self):
        rng = np.random.default_rng(3)
        return rng.dirichlet(np.ones(3) * 0.4, size=25)

    def test_hclust_default_matches_scipy_average_correlation(self):
        from scipy.cluster.hierarchy import leaves_list, linkage
        q = self._hc_q()
        self.assertEqual(qbar.hclust_order(q), [int(x) for x in leaves_list(linkage(q, "average", "correlation"))])
        self.assertEqual(qbar.hclust_block_order(q), qbar.hclust_order(q))

    def test_hclust_dist_and_linkage_follow_scipy(self):
        from scipy.cluster.hierarchy import leaves_list, linkage
        q = self._hc_q()
        for dist, link in (("euclidean", "average"), ("braycurtis", "complete"), ("euclidean", "ward"),
                           ("correlation", "complete")):
            want = [int(x) for x in leaves_list(linkage(q, link, dist))]
            self.assertEqual(qbar.hclust_order(q, dist, link), want)
        self.assertNotEqual(qbar.hclust_order(q, "euclidean", "ward"), qbar.hclust_order(q))

    def test_braycurtis_nonfinite_distance_exits(self):
        # Bray-Curtis of two all-zero rows is 0/0, which is not finite.
        # Correlation already jitters a zero-variance row and must still return an order.
        zeros = np.zeros((4, 3))
        with self.assertRaises(SystemExit) as cm:
            qbar.hclust_order(zeros, "braycurtis", "average")
        self.assertIn("braycurtis", str(cm.exception.code))
        self.assertIn("not finite", str(cm.exception.code))
        one_zero = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.4, 0.6]])
        # One all-zero row against nonzero rows is finite: the denominator is the other row.
        self.assertEqual(sorted(qbar.hclust_order(one_zero, "braycurtis", "average")), [0, 1, 2, 3])
        two_zero = np.array([[0.0, 0.0], [0.0, 0.0], [0.2, 0.8], [0.7, 0.3]])
        with self.assertRaises(SystemExit) as cm2:
            qbar.hclust_order(two_zero, "braycurtis", "average")
        self.assertIn("not finite", str(cm2.exception.code))
        corr = qbar.hclust_order(zeros, "correlation", "average")
        self.assertEqual(sorted(corr), [0, 1, 2, 3])
        finite = np.array([[0.2, 0.8], [0.9, 0.1], [0.4, 0.6], [0.7, 0.3]])
        from scipy.cluster.hierarchy import leaves_list, linkage
        want = [int(x) for x in leaves_list(linkage(finite, "average", "braycurtis"))]
        self.assertEqual(qbar.hclust_order(finite, "braycurtis", "average"), want)

    def test_ward_needs_euclidean(self):
        for dist in ("correlation", "braycurtis"):
            with self.assertRaises(SystemExit) as cm:
                qbar.hclust_order(self._hc_q(), dist, "ward")
            self.assertIn("euclidean", str(cm.exception.code))
        with self.assertRaises(SystemExit):
            qbar.main(["--q", "x.Q", "--hclust-linkage", "ward", "--outdir", "o"])

    def test_hclust_olo_matches_scipy(self):
        from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
        from scipy.spatial.distance import pdist
        q = self._hc_q()
        z = optimal_leaf_ordering(linkage(q, "average", "correlation"), pdist(q, "correlation"))
        got = qbar.hclust_order(q, olo=True)
        self.assertEqual(got, [int(x) for x in leaves_list(z)])
        self.assertEqual(sorted(got), list(range(25)))

    def test_hclust_pre_dominant_keeps_blocks_contiguous(self):
        q = self._hc_q()
        order = qbar.hclust_block_order(q, pre="dominant")
        tops = [int(q[i].argmax()) for i in order]
        self.assertEqual(tops, sorted(tops))
        self.assertEqual(sorted(order), list(range(25)))
        for c in range(3):
            ii = [i for i in range(25) if q[i].argmax() == c]
            sub = [ii[j] for j in qbar.hclust_order(q[ii])]
            self.assertEqual([i for i in order if q[i].argmax() == c], sub)

    def test_hclust_order_is_the_same_for_every_k(self):
        # row i carries i in a tiny offset of column 1 so each drawn row can be identified
        n = 24
        rng = np.random.default_rng(5)
        seen = {}
        real = qbar.ancestry_image

        def spy(q, hexes, height):
            seen[q.shape[1]] = [int(round(x)) for x in q[:, -1] * 1e6 % 1000]
            return real(q, hexes, height)

        from unittest import mock
        import inspect
        # run() imports ancestry_image from the module that defined it.
        impl = inspect.getmodule(qbar.ancestry_image)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for k in (2, 3, 4):
                q = rng.dirichlet(np.ones(k), size=n)
                q[:, -1] = np.floor(q[:, -1] * 1000) / 1000 + np.arange(n) * 1e-6
                path = os.path.join(tmp, "t.%d.Q" % k)
                np.savetxt(path, q, fmt="%.9f")
                paths.append(path)
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w") as f:
                f.write("".join("s%02d\n" % i for i in range(n)))
            out = os.path.join(tmp, "o")
            with mock.patch.object(impl, "ancestry_image", side_effect=spy):
                qbar.main(["--q"] + paths + ["--ids", ids, "--no-align", "--within", "hclust",
                           "--hclust-dist", "euclidean", "--hclust-linkage", "ward", "--hclust-olo",
                           "--hclust-pre", "dominant", "--hclust-k", "3", "--outdir", out])
            with open(os.path.join(out, "order.tsv")) as f:
                want = [int(l.split("\t")[1][1:]) for l in f.read().splitlines()[1:]]
        self.assertEqual(sorted(seen), [2, 3, 4])
        for k in (2, 3, 4):
            self.assertEqual(seen[k], want)

    def test_gap_in_k_refuses_align(self):
        q = {
            2: np.array([[1.0, 0.0], [0.0, 1.0]]),
            4: np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        }
        with self.assertRaises(SystemExit):
            qbar.align_qs(q, ["A", "B"], "", "all", [], 0.75, True)

    def test_match_next_dispatches_pong_and_jaccard(self):
        # AUD-03 toy, built here. Old C1 correlates perfectly with the small
        # new column, so greedy Pearson takes that column. pong prefers the
        # large column. Expected pong and jaccard values are the dedicated
        # functions, not a copy of match_next.
        c1 = np.array([0.90, 0.80, 0.70, 0.30, 0.20, 0.10])
        large = np.array([0.62, 0.58, 0.54, 0.46, 0.40, 0.34])
        third = np.array([0.335, 0.380, 0.425, 0.525, 0.590, 0.655])
        q_prev = np.column_stack([c1, 1.0 - c1])
        q_new = np.column_stack([large, 0.05 * c1, third])
        self.assertTrue(np.allclose(q_new.sum(axis=1), 1.0))
        mask = np.ones(q_prev.shape[0], dtype=bool)
        greedy = qbar.match_next(q_prev, q_new, mask, "greedy")
        pong = qbar.match_next_pong(q_prev, q_new, mask)
        self.assertNotEqual(greedy[0], pong[0])
        self.assertEqual(qbar.match_next(q_prev, q_new, mask, "pong"), pong)

        q2, q3, mask2 = self._greedy_vs_hungarian_case()
        jac = qbar.match_next_jaccard(q2, q3, mask2, "threshold", 0.5)
        self.assertNotEqual(qbar.match_next(q2, q3, mask2, "greedy")[0], jac[0])
        self.assertEqual(
            qbar.match_next(q2, q3, mask2, "jaccard", "threshold", 0.5),
            jac,
        )
        self.assertEqual(
            qbar.match_next(q2, q3, mask2, "jaccard"),
            qbar.match_next_jaccard(q2, q3, mask2),
        )

    def test_constant_column_pearson_is_zero(self):
        a = np.full(12, 0.2)
        b = np.full(12, 0.8)
        self.assertEqual(float(a.max()), float(a.min()))
        self.assertEqual(float(b.max()), float(b.min()))
        self.assertEqual(qbar.col_pearson(a, b), 0.0)
        wide_a = np.full(2448, 0.1)
        wide_b = np.full(2448, 0.9)
        self.assertEqual(float(wide_a.max()), float(wide_a.min()))
        self.assertEqual(qbar.col_pearson(wide_a, wide_b), 0.0)
        varying = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        self.assertNotEqual(float(varying.max()), float(varying.min()))
        self.assertEqual(qbar.col_pearson(np.full(6, 0.3), varying), 0.0)
        self.assertEqual(qbar.col_pearson(varying, np.full(6, 0.3)), 0.0)
        x = np.array([0.1, 0.4, 0.2, 0.9, 0.3])
        y = np.array([0.2, 0.1, 0.7, 0.3, 0.8])
        ref = float(np.corrcoef(x, y)[0, 1])
        self.assertTrue(np.isfinite(ref))
        self.assertAlmostEqual(qbar.col_pearson(x, y), ref, places=12)


class ColorTests(unittest.TestCase):
    def test_same_requested_colour_is_not_used_twice(self):
        owners = [[("A", "a", 1.0)], [("B", "b", 1.0)]]
        hexes = qbar.assign_colors(2, owners, {"A": "#ff0000", "B": "#ff0000"}, {})
        self.assertEqual(hexes[0], "#ff0000")
        self.assertNotEqual(hexes[1], "#ff0000")
        self.assertEqual(len(set(hexes)), 2)

    def test_explicit_column_colour_wins(self):
        owners = [[("A", "a", 1.0)], [("B", "b", 1.0)]]
        hexes = qbar.assign_colors(2, owners, {"A": "#ff0000"}, {2: "#00ff00"})
        self.assertEqual(hexes[1], "#00ff00")
        self.assertEqual(hexes[0], "#ff0000")

    def test_bottom_of_bar_is_column_zero(self):
        q = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        img = qbar.ancestry_image(q, ["#ff0000", "#00ff00", "#0000ff"], height=20)
        self.assertTrue(np.all(img[:, 0] == np.array([255, 0, 0])))
        self.assertTrue(np.all(img[:, 1] == np.array([0, 0, 255])))

    def test_unowned_column_is_labelled_by_group_mean(self):
        q = np.array([[0.8, 0.2], [0.7, 0.3]])
        owners = qbar.column_owners(q, ["a", "b"], ["A", "A"], {})
        self.assertEqual(owners[1], [])
        self.assertEqual(qbar.column_label(owners[1], q, ["A", "A"], 1), "A 0.25")

    def test_top_mean_tie_keeps_first_group(self):
        code = (
            "import numpy as np, qbar\n"
            "q = np.array([[0.5, 0.5], [0.5, 0.5]])\n"
            "g, mu = qbar.top_mean(q, ['A', 'B'], 0)\n"
            "print('%s %.1f' % (g, mu))\n"
            "q2 = np.array([[0.2, 0.8], [0.9, 0.1]])\n"
            "g2, mu2 = qbar.top_mean(q2, ['A', 'B'], 0)\n"
            "print('%s %.1f' % (g2, mu2))\n"
        )
        repo = os.path.dirname(os.path.abspath(qbar.__file__))
        outs = []
        for seed in ("0", "2"):
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = seed
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            outs.append(proc.stdout.strip())
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(outs[0], "A 0.5\nB 0.9")

    def test_half_split_puts_first_column_on_the_bottom(self):
        q = np.array([[0.5, 0.5]])
        img = qbar.ancestry_image(q, ["#ff0000", "#0000ff"], height=20)
        self.assertTrue(np.all(img[-1, 0] == np.array([255, 0, 0])))
        self.assertTrue(np.all(img[0, 0] == np.array([0, 0, 255])))

    def test_narrow_group_name_warns_on_stderr(self):
        # render skips a name when the bar span is under 14 px. That skip must be said on stderr.
        # n=4 and bar_w=40: samples 3:4 are 10 px, samples 0:3 are 30 px.
        import io
        from contextlib import redirect_stderr
        n = 4
        bar_w = 40
        self.assertLess(int(4 * bar_w / n) - int(3 * bar_w / n), 14)
        self.assertGreaterEqual(int(3 * bar_w / n) - int(0 * bar_w / n), 14)
        image = np.zeros((2, n, 3), dtype=np.uint8)
        image[:, :, 0] = 255
        spans = [
            {"name": "Wide", "start": 0, "end": 3},
            {"name": "Tiny", "start": 3, "end": 4},
        ]
        rows = [{"k": 2, "image": image, "legend": [("#ff0000", "C1")]}]
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bar.png")
            with redirect_stderr(buf):
                qbar.render(path, rows, spans, bar_w, 20, "")
            err = buf.getvalue()
            self.assertIn(
                "Warning: group Tiny has a bar narrower than 14 pixels, so the group name is not drawn",
                err,
            )
            self.assertNotIn("Wide", err)
            with Image.open(path) as img:
                self.assertEqual(img.mode, "RGB")
                self.assertGreater(img.size[0], bar_w)

    def test_render_fromarray_omits_deprecated_mode(self):
        # A uint8 HxWx3 array is already RGB. Passing mode= is the deprecated Pillow argument.
        import inspect
        src = inspect.getsource(qbar.render)
        self.assertNotIn("mode=", src)
        arr = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        # Pillow 11 warns that mode= is deprecated. Catch that warning so
        # -W error::DeprecationWarning still reaches the comparison below.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with_mode = Image.fromarray(arr, mode="RGB")
        plain = Image.fromarray(arr)
        self.assertEqual(with_mode.mode, "RGB")
        self.assertEqual(plain.mode, "RGB")
        self.assertEqual(with_mode.tobytes(), plain.tobytes())


class DemoTests(unittest.TestCase):
    def test_chip2448_q_plots_in_block_order(self):
        demo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo", "2448")
        fam = os.path.join(demo, "ref2448_pruned.fam")
        iids = []
        with open(fam) as f:
            for line in f:
                parts = line.split()
                if parts:
                    iids.append(parts[1])
        self.assertEqual(len(iids), 2448)
        groups = {}
        with open(os.path.join(demo, "groups.tsv")) as f:
            next(f)
            for line in f:
                iid, group = line.rstrip("\n").split("\t")
                groups[iid] = group
        self.assertEqual(set(groups), set(iids))
        for k in range(2, 13):
            path = os.path.join(demo, "ref2448_pruned.%d.Q" % k)
            with open(path) as f:
                rows = [ln for ln in f if ln.strip()]
            self.assertEqual(len(rows), 2448, path)
            self.assertEqual(len(rows[0].split()), k)
        out = tempfile.mkdtemp()
        try:
            qbar.main([
                "--q", os.path.join(demo, "ref2448_pruned.2.Q"),
                os.path.join(demo, "ref2448_pruned.8.Q"),
                "--fam", fam,
                "--groups", os.path.join(demo, "groups.tsv"),
                "--id-col", "id", "--group-col", "group",
                "--blocks", "C-Ad,CG1,CG2,CG3,CG4,CG5,CG6,W-Ad,WEE1,WEE2,WWE1,WWE2",
                "--within", "iid",
                "--anchor-group", "WWE1",
                "--no-align",
                "--outdir", out,
            ])
            with open(os.path.join(out, "order.tsv")) as f:
                order = [line.rstrip("\n").split("\t") for line in f.read().splitlines()[1:]]
            self.assertEqual(len(order), 2448)
            seen = [row[2] for row in order]
            blocks = ["C-Ad", "CG1", "CG2", "CG3", "CG4", "CG5", "CG6", "W-Ad", "WEE1", "WEE2", "WWE1", "WWE2"]
            self.assertEqual(seen, sorted(seen, key=blocks.index))
            cad = [row[1] for row in order if row[2] == "C-Ad"]
            self.assertEqual(cad, sorted(cad))
            self.assertEqual(len(cad), 534)
            with Image.open(os.path.join(out, "panel.png")) as img:
                self.assertGreater(img.size[0], 100)
        finally:
            import shutil
            shutil.rmtree(out)


class CliTests(unittest.TestCase):
    def test_cli_writes_order_and_png(self):
        with tempfile.TemporaryDirectory() as td:
            fam = os.path.join(td, "t.fam")
            with open(fam, "w") as f:
                f.write("F b 0 0 0 -9\nF a 0 0 0 -9\nF c 0 0 0 -9\n")
            grp = os.path.join(td, "g.tsv")
            with open(grp, "w") as f:
                f.write("analysis_IID\tDong_Grp\nb\tA\na\tA\nc\tB\n")
            q2 = os.path.join(td, "t.2.Q")
            q3 = os.path.join(td, "t.3.Q")
            np.savetxt(q2, [[0.1, 0.9], [0.2, 0.8], [0.7, 0.3]])
            np.savetxt(q3, [[0.1, 0.2, 0.7], [0.1, 0.1, 0.8], [0.6, 0.3, 0.1]])
            out = os.path.join(td, "out")
            qbar.main([
                "--q", q2, q3,
                "--fam", fam,
                "--groups", grp,
                "--blocks", "A,B",
                "--within", "iid",
                "--anchor-group", "A",
                "--outdir", out,
            ])
            with open(os.path.join(out, "order.tsv")) as f:
                rows = [line.split("\t")[1] for line in f.read().splitlines()[1:]]
            self.assertEqual(rows, ["a", "b", "c"])
            png = os.path.join(out, "panel.png")
            with Image.open(png) as img:
                self.assertGreater(img.size[0], 100)
            self.assertTrue(os.path.isfile(os.path.join(out, "perm_K2.tsv")))
            self.assertTrue(os.path.isfile(os.path.join(out, "panel.pdf")))

    def test_row_count_mismatch_exits(self):
        with tempfile.TemporaryDirectory() as td:
            fam = os.path.join(td, "t.fam")
            with open(fam, "w") as f:
                f.write("F a 0 0 0 -9\n")
            q = os.path.join(td, "t.2.Q")
            np.savetxt(q, [[0.5, 0.5], [0.2, 0.8]])
            with self.assertRaises(SystemExit):
                qbar.main(["--q", q, "--fam", fam, "--outdir", os.path.join(td, "out")])

    def test_non_numeric_q_names_the_file(self):
        # loadtxt cannot parse a comma or a header. The exit must name the file.
        # A whitespace-separated numeric matrix is the format that is read.
        with tempfile.TemporaryDirectory() as td:
            comma = os.path.join(td, "bad.2.Q")
            with open(comma, "w") as f:
                f.write("0.2,0.8\n0.3,0.7\n")
            with self.assertRaises(SystemExit) as cm:
                qbar.read_q(comma)
            self.assertIn(comma, str(cm.exception.code))
            self.assertIn("whitespace-separated", str(cm.exception.code))
            header = os.path.join(td, "head.2.Q")
            with open(header, "w") as f:
                f.write("sample a\n0.2 0.8\n")
            with self.assertRaises(SystemExit) as cmh:
                qbar.read_q(header)
            self.assertIn(header, str(cmh.exception.code))
            good = os.path.join(td, "ok.2.Q")
            with open(good, "w") as f:
                f.write("0.2 0.8\n0.4 0.6\n")
            got = qbar.read_q(good)
            self.assertTrue(np.allclose(got, [[0.2, 0.8], [0.4, 0.6]]))
        help_s = _cli_flag(qbar.build_parser(), "--q").help or ""
        self.assertIn("whitespace-separated", help_s)
        self.assertIn(".q", help_s)
        en = _read_checkout("README.md")
        zh = _read_checkout("README.zh.md")
        self.assertIn("whitespace-separated numeric", en)
        self.assertIn("空白分隔的数字", zh)

    def test_nan_q_exits_and_inf_keeps_range_message(self):
        with tempfile.TemporaryDirectory() as td:
            ids = os.path.join(td, "ids.txt")
            with open(ids, "w") as f:
                f.write("a\nb\n")
            qnan = os.path.join(td, "nan.2.Q")
            with open(qnan, "w") as f:
                f.write("0.5 nan\n0.2 0.8\n")
            out_nan = os.path.join(td, "out_nan")
            with self.assertRaises(SystemExit) as ctx:
                qbar.main(["--q", qnan, "--ids", ids, "--outdir", out_nan])
            self.assertEqual(ctx.exception.code, "K=2 Q contains NaN")
            self.assertFalse(os.path.isfile(os.path.join(out_nan, "bar_K2.png")))
            qinf = os.path.join(td, "inf.2.Q")
            with open(qinf, "w") as f:
                f.write("0.5 inf\n0.2 0.8\n")
            out_inf = os.path.join(td, "out_inf")
            with self.assertRaises(SystemExit) as ctx_inf:
                qbar.main(["--q", qinf, "--ids", ids, "--outdir", out_inf])
            self.assertEqual(ctx_inf.exception.code, "K=2 Q has a value outside [0,1]")
            self.assertFalse(os.path.isfile(os.path.join(out_inf, "bar_K2.png")))

    def test_read_q_keeps_one_row_and_one_column(self):
        with tempfile.TemporaryDirectory() as td:
            one_row = os.path.join(td, "only.Q")
            with open(one_row, "w") as f:
                f.write("0.2 0.3 0.5\n")
            got = qbar.read_q(one_row)
            self.assertEqual(got.shape, (1, 3))
            self.assertTrue(np.allclose(got, [[0.2, 0.3, 0.5]]))
            one_col = os.path.join(td, "col.Q")
            with open(one_col, "w") as f:
                f.write("0.2\n0.4\n0.6\n0.8\n")
            got_c = qbar.read_q(one_col)
            self.assertEqual(got_c.shape, (4, 1))
            self.assertTrue(np.allclose(got_c, [[0.2], [0.4], [0.6], [0.8]]))
            both = os.path.join(td, "both.2.Q")
            with open(both, "w") as f:
                f.write("0.2 0.8\n0.3 0.7\n")
            got_b = qbar.read_q(both)
            self.assertEqual(got_b.shape, (2, 2))
            self.assertTrue(np.allclose(got_b, [[0.2, 0.8], [0.3, 0.7]]))
            single = os.path.join(td, "single.Q")
            with open(single, "w") as f:
                f.write("0.5\n")
            got_1 = qbar.read_q(single)
            self.assertEqual(got_1.shape, (1, 1))
            self.assertTrue(np.allclose(got_1, [[0.5]]))

    def test_directory_includes_lowercase_q_after_sorted_upper(self):
        with tempfile.TemporaryDirectory() as td:
            folder = os.path.join(td, "qs")
            os.makedirs(folder)
            for name, text in (
                ("m.5.Q", "0.2 0.2 0.2 0.2 0.2\n"),
                ("a.2.Q", "0.4 0.6\n"),
                ("b.3.q", "0.1 0.2 0.7\n"),
                ("notes.txt", "nope\n"),
            ):
                with open(os.path.join(folder, name), "w") as f:
                    f.write(text)
            q_order = [os.path.join(folder, "a.2.Q"), os.path.join(folder, "m.5.Q")]
            extra = os.path.join(folder, "b.3.q")
            self.assertEqual(qbar.collect_q([folder]), q_order + [extra])
            os.symlink(os.path.join(folder, "a.2.Q"), os.path.join(folder, "extra.2.q"))
            again = qbar.collect_q([folder])
            self.assertEqual(again, q_order + [extra])
            self.assertEqual(len(again), len({os.path.realpath(p) for p in again}))
            lower = os.path.join(td, "lower")
            os.makedirs(lower)
            low = os.path.join(lower, "c.2.q")
            with open(low, "w") as f:
                f.write("0.3 0.7\n")
            self.assertEqual(qbar.collect_q([lower]), [low])
            notes = os.path.join(td, "notes")
            os.makedirs(notes)
            with open(os.path.join(notes, "notes.txt"), "w") as f:
                f.write("x\n")
            with self.assertRaises(SystemExit) as ctx:
                qbar.collect_q([notes])
            self.assertIn("The directory has no .Q or .q files", str(ctx.exception.code))
        help_s = _cli_flag(qbar.build_parser(), "--q").help or ""
        self.assertEqual(
            help_s,
            "One or more matrix files, a quoted wildcard, or a directory. The default reads .Q and .q. Which extensions a directory reads is set by --q-format. File contents are whitespace-separated numbers.",
        )
        en = _read_checkout("README.md")
        zh = _read_checkout("README.zh.md")
        self.assertIn("A directory passed to `--q` includes `.Q` and `.q` files.", en)
        self.assertIn("`--q` 传入目录时，会读取其中的 `.Q` 和 `.q` 文件。", zh)

    def test_ids_extra_tokens_warn_and_keep_first(self):
        import io
        from contextlib import redirect_stderr
        warning = "Warning: --ids has 2 lines with more than one field; only the first field on each line was kept. Example: Alice Smith"
        with tempfile.TemporaryDirectory() as td:
            q = os.path.join(td, "t.2.Q")
            with open(q, "w") as f:
                f.write("0.2 0.8\n0.3 0.7\n0.9 0.1\n")
            ids = os.path.join(td, "ids.txt")
            with open(ids, "w") as f:
                f.write("# comment stays ignored\n\nAlice Smith\nBob\nCarol Jones extra\n")
            out = os.path.join(td, "out")
            buf = io.StringIO()
            with redirect_stderr(buf):
                qbar.main(["--q", q, "--ids", ids, "--outdir", out])
            with open(os.path.join(out, "order.tsv")) as f:
                got = [line.split("\t")[1] for line in f.read().splitlines()[1:]]
            self.assertEqual(sorted(got), ["Alice", "Bob", "Carol"])
            self.assertNotIn("Smith", got)
            self.assertIn(warning, buf.getvalue())
            plain = os.path.join(td, "plain.txt")
            with open(plain, "w") as f:
                f.write("Alice\nBob\n")
            q2 = os.path.join(td, "two.2.Q")
            with open(q2, "w") as f:
                f.write("0.2 0.8\n0.3 0.7\n")
            out2 = os.path.join(td, "out2")
            buf2 = io.StringIO()
            with redirect_stderr(buf2):
                qbar.main(["--q", q2, "--ids", plain, "--outdir", out2])
            self.assertNotIn("more than one field", buf2.getvalue())
            fam = os.path.join(td, "t.fam")
            with open(fam, "w") as f:
                f.write("F Alice Smith 0 0 1 -9\nF Bob Jones 0 0 2 -9\n")
            out3 = os.path.join(td, "out3")
            buf3 = io.StringIO()
            with redirect_stderr(buf3):
                qbar.main(["--q", q2, "--fam", fam, "--outdir", out3])
            with open(os.path.join(out3, "order.tsv")) as f:
                fam_ids = [line.split("\t")[1] for line in f.read().splitlines()[1:]]
            self.assertEqual(sorted(fam_ids), ["Alice", "Bob"])
            self.assertNotIn("more than one field", buf3.getvalue())
        help_s = _cli_flag(qbar.build_parser(), "--ids").help or ""
        self.assertIn("only the first token", help_s)
        en = _read_checkout("README.md")
        zh = _read_checkout("README.zh.md")
        self.assertIn("keeps the first token and writes a warning to stderr", en)
        self.assertIn("只保留第一个字段，并在 stderr 给出警告", zh)


def _cli_flag(parser, name):
    for action in parser._actions:
        if name in action.option_strings:
            return action
    raise AssertionError("missing flag %s" % name)


class DocstringTests(unittest.TestCase):
    def test_package_version(self):
        self.assertEqual(qbar.__version__, "0.4.0")

    def test_imported_qbar_file(self):
        path = os.path.abspath(qbar.__file__)
        checkout = os.path.dirname(os.path.abspath(__file__))
        if os.environ.get("QBAR_TEST_INSTALLED") == "1":
            self.assertNotEqual(path, os.path.join(checkout, "qbar.py"))
            self.assertTrue(path.endswith("__init__.py"))
        else:
            self.assertEqual(path, os.path.join(checkout, "qbar.py"))

    def test_module_docstring_names_align_methods(self):
        # Expectations come from argparse, not from the wording under test.
        doc = qbar.__doc__ or ""
        flat = " ".join(doc.split())
        parser = qbar.build_parser()
        align = _cli_flag(parser, "--align-method")
        missing = [name for name in align.choices if name not in flat]
        self.assertEqual(
            missing, [],
            "module docstring is missing --align-method choices",
        )
        self.assertEqual(align.default, "greedy")
        self.assertRegex(flat, r"default --align-method\s+is greedy")
        self.assertNotIn("column matching is greedy", flat)
        self.assertIn("--align-report", flat)
        dist = _cli_flag(parser, "--hclust-dist")
        link = _cli_flag(parser, "--hclust-linkage")
        pre = _cli_flag(parser, "--hclust-pre")
        missing_h = [
            name for name in list(dist.choices) + list(link.choices) + list(pre.choices)
            if name not in flat
        ]
        self.assertEqual(missing_h, [])
        self.assertEqual(dist.default, "correlation")
        self.assertEqual(link.default, "average")
        self.assertIn("hclust default is average linkage on correlation", flat)
        self.assertIn("--hclust-olo", flat)

    def test_no_c_align_name(self):
        import inspect
        src = inspect.getsource(inspect.getmodule(qbar.col_pearson))
        self.assertNotIn("c_align", src)
        doc = qbar.core_mask.__doc__ or ""
        self.assertIn("qmax > cut", doc)
        help_s = _cli_flag(qbar.build_parser(), "--align-mode").help or ""
        self.assertNotIn("c_align", help_s)
        self.assertIn("strictly greater", help_s)

    def test_align_mode_help_names_every_method(self):
        help_s = _cli_flag(qbar.build_parser(), "--align-mode").help or ""
        missing = [name for name in qbar.ALIGN_METHODS if name not in help_s]
        self.assertEqual(missing, [], "align-mode help must name every ALIGN_METHODS entry")

    def test_no_align_help_states_anchor_exception(self):
        # Two K, alignment off. anchor_perm runs on every K, not only the lowest.
        q2 = np.array([[0.2, 0.8], [0.9, 0.1]])
        q3 = np.array([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1]])
        groups = ["A", "B"]
        _aligned, perm, _meta = qbar.align_qs(
            {2: q2, 3: q3}, groups, "A", "all", [], 0.75, False)
        self.assertEqual(perm[2], qbar.anchor_perm(q2, groups, "A"))
        self.assertEqual(perm[3], qbar.anchor_perm(q3, groups, "A"))
        self.assertNotEqual(perm[2], list(range(q2.shape[1])))
        self.assertNotEqual(perm[3], list(range(q3.shape[1])))
        parser = qbar.build_parser()
        epilog = parser.epilog or ""
        anchor = _cli_flag(parser, "--anchor-group").help or ""
        self.assertIn("--anchor-group", epilog)
        self.assertIn("--no-align", anchor)
        self.assertIn("every K", anchor)

    def test_align_mode_help_states_core_fallback(self):
        doc = " ".join((qbar.core_mask.__doc__ or "").split())
        self.assertIn("purest", doc)
        self.assertIn("lower K", doc)
        help_s = _cli_flag(qbar.build_parser(), "--align-mode").help or ""
        self.assertIn("purest", help_s)
        self.assertIn("lower K", help_s)

    def test_q_bounds_are_documented(self):
        import inspect
        import re
        src = inspect.getsource(qbar.check_shapes)
        self.assertIn("q < -1e-6", src)
        self.assertIn("q > 1.0 + 1e-4", src)
        self.assertIn("> 0.05", src)
        doc = qbar.check_shapes.__doc__ or ""
        for token in ("-1e-6", "1+1e-4", "0.05"):
            self.assertIn(token, doc)
        for path in ("README.md", "README.zh.md"):
            text = _read_checkout(path)
            for token in ("-1e-6", "1e-4", "0.05"):
                self.assertRegex(
                    text,
                    r"(?<![\w.])" + re.escape(token) + r"(?![\w])",
                    "%s missing %s" % (path, token),
                )

    def test_readmes_name_every_cli_option(self):
        """Every flag except ``--provenance``, ``--q-format``, and ``--ind`` is named in both READMEs.

        ``--provenance`` is documented in ``docs/cli.md`` and
        ``docs/factpacks/S10.md``.         ``--q-format`` and ``--ind`` are
        documented in ``docs/cli.md`` and ``docs/factpacks/S2.md``.
        ``--language`` is named in both READMEs.
        ``--logs`` and ``--logs-map`` are documented in ``docs/cli.md`` and
        ``docs/factpacks/F5.md``.
        ``--select-k`` and ``--plateau-fraction`` are documented in
        ``docs/cli.md`` and ``docs/factpacks/F6.md``.
        ``--replicates`` and ``--mode-sim-cut`` are documented in
        ``docs/cli.md`` and ``docs/factpacks/S1.md``.
        ``--align-compare`` is documented in ``docs/cli.md`` and
        ``docs/factpacks/F2e.md``.
        ``--bootstrap`` and ``--bootstrap-seed`` are documented in
        ``docs/cli.md`` and ``docs/factpacks/ST1.md``.
        ``--perm``, ``--perm-seed``, and ``--perm-null`` are documented in
        ``docs/cli.md`` and ``docs/factpacks/ST2.md``.
        ``--parent-ci``, ``--parent-alpha``, and ``--parent-test`` are
        documented in ``docs/cli.md`` and ``docs/factpacks/ST4.md``.
        ``--low-confidence-table`` is documented in ``docs/cli.md`` and
        ``docs/factpacks/ST3.md``.
        ``--cluster-flow`` and ``--flow-weight`` are documented in
        ``docs/cli.md`` and ``docs/factpacks/F7.md``.
        ``--order-mode``, ``--group-order``, ``--dendrogram``, and
        ``--hclust-max-bytes`` are documented in ``docs/cli.md`` and
        ``docs/factpacks/F1.md``.
        ``--auto-groups``, ``--auto-k``, ``--admix-cut``, ``--auto-g``,
        ``--auto-seed``, ``--pca``, and ``--pca-n`` are documented in
        ``docs/cli.md`` and ``docs/factpacks/F8.md``.
        ``--palette``, ``--color-lock``, and ``--greyscale-preview`` are
        documented in ``docs/cli.md`` and ``docs/factpacks/S4.md``.
        ``--vector`` is documented in ``docs/cli.md`` and
        ``docs/factpacks/S5.md``.
        ``--html`` is documented in ``docs/cli.md`` and
        ``docs/factpacks/F3.md``.
        ``--editor`` and ``--state`` are documented in ``docs/cli.md`` and
        ``docs/factpacks/F9.md``.
        ``--config`` is documented in ``docs/cli.md`` and
        ``docs/factpacks/S7.md``.
        ``--sites``, ``--basemap-image``, and ``--basemap-bbox`` are
        documented in ``docs/cli.md`` and ``docs/factpacks/S6.md``.
        ``--export`` is documented in ``docs/cli.md`` and
        ``docs/factpacks/S12.md``.
        ``--polygon`` and ``--polygon-k`` are documented in ``docs/cli.md``
        and ``docs/factpacks/F4.md``.
        """
        import re
        # --select-k and --plateau-fraction are documented in docs/cli.md
        # and docs/factpacks/F6.md.
        # --replicates and --mode-sim-cut are documented in docs/cli.md
        # and docs/factpacks/S1.md.
        # --align-compare is documented in docs/cli.md and docs/factpacks/F2e.md.
        # --bootstrap and --bootstrap-seed are documented in docs/cli.md
        # and docs/factpacks/ST1.md.
        # --perm, --perm-seed, and --perm-null are documented in docs/cli.md
        # and docs/factpacks/ST2.md.
        # --parent-ci, --parent-alpha, and --parent-test are documented in
        # docs/cli.md and docs/factpacks/ST4.md.
        # --low-confidence-table is documented in docs/cli.md and
        # docs/factpacks/ST3.md.
        # --cluster-flow and --flow-weight are documented in docs/cli.md
        # and docs/factpacks/F7.md.
        # --order-mode, --group-order, --dendrogram, and --hclust-max-bytes
        # are documented in docs/cli.md and docs/factpacks/F1.md.
        # --auto-groups, --auto-k, --admix-cut, --auto-g, --auto-seed,
        # --pca, and --pca-n are documented in docs/cli.md and
        # docs/factpacks/F8.md.
        # --palette, --color-lock, and --greyscale-preview are documented
        # in docs/cli.md and docs/factpacks/S4.md.
        # --vector is documented in docs/cli.md and docs/factpacks/S5.md.
        # --html is documented in docs/cli.md and docs/factpacks/F3.md.
        # --editor and --state are documented in docs/cli.md and
        # docs/factpacks/F9.md.
        # --config is documented in docs/cli.md and docs/factpacks/S7.md.
        # --sites, --basemap-image, and --basemap-bbox are documented in
        # docs/cli.md and docs/factpacks/S6.md.
        # --export is documented in docs/cli.md and docs/factpacks/S12.md.
        # --polygon and --polygon-k are documented in docs/cli.md and
        # docs/factpacks/F4.md.
        later = {
            "--provenance", "--q-format", "--ind", "--logs", "--logs-map",
            "--select-k", "--plateau-fraction",
            "--replicates", "--mode-sim-cut",
            "--align-compare",
            "--bootstrap", "--bootstrap-seed",
            "--perm", "--perm-seed", "--perm-null",
            "--parent-ci", "--parent-alpha", "--parent-test",
            "--low-confidence-table",
            "--cluster-flow", "--flow-weight",
            "--order-mode", "--group-order", "--dendrogram", "--hclust-max-bytes",
            "--auto-groups", "--auto-k", "--admix-cut", "--auto-g",
            "--auto-seed", "--pca", "--pca-n",
            "--palette", "--color-lock", "--greyscale-preview",
            "--vector",
            "--html",
            "--editor",
            "--state",
            "--config",
            "--sites", "--basemap-image", "--basemap-bbox",
            "--export",
            "--polygon", "--polygon-k",
        }
        flags = []
        for action in qbar.build_parser()._actions:
            for name in action.option_strings:
                if name in ("-h", "--help"):
                    continue
                flags.append(name)
        for path in ("README.md", "README.zh.md"):
            text = _read_checkout(path)
            missing = [
                name for name in flags
                if name not in later and re.search(
                    r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text
                ) is None
            ]
            self.assertEqual(missing, [], path)

    def test_group_separators_are_documented(self):
        # Same splits as main() for --blocks and parse_colors for --color.
        self.assertEqual(
            [x.strip() for x in "East,West,North".split(",") if x.strip()],
            ["East", "West", "North"],
        )
        self.assertEqual("A=B=#112233".split("=", 1)[0], "A")
        blocks = _cli_flag(qbar.build_parser(), "--blocks").help or ""
        color = _cli_flag(qbar.build_parser(), "--color").help or ""
        self.assertIn("cannot contain a comma", blocks)
        self.assertIn("cannot contain an equals sign", color)
        en = _read_checkout("README.md")
        zh = _read_checkout("README.zh.md")
        self.assertIn("cannot contain a comma", en)
        self.assertIn("cannot contain `=`", en)
        self.assertIn("不能含逗号", zh)
        self.assertIn("不能含等号", zh)

    def test_align_mode_help_requires_qmax_at_both_k(self):
        # core_mask keeps a person only when qmax is above the cut at both
        # adjacent K (q_prev and q_new). The help must say that.
        help_s = _cli_flag(qbar.build_parser(), "--align-mode").help or ""
        self.assertIn("strictly greater than --qmax at both adjacent K", help_s)
        doc = qbar.core_mask.__doc__ or ""
        self.assertNotIn("c_align", doc)
        self.assertIn("both K", doc)

    def test_readmes_state_no_align_anchor_exception(self):
        # Help already says --no-align still runs the anchor on every K.
        # A paragraph that only names both flags is not enough: the alignment
        # section already does that while still saying the anchor is the lowest K.
        def paragraphs(text):
            return [p.strip() for p in text.split("\n\n") if p.strip()]

        en = _read_checkout("README.md")
        zh = _read_checkout("README.zh.md")
        en_ok = [
            p for p in paragraphs(en)
            if "--no-align" in p and "--anchor-group" in p and "every K" in p and "C1" in p
        ]
        zh_ok = [
            p for p in paragraphs(zh)
            if "--no-align" in p and "--anchor-group" in p and "每个 K" in p and "C1" in p
        ]
        self.assertTrue(en_ok, "README.md has no --no-align paragraph for the every-K anchor")
        self.assertTrue(zh_ok, "README.zh.md has no --no-align paragraph for the every-K anchor")

    def test_readmes_link_alignment_method_page(self):
        link = "](docs/choosing-alignment-method.md)"
        for path in ("README.md", "README.zh.md"):
            text = _read_checkout(path)
            self.assertIn(link, text, path)


def _load_compare_outputs():
    import importlib.util
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "tools", "compare_outputs.py"
    )
    spec = importlib.util.spec_from_file_location("qbar_compare_outputs", path)
    if spec is None or spec.loader is None:
        raise AssertionError("cannot load tools/compare_outputs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CompareOutputsTests(unittest.TestCase):
    def _roots(self):
        parent = tempfile.TemporaryDirectory()
        left = os.path.join(parent.name, "left", "case")
        right = os.path.join(parent.name, "right", "case")
        os.makedirs(left)
        os.makedirs(right)
        return parent, os.path.dirname(left), os.path.dirname(right), left, right

    def _run(self, left_root, right_root):
        import io
        from contextlib import redirect_stdout
        mod = _load_compare_outputs()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = mod.main(["compare_outputs.py", left_root, right_root])
        return rc, buf.getvalue()

    def test_identical_dirs_exit_zero(self):
        parent, left_root, right_root, left, right = self._roots()
        try:
            payload = b"same\n"
            for directory in (left, right):
                with open(os.path.join(directory, "order.tsv"), "wb") as f:
                    f.write(payload)
            rc, text = self._run(left_root, right_root)
        finally:
            parent.cleanup()
        self.assertEqual(rc, 0, text)
        self.assertIn("result IDENTICAL", text)

    def test_changed_byte_exits_nonzero(self):
        parent, left_root, right_root, left, right = self._roots()
        try:
            with open(os.path.join(left, "order.tsv"), "wb") as f:
                f.write(b"same\n")
            with open(os.path.join(right, "order.tsv"), "wb") as f:
                f.write(b"sXme\n")
            rc, text = self._run(left_root, right_root)
        finally:
            parent.cleanup()
        self.assertNotEqual(rc, 0, text)
        self.assertIn("result DIFFERENCES", text)

    def test_pdf_creationdate_only_exits_zero(self):
        parent, left_root, right_root, left, right = self._roots()
        try:
            body = b"%PDF-1.4\n1 0 obj\n<< /Length 5 >>\nstream\nhello\nendstream\nendobj\n"
            with open(os.path.join(left, "bar.pdf"), "wb") as f:
                f.write(body + b"/CreationDate (D:20200101120000Z)\n")
            with open(os.path.join(right, "bar.pdf"), "wb") as f:
                f.write(body + b"/CreationDate (D:20261231235959Z)\n")
            rc, text = self._run(left_root, right_root)
        finally:
            parent.cleanup()
        self.assertEqual(rc, 0, text)
        self.assertIn("pdf-identical", text)
        self.assertIn("result IDENTICAL", text)

    def test_args_program_path_is_not_a_difference(self):
        parent, left_root, right_root, left, right = self._roots()
        try:
            with open(os.path.join(left, "args.txt"), "w", encoding="utf-8") as f:
                f.write("/opt/qbar/qbar.py --outdir %s\n" % left)
            with open(os.path.join(right, "args.txt"), "w", encoding="utf-8") as f:
                f.write("qbar --outdir %s\n" % right)
            rc, text = self._run(left_root, right_root)
        finally:
            parent.cleanup()
        self.assertEqual(rc, 0, text)
        self.assertIn("identical-after-path-normalisation", text)


class CliDocTests(unittest.TestCase):
    def test_cli_md_matches_generator(self):
        import importlib.util
        root = os.path.dirname(os.path.abspath(__file__))
        script = os.path.join(root, "tools", "gen_cli_docs.py")
        doc = os.path.join(root, "docs", "cli.md")
        if not os.path.isfile(script) or not os.path.isfile(doc):
            raise unittest.SkipTest("cli docs are not next to the test")
        spec = importlib.util.spec_from_file_location("qbar_gen_cli_docs", script)
        if spec is None or spec.loader is None:
            raise unittest.SkipTest("cli docs generator cannot be loaded")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with open(doc, encoding="utf-8") as handle:
            found = handle.read()
        self.assertEqual(found, module.render_cli_markdown())


class ApiRunTests(unittest.TestCase):
    def test_hungarian_perm_matches_bruteforce_corrcoef(self):
        """Hungarian perm maximises summed Pearson r on the rows align_qs uses.

        K=2 and K=3, eight samples. ``qbar.api.run`` is called with
        ``--align-method hungarian``, no anchor group, no ``--align-groups``,
        and the default align mode ``all``. In ``align_qs`` that mode with an
        empty align-groups list keeps every row (a mask of ones). An empty
        anchor leaves the K=2 permutation as ``range(2)``, so the matrix
        correlated against K=3 is the raw K=2 matrix.

        ``match_next_hungarian`` maximises the sum of Pearson correlations
        between each aligned K=2 column and a distinct raw K=3 column. The
        unmatched K=3 column is placed last. This test scores every
        permutation of the three raw columns with ``numpy.corrcoef`` on the
        eight loaded rows, summing only the two matched columns. The maximum
        must be unique by more than 0.2. The K=3 permutation from ``run``
        must equal that maximum. K is the column count. The returned
        permutation is 0-based.
        """
        import itertools
        q2 = np.array([
            [0.90, 0.10],
            [0.88, 0.12],
            [0.86, 0.14],
            [0.84, 0.16],
            [0.12, 0.88],
            [0.10, 0.90],
            [0.14, 0.86],
            [0.11, 0.89],
        ], dtype=float)
        raw0 = q2[:, 1] * 0.82 + 0.02
        raw2 = q2[:, 0] * 0.80 + 0.03
        raw1 = np.array([0.16, 0.04, 0.15, 0.05, 0.14, 0.03, 0.13, 0.06], dtype=float)
        q3 = np.column_stack([raw0, raw1, raw2])
        q3 = np.clip(q3, 0.01, None)
        q3 = q3 / q3.sum(axis=1, keepdims=True)
        with tempfile.TemporaryDirectory() as tmp:
            path2 = os.path.join(tmp, "t.2.Q")
            path3 = os.path.join(tmp, "t.3.Q")
            np.savetxt(path2, q2, fmt="%.10f")
            np.savetxt(path3, q3, fmt="%.10f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w") as handle:
                handle.write("".join("s%d\n" % i for i in range(q2.shape[0])))
            loaded2 = np.loadtxt(path2)
            loaded3 = np.loadtxt(path3)
            scores = {}
            for perm in itertools.permutations(range(3)):
                score = 0.0
                for col in range(2):
                    score += float(np.corrcoef(loaded2[:, col], loaded3[:, perm[col]])[0, 1])
                scores[perm] = score
            ranked = sorted(scores.values(), reverse=True)
            winners = [perm for perm, score in scores.items() if score == ranked[0]]
            self.assertEqual(len(winners), 1)
            self.assertGreater(ranked[0] - ranked[1], 0.2)
            out = os.path.join(tmp, "out")
            argv = [
                "--q", path2, path3,
                "--ids", ids,
                "--align-method", "hungarian",
                "--outdir", out,
            ]
            args = qbar.build_parser().parse_args(argv)
            result = qbar.api.run(args, argv)
        self.assertEqual(list(result.permutations[2]), [0, 1])
        self.assertEqual(list(result.permutations[3]), list(winners[0]))
        basenames = [os.path.basename(path) for path in result.paths]
        self.assertIn("perm_K3.tsv", basenames)
        self.assertIn("order.tsv", basenames)

    def test_core_modules_do_not_import_pil(self):
        """Importing align, order, report, io, and api must not import PIL.

        Checkout puts the repository ``src`` directory first on sys.path.
        Installed mode uses the interpreter's installed package. The active
        mode is the one selected by ``QBAR_TEST_INSTALLED``.
        """
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
        if os.environ.get("QBAR_TEST_INSTALLED") == "1":
            code = (
                "import qbar.align\n"
                "import qbar.order\n"
                "import qbar.report\n"
                "import qbar.io\n"
                "import qbar.api\n"
                "import sys\n"
                "raise SystemExit(0 if 'PIL' not in sys.modules else 1)\n"
            )
        else:
            code = (
                "import sys\n"
                "sys.path.insert(0, %r)\n"
                "import qbar.align\n"
                "import qbar.order\n"
                "import qbar.report\n"
                "import qbar.io\n"
                "import qbar.api\n"
                "raise SystemExit(0 if 'PIL' not in sys.modules else 1)\n"
            ) % src
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tempfile.mkdtemp(),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    def test_run_and_main_are_reachable(self):
        """``qbar.api.run`` and ``qbar.main`` exist in the active import mode."""
        import qbar.api
        self.assertTrue(callable(qbar.api.run))
        self.assertTrue(callable(qbar.main))
        self.assertIs(qbar.run, qbar.api.run)


class ProvenanceTests(unittest.TestCase):
    def test_provenance_defaults_off(self):
        """``--provenance`` is a store_true flag and defaults off.

        The help string is the one sentence on ``build_parser``.
        """
        parser = qbar.build_parser()
        action = _cli_flag(parser, "--provenance")
        self.assertEqual(
            action.help,
            "Also write run.json, recording the version, options, input hashes, and dependency versions",
        )
        self.assertIs(action.default, False)
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertIs(args.provenance, False)
        self.assertIs(qbar.write_run_json, qbar.api.write_run_json)

    def test_run_json_hashes_abc_and_records_greedy_default(self):
        """Hash the file bytes in this test, and require the greedy default.

        The file whose contents are the three bytes ``abc`` is the fam
        file. The expected sha256 is ``hashlib.sha256(b"abc").hexdigest()``
        computed here, and nbytes is 3. ``align_method`` must be the
        string ``greedy`` because ``build_parser`` sets that default.
        This test reads that default from the parser and requires the
        recorded value to equal it. The command omits ``--align-method``.
        """
        import hashlib
        import json
        import platform

        import PIL
        import scipy

        expected_abc = hashlib.sha256(b"abc").hexdigest()
        parser = qbar.build_parser()
        parser_default = _cli_flag(parser, "--align-method").default
        self.assertEqual(parser_default, "greedy")
        with tempfile.TemporaryDirectory() as tmp:
            q2 = os.path.join(tmp, "t.2.Q")
            q3 = os.path.join(tmp, "t.3.Q")
            fam = os.path.join(tmp, "abc.fam")
            groups = os.path.join(tmp, "groups.tsv")
            order = os.path.join(tmp, "order.txt")
            color = os.path.join(tmp, "colors.txt")
            with open(q2, "wb") as handle:
                handle.write(b"0.25 0.75\n")
            with open(q3, "wb") as handle:
                handle.write(b"0.20 0.30 0.50\n")
            with open(fam, "wb") as handle:
                handle.write(b"abc")
            with open(groups, "wb") as handle:
                handle.write(b"analysis_IID\tDong_Grp\nabc\tA\n")
            with open(order, "wb") as handle:
                handle.write(b"abc\n")
            with open(color, "wb") as handle:
                handle.write(b"A #112233\n")
            out = os.path.join(tmp, "out")
            argv = [
                "--q", q2, q3,
                "--fam", fam,
                "--groups", groups,
                "--order-file", order,
                "--color-file", color,
                "--outdir", out,
                "--provenance",
            ]
            self.assertNotIn("--align-method", argv)
            args = parser.parse_args(argv)
            result = qbar.api.run(args, argv)
            run_json = os.path.join(out, "run.json")
            self.assertIn(run_json, result.paths)
            self.assertTrue(os.path.isfile(os.path.join(out, "args.txt")))
            with open(run_json, "rb") as handle:
                raw = handle.read()
            self.assertTrue(raw.endswith(b"}\n"))
            self.assertNotIn(b"\r", raw)
            text = raw.decode("utf-8")
            self.assertNotIn("Namespace", text)
            payload = json.loads(text)
            self.assertEqual(
                list(payload),
                [
                    "qbar_version",
                    "git_commit",
                    "argv",
                    "resolved_options",
                    "inputs",
                    "numpy",
                    "scipy",
                    "pillow",
                    "python",
                    "started",
                    "finished",
                    "platform",
                ],
            )
            self.assertEqual(payload["qbar_version"], qbar.__version__)
            self.assertEqual(payload["argv"], argv)
            self.assertEqual(payload["resolved_options"]["align_method"], "greedy")
            self.assertEqual(payload["resolved_options"]["align_method"], parser_default)
            self.assertEqual(list(payload["resolved_options"]), sorted(vars(args)))
            self.assertIs(payload["resolved_options"]["provenance"], True)
            wanted = [q2, q3, fam, groups, order, color]
            self.assertEqual([item["path"] for item in payload["inputs"]], wanted)
            by_path = {item["path"]: item for item in payload["inputs"]}
            self.assertEqual(by_path[fam]["sha256"], expected_abc)
            self.assertEqual(by_path[fam]["nbytes"], 3)
            for path in wanted:
                with open(path, "rb") as handle:
                    data = handle.read()
                self.assertEqual(by_path[path]["sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(by_path[path]["nbytes"], len(data))
            self.assertRegex(payload["git_commit"], r"^(?:[0-9a-f]{40}|unknown)$")
            stamp = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?[+-]\d{2}:\d{2}$"
            self.assertRegex(payload["started"], stamp)
            self.assertRegex(payload["finished"], stamp)
            self.assertEqual(payload["numpy"], np.__version__)
            self.assertEqual(payload["scipy"], scipy.__version__)
            self.assertEqual(payload["pillow"], PIL.__version__)
            self.assertEqual(payload["python"], platform.python_version())
            self.assertEqual(payload["platform"], platform.platform())
            self.assertNotIn("Pillow", payload)

    def test_default_command_writes_no_run_json(self):
        """A command without ``--provenance`` writes no run.json.

        ``args.txt`` bytes from two runs of the same command are equal.
        The Q file is a tiny synthetic matrix in a temporary directory.
        """
        with tempfile.TemporaryDirectory() as tmp:
            q_path = os.path.join(tmp, "t.2.Q")
            ids_path = os.path.join(tmp, "ids.txt")
            with open(q_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("0.25 0.75\n0.40 0.60\n")
            with open(ids_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("a\nb\n")
            out = os.path.join(tmp, "out")
            argv = ["--q", q_path, "--ids", ids_path, "--outdir", out]
            self.assertNotIn("--provenance", argv)
            qbar.main(argv)
            args_path = os.path.join(out, "args.txt")
            with open(args_path, "rb") as handle:
                first = handle.read()
            self.assertNotIn("run.json", os.listdir(out))
            qbar.main(argv)
            with open(args_path, "rb") as handle:
                second = handle.read()
            self.assertEqual(first, second)
            self.assertNotIn("run.json", os.listdir(out))
            self.assertGreater(len(first), 0)

    def test_write_run_json_stores_namespace_as_object(self):
        """A Namespace is written as an object, not as its Python repr."""
        import argparse
        import json

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "run.json")
            payload = {
                "resolved_options": argparse.Namespace(align_method="greedy", width=3),
            }
            qbar.write_run_json(path, payload)
            with open(path, "rb") as handle:
                raw = handle.read()
            self.assertTrue(raw.endswith(b"\n"))
            self.assertNotIn(b"Namespace", raw)
            loaded = json.loads(raw.decode("utf-8"))
            self.assertEqual(
                loaded["resolved_options"],
                {"align_method": "greedy", "width": 3},
            )
            self.assertEqual(
                list(loaded["resolved_options"]),
                ["align_method", "width"],
            )


class InputFormatTests(unittest.TestCase):
    def test_meanq_roundtrip_and_filename_k(self):
        """A 4 by 2 matrix written here is read back as that array.

        ``toy.3.meanQ`` with 2 columns raises ``SystemExit``. A non-numeric
        token raises the same message as a bad ``.Q`` file.
        """
        text_rows = [
            ["0.1", "0.9"],
            ["0.2", "0.8"],
            ["0.3", "0.7"],
            ["0.4", "0.6"],
        ]
        built = np.array([[float(cell) for cell in row] for row in text_rows])
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "toy.2.meanQ")
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                for row in text_rows:
                    handle.write(" ".join(row) + " \n")
            got = qbar.read_q(path, format="meanq")
            self.assertEqual(got.shape, (4, 2))
            self.assertTrue(np.array_equal(got, built))
            self.assertEqual(qbar.k_of(path, got, format="meanq"), built.shape[1])
            bad = os.path.join(td, "toy.3.meanQ")
            with open(bad, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("0.1 0.9\n")
            with self.assertRaises(SystemExit) as ctx:
                qbar.load_q_set([bad], format="meanq")
            self.assertEqual(
                ctx.exception.code,
                "%s filename says K=%d, but the column count is %d" % (bad, 3, 2),
            )
            text = os.path.join(td, "text.2.meanQ")
            with open(text, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("0.1 x\n")
            with self.assertRaises(SystemExit) as ctx_text:
                qbar.read_q(text, format="meanq")
            self.assertEqual(
                ctx_text.exception.code,
                "Q must be whitespace-separated numbers: %s" % text,
            )

    def test_meanq_opened_first_line(self):
        """The opened fastStructure first line is one row and three columns.

        Expected values are ``float()`` of the tokens in this string.
        """
        line = "0.771684  0.227893  0.000423"
        expected = np.array([[float(tok) for tok in line.split()]])
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "opened.3.meanQ")
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
            got = qbar.read_q(path, format="meanq")
            self.assertEqual(got.shape, (1, 3))
            self.assertTrue(np.array_equal(got, expected))
            self.assertEqual(int(got.shape[1]), qbar.k_of(path, got, format="meanq"))

    def test_qopt_fprintf_rows(self):
        """Three rows written with ``%.20f `` and a newline.

        ``myoutfiles.qopt`` has no filename K. The column count is K.
        """
        rows = [
            [0.25, 0.75],
            [0.5, 0.5],
            [0.125, 0.875],
        ]
        lines = []
        for row in rows:
            lines.append("".join("%.20f " % value for value in row) + "\n")
        for line in lines:
            self.assertTrue(line.endswith(" \n"))
        expected = np.array([[float(tok) for tok in line.split()] for line in lines])
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "myoutfiles.qopt")
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("".join(lines))
            got = qbar.read_q(path, format="qopt")
            self.assertEqual(got.shape, (3, 2))
            self.assertTrue(np.array_equal(got, expected))
            self.assertEqual(qbar.k_of(path, got, format="qopt"), 2)

    def test_ind_first_column_and_fam_conflict(self):
        """Column 1 of an EIGENSTRAT .ind line is the sample ID.

        The first line begins with a tab. ``F`` is not the ID. A second
        line is the second ID, including when its label is ``Ignore``.
        ``--ind`` with ``--fam`` raises ``SystemExit``.
        """
        import io
        from contextlib import redirect_stderr

        first = "\t     SAMPLE0 F       Case"
        second = "SAMPLE1 U Ignore"
        long_id = "N" * 40
        self.assertEqual(len(long_id), 40)
        self.assertEqual(first.split()[0], "SAMPLE0")
        self.assertNotEqual(first.split()[0], "F")
        with tempfile.TemporaryDirectory() as td:
            ind = os.path.join(td, "toy.ind")
            with open(ind, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(first + "\n")
                handle.write(second + "\n")
            buf = io.StringIO()
            with redirect_stderr(buf):
                got = qbar.load_ids(None, None, ind=ind)
            self.assertEqual(got, ["SAMPLE0", "SAMPLE1"])
            self.assertNotIn("more than one field", buf.getvalue())
            self.assertEqual(buf.getvalue(), "")
            long_path = os.path.join(td, "long.ind")
            with open(long_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(long_id + " X Pop\n")
            self.assertEqual(qbar.load_ids(None, None, ind=long_path), [long_id])
            qpath = os.path.join(td, "t.2.Q")
            with open(qpath, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("0.2 0.8\n0.4 0.6\n")
            fam = os.path.join(td, "t.fam")
            with open(fam, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("F SAMPLE0 0 0 0 -9\nF SAMPLE1 0 0 0 -9\n")
            out = os.path.join(td, "out")
            qbar.main(["--q", qpath, "--ind", ind, "--outdir", out])
            with open(os.path.join(out, "order.tsv"), encoding="utf-8") as handle:
                rows = [line.split("\t")[1] for line in handle.read().splitlines()[1:]]
            self.assertEqual(rows, ["SAMPLE0", "SAMPLE1"])
            with self.assertRaises(SystemExit) as ctx:
                qbar.main([
                    "--q", qpath, "--fam", fam, "--ind", ind,
                    "--outdir", os.path.join(td, "both"),
                ])
            self.assertEqual(ctx.exception.code, "--fam and --ind: keep only one")
            with self.assertRaises(SystemExit) as ctx_ids:
                qbar.load_ids(None, "ids.txt", ind=ind)
            self.assertEqual(ctx_ids.exception.code, "--ids and --ind: keep only one")
            with self.assertRaises(SystemExit) as ctx_fam_ids:
                qbar.load_ids("a.fam", "ids.txt")
            self.assertEqual(ctx_fam_ids.exception.code, "--fam and --ids: keep only one")
            with self.assertRaises(SystemExit) as ctx_all:
                qbar.load_ids("a.fam", "ids.txt", ind=ind)
            self.assertEqual(ctx_all.exception.code, "--fam and --ids and --ind: keep only one")
            with self.assertRaises(SystemExit) as ctx_none:
                qbar.load_ids(None, None)
            self.assertEqual(
                ctx_none.exception.code,
                "Need --fam (PLINK .fam) or --ids (one IID per line, in the same order as the Q rows)",
            )

    def test_directory_glob_follows_format(self):
        """Default admixture skips a .meanQ that sits in the directory.

        meanq globs ``*.meanQ`` then ``*.meanq``. qopt globs ``*.qopt``
        then ``*.QOPT``. An explicit path is accepted when the format matches.
        ``load_q_set`` with one argument still reads a ``.Q`` file.
        """
        with tempfile.TemporaryDirectory() as td:
            folder = os.path.join(td, "qs")
            os.makedirs(folder)
            q_path = os.path.join(folder, "a.2.Q")
            mean_path = os.path.join(folder, "b.2.meanQ")
            low_path = os.path.join(folder, "c.2.meanq")
            qopt_path = os.path.join(folder, "d.2.qopt")
            upper_path = os.path.join(folder, "e.2.QOPT")
            for path, text in (
                (q_path, "0.2 0.8\n"),
                (mean_path, "0.3 0.7\n"),
                (low_path, "0.4 0.6\n"),
                (qopt_path, "0.1 0.9 \n"),
                (upper_path, "0.6 0.4\n"),
            ):
                with open(path, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(text)
            self.assertEqual(qbar.collect_q([folder]), [q_path])
            self.assertEqual(
                qbar.collect_q([folder], format="meanq"),
                [mean_path, low_path],
            )
            self.assertEqual(
                qbar.collect_q([folder], format="qopt"),
                [qopt_path, upper_path],
            )
            os.symlink(mean_path, os.path.join(folder, "alias.2.meanq"))
            again = qbar.collect_q([folder], format="meanq")
            self.assertEqual(again, [mean_path, low_path])
            self.assertEqual(len(again), len({os.path.realpath(p) for p in again}))
            only = os.path.join(td, "only_mean")
            os.makedirs(only)
            lonely = os.path.join(only, "z.2.meanQ")
            with open(lonely, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("0.2 0.8\n")
            with self.assertRaises(SystemExit) as ctx:
                qbar.collect_q([only])
            self.assertIn("The directory has no .Q or .q files", str(ctx.exception.code))
            q_by_k, src = qbar.load_q_set([mean_path], format="meanq")
            self.assertEqual(list(q_by_k), [2])
            self.assertTrue(np.array_equal(q_by_k[2], np.array([[float("0.3"), float("0.7")]])))
            self.assertEqual(src[2], mean_path)
            plain = os.path.join(td, "plain.2.Q")
            with open(plain, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("0.2 0.8\n")
            one, one_src = qbar.load_q_set([plain])
            self.assertEqual(list(one), [2])
            self.assertEqual(one_src[2], plain)
            self.assertTrue(np.array_equal(one[2], np.array([[float("0.2"), float("0.8")]])))

    def test_wrong_extension_names_path_and_format(self):
        matrix = np.array([[0.2, 0.8]])
        with tempfile.TemporaryDirectory() as td:
            matching = {
                "toy.2.meanQ": "meanq",
                "toy.2.Q": "admixture",
                "toy.2.qopt": "qopt",
            }
            for name, good in matching.items():
                path = os.path.join(td, name)
                with open(path, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write("0.2 0.8\n")
                self.assertEqual(qbar.k_of(path, matrix, format=good), 2)
                for fmt in ("admixture", "meanq", "qopt"):
                    if fmt == good:
                        continue
                    with self.assertRaises(SystemExit) as ctx:
                        qbar.k_of(path, matrix, format=fmt)
                    self.assertEqual(
                        ctx.exception.code,
                        "%s does not have the extension for format %s" % (path, fmt),
                    )
            missing = os.path.join(td, "toy.2.Q")
            with self.assertRaises(SystemExit) as ctx_bad:
                qbar.read_q(missing, format="nope")
            self.assertEqual(
                ctx_bad.exception.code,
                "Q format must be admixture, meanq, or qopt, got %s" % "nope",
            )

    def test_q_format_and_ind_help(self):
        parser = qbar.build_parser()
        q_format = _cli_flag(parser, "--q-format")
        self.assertEqual(q_format.help, "Matrix layout to read")
        self.assertEqual(q_format.default, "admixture")
        self.assertEqual(list(q_format.choices), ["admixture", "meanq", "qopt", "chromopainter"])
        ind = _cli_flag(parser, "--ind")
        self.assertEqual(ind.help, "EIGENSTRAT .ind, three columns, sample id in column 1")
        self.assertIsNone(ind.default)
        args = parser.parse_args(["--q", "a.Q", "--outdir", "o"])
        self.assertEqual(args.q_format, "admixture")
        self.assertIsNone(args.ind)


class LanguageTests(unittest.TestCase):
    def test_english_help_and_column_defaults(self):
        parser = qbar.build_parser()
        help_s = parser.format_help()
        self.assertTrue(all(ord(ch) < 128 for ch in help_s))
        self.assertIn("greedy is the default align method", help_s)
        self.assertIn("--language", help_s)
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        language = _cli_flag(parser, "--language")
        self.assertEqual(list(language.choices), ["en", "zh"])
        self.assertEqual(language.default, "en")
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertEqual(args.id_col, "analysis_IID")
        self.assertEqual(args.group_col, "Dong_Grp")
        self.assertEqual(args.language, "en")
        self.assertIn("language", vars(args))
        zh = qbar.build_parser(language="zh").format_help()
        self.assertIn(
            "读 ADMIXTURE 的 Q，按指定规则排人，跨 K 对齐列，写出结构条形图。",
            zh,
        )

    def test_missing_id_follows_language(self):
        english = (
            "Need --fam (PLINK .fam) or --ids "
            "(one IID per line, in the same order as the Q rows)"
        )
        chinese = "需要 --fam（PLINK .fam）或 --ids（一行一个 IID，顺序与 Q 的行一致）"
        with tempfile.TemporaryDirectory() as td:
            qpath = os.path.join(td, "t.2.Q")
            with open(qpath, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("0.2 0.8\n")
            with self.assertRaises(SystemExit) as ctx:
                qbar.main(["--q", qpath, "--outdir", os.path.join(td, "out")])
            self.assertEqual(ctx.exception.code, english)
            with self.assertRaises(SystemExit) as ctx_zh:
                qbar.main([
                    "--q", qpath, "--language", "zh",
                    "--outdir", os.path.join(td, "outzh"),
                ])
            self.assertEqual(ctx_zh.exception.code, chinese)
            import io
            from contextlib import redirect_stdout
            zh_help = io.StringIO()
            with self.assertRaises(SystemExit) as ctx_help:
                with redirect_stdout(zh_help):
                    qbar.main(["--help", "--language", "zh"])
            self.assertEqual(ctx_help.exception.code, 0)
            self.assertIn(
                "读 ADMIXTURE 的 Q，按指定规则排人，跨 K 对齐列，写出结构条形图。",
                zh_help.getvalue(),
            )
            en_help = io.StringIO()
            with self.assertRaises(SystemExit) as ctx_en:
                with redirect_stdout(en_help):
                    qbar.main(["--help"])
            self.assertEqual(ctx_en.exception.code, 0)
            self.assertIn("greedy is the default align method", en_help.getvalue())
            self.assertTrue(all(ord(ch) < 128 for ch in en_help.getvalue()))


def _invented_banner(path, *, k="4", seed="11", cv="0.81234", loglik="-12345.678",
                     iterations="9", cv_line=True, truncated=False):
    # Line structure follows ADMIXTURE 1.3.0 stdout opened 2026-10-23.
    # The numbers are invented.
    tab = "\t"
    em = (
        "1 (EM) " + tab + "Elapsed: 1.5" + tab
        + "Loglikelihood: -1000.25" + tab + "(delta): 12.5"
    )
    qn = (
        "1 (QN/Block) " + tab + "Elapsed: 2.25" + tab
        + "Loglikelihood: -900.5" + tab + "(delta): 0.02"
    )
    lines = [
        "****                   ADMIXTURE Version 1.3.0                  ****",
        "****                                                ****",
        "",
        "Cross-validation will be performed.  Folds=4.",
        "Parallel execution requested.  Will use 2 threads.",
        "Random seed: %s" % seed,
        "Point estimation method: Block relaxation algorithm",
        "Convergence acceleration algorithm: QuasiNewton, 3 secant conditions",
        "Point estimation will terminate when objective function delta < 0.002",
        "Estimation of standard errors disabled; will compute point estimates only.",
        "Size of G: 12x34",
        "Performing five EM steps to prime main algorithm",
        em,
        "Initial loglikelihood: -2222.5",
        "Starting main algorithm",
        qn,
        "Summary: ",
        "Converged in %s iterations (3.5 sec)" % iterations,
        "Loglikelihood: %s" % loglik,
        "Fst divergences between estimated populations: ",
        tab + "Pop0" + tab + "Pop1" + tab,
        "Pop0" + tab,
        "Pop1" + tab + "0.12" + tab,
    ]
    if cv_line:
        lines.append("CV error (K=%s): %s" % (k, cv))
    lines.append("Writing output files.")
    if truncated:
        lines.append("4 (QN/Block)")
        text = "\n".join(lines)
    else:
        text = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _tiny_q(directory):
    q_path = os.path.join(directory, "t.2.Q")
    ids_path = os.path.join(directory, "ids.txt")
    with open(q_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("0.4 0.6\n")
    with open(ids_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("s1\n")
    return q_path, ids_path


class CvLoglikTests(unittest.TestCase):
    def test_banner_row_keeps_printed_tokens(self):
        from qbar.logs import parse_admixture_log
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "run.out")
            _invented_banner(path)
            rows = parse_admixture_log(path)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["file"], path)
        self.assertEqual(row["k"], "4")
        self.assertEqual(row["seed"], "11")
        self.assertEqual(row["cv_error"], "0.81234")
        self.assertEqual(row["loglik"], "-12345.678")
        self.assertEqual(row["iterations"], "9")
        self.assertEqual(row["converged"], "yes")
        self.assertEqual(row["warnings"], "NA")
        self.assertNotEqual(row["loglik"], "-2222.5")

    def test_missing_cv_warns_and_keeps_iterations(self):
        import io
        from contextlib import redirect_stderr
        from qbar.logs import parse_admixture_log
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "nocv.out")
            _invented_banner(path, cv_line=False, iterations="6", seed="12")
            english = "Warning: %s has no CV error line" % path
            chinese = "注意：%s 没有 CV error 行" % path
            buf = io.StringIO()
            with redirect_stderr(buf):
                rows = parse_admixture_log(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["cv_error"], "NA")
            self.assertEqual(rows[0]["k"], "NA")
            self.assertEqual(rows[0]["iterations"], "6")
            self.assertEqual(rows[0]["warnings"], english)
            self.assertIn(english, buf.getvalue())
            buf_zh = io.StringIO()
            with redirect_stderr(buf_zh):
                rows_zh = parse_admixture_log(path, language="zh")
            self.assertEqual(rows_zh[0]["warnings"], chinese)
            self.assertIn(chinese, buf_zh.getvalue())

    def test_cv_only_file_returns_one_row_per_line(self):
        from qbar.logs import parse_admixture_log
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "grep.txt")
            # Line structure follows ADMIXTURE 1.3.0 stdout opened 2026-10-23.
            # The numbers are invented.
            text = "\n".join([
                "CV error (K=2): 0.11",
                "CV error (K=3): 0.22",
                "CV error (K=6): 0.33",
            ]) + "\n"
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            rows = parse_admixture_log(path)
        self.assertEqual(len(rows), 3)
        self.assertEqual([row["k"] for row in rows], ["2", "3", "6"])
        self.assertEqual([row["cv_error"] for row in rows], ["0.11", "0.22", "0.33"])
        for row in rows:
            self.assertEqual(row["file"], path)
            self.assertEqual(row["seed"], "NA")
            self.assertEqual(row["loglik"], "NA")
            self.assertEqual(row["warnings"], "NA")

    def test_bad_line_names_path_and_hello(self):
        from qbar.logs import parse_admixture_log
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bad.out")
            text = (
                "****                   ADMIXTURE Version 1.3.0                  ****\n"
                "hello\n"
            )
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            with self.assertRaises(SystemExit) as ctx:
                parse_admixture_log(path)
        message = str(ctx.exception)
        self.assertIn(path, message)
        self.assertIn("hello", message)

    def test_truncated_iteration_returns_a_row(self):
        import io
        from contextlib import redirect_stderr
        from qbar.logs import parse_admixture_log
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cut.out")
            _invented_banner(path, truncated=True, k="3", cv="0.55", seed="14")
            warning = "Warning: %s is truncated" % path
            buf = io.StringIO()
            with redirect_stderr(buf):
                rows = parse_admixture_log(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["cv_error"], "0.55")
            self.assertEqual(rows[0]["warnings"], warning)
            self.assertIn(warning, buf.getvalue())
            both = os.path.join(td, "both.out")
            _invented_banner(both, cv_line=False, truncated=True, seed="15")
            no_cv = "Warning: %s has no CV error line" % both
            cut = "Warning: %s is truncated" % both
            buf_both = io.StringIO()
            with redirect_stderr(buf_both):
                rows_both = parse_admixture_log(both)
            self.assertEqual(rows_both[0]["warnings"], no_cv + "; " + cut)
            self.assertIn(no_cv, buf_both.getvalue())
            self.assertIn(cut, buf_both.getvalue())

    def test_plot_median_min_max_and_count_match_tsv(self):
        from qbar.plot_static import cv_k_marks
        with tempfile.TemporaryDirectory() as td:
            q_path, ids_path = _tiny_q(td)
            logs = []
            specs = [
                ("a.out", "3", "0.25", "101"),
                ("b.out", "3", "0.75", "102"),
                ("c.out", "5", "0.125", "103"),
            ]
            for name, k, cv, seed in specs:
                path = os.path.join(td, name)
                _invented_banner(
                    path, k=k, cv=cv, seed=seed,
                    loglik="-10.5", iterations="4",
                )
                logs.append(path)
            out = os.path.join(td, "out")
            qbar.main([
                "--q", q_path, "--ids", ids_path, "--outdir", out,
                "--logs", logs[0], logs[1], logs[2],
            ])
            tsv = os.path.join(out, "cv_loglik.tsv")
            png = os.path.join(out, "cv_loglik.png")
            pdf = os.path.join(out, "cv_loglik.pdf")
            with open(tsv, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            header = lines[0].split("\t")
            self.assertEqual(
                header,
                ["file", "k", "seed", "cv_error", "loglik", "iterations", "converged", "warnings"],
            )
            parsed = []
            for line in lines[1:]:
                cells = line.split("\t")
                parsed.append(dict(zip(header, cells)))
            by_k = {}
            for row in parsed:
                by_k.setdefault(int(row["k"]), []).append(float(row["cv_error"]))
            self.assertEqual(sorted(by_k), [3, 5])
            self.assertEqual(by_k[3], [0.25, 0.75])
            self.assertEqual(by_k[5], [0.125])
            self.assertEqual(float(np.min(by_k[3])), 0.25)
            self.assertEqual(float(np.max(by_k[3])), 0.75)
            self.assertEqual(float(np.median(by_k[3])), 0.5)
            self.assertEqual(len(by_k[3]), 2)
            self.assertEqual(float(np.median(by_k[5])), 0.125)
            self.assertEqual(len(by_k[5]), 1)
            marks = {item["k"]: item for item in cv_k_marks(parsed)}
            self.assertEqual(marks[3]["median"], float(np.median(by_k[3])))
            self.assertEqual(marks[3]["vmin"], float(np.min(by_k[3])))
            self.assertEqual(marks[3]["vmax"], float(np.max(by_k[3])))
            self.assertEqual(marks[3]["n"], 2)
            self.assertEqual(marks[5]["n"], 1)
            self.assertEqual(marks[5]["median"], float(np.median(by_k[5])))
            with Image.open(png) as image:
                self.assertEqual(image.size, (800, 500))
                self.assertEqual(image.mode, "RGB")
            self.assertGreater(os.path.getsize(pdf), 0)

    def test_command_without_logs_skips_cv_table(self):
        with tempfile.TemporaryDirectory() as td:
            q_path, ids_path = _tiny_q(td)
            out = os.path.join(td, "out")
            qbar.main(["--q", q_path, "--ids", ids_path, "--outdir", out])
            self.assertTrue(os.path.isfile(os.path.join(out, "args.txt")))
            self.assertFalse(os.path.exists(os.path.join(out, "cv_loglik.tsv")))
            self.assertFalse(os.path.exists(os.path.join(out, "cv_loglik.png")))
            self.assertFalse(os.path.exists(os.path.join(out, "cv_loglik.pdf")))
            with open(os.path.join(out, "args.txt"), encoding="utf-8") as handle:
                args_txt = handle.read()
            self.assertNotIn("--logs", args_txt)

    def test_logs_map_checks(self):
        with tempfile.TemporaryDirectory() as td:
            q_path, ids_path = _tiny_q(td)
            log_a = os.path.join(td, "a.out")
            log_b = os.path.join(td, "b.out")
            _invented_banner(log_a, k="2", cv="0.4", seed="21", loglik="-8.5")
            _invented_banner(log_b, k="3", cv="0.3", seed="22", loglik="-8.25")
            out = os.path.join(td, "out")
            map_path = os.path.join(td, "map.txt")
            with open(map_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("%s %s\n%s %s\n" % (log_a, q_path, log_b, q_path))
            qbar.main([
                "--q", q_path, "--ids", ids_path, "--outdir", out,
                "--logs", log_a, log_b, "--logs-map", map_path, "--provenance",
            ])
            tsv = os.path.join(out, "cv_loglik.tsv")
            with open(tsv, encoding="utf-8") as handle:
                header = handle.readline().rstrip("\n")
            self.assertNotIn("q_path", header)
            self.assertFalse(any(name.startswith("pair") for name in os.listdir(out)))
            import json
            with open(os.path.join(out, "run.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
            input_paths = [item["path"] for item in payload["inputs"]]
            self.assertEqual(input_paths[-3:], [log_a, log_b, map_path])

            missing_q = os.path.join(td, "missing.Q")
            bad_map = os.path.join(td, "missing-q.txt")
            with open(bad_map, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("%s %s\n" % (log_a, missing_q))
            with self.assertRaises(SystemExit) as ctx_q:
                qbar.main([
                    "--q", q_path, "--ids", ids_path,
                    "--outdir", os.path.join(td, "out-missing-q"),
                    "--logs", log_a, "--logs-map", bad_map,
                ])
            self.assertIn("Mapped Q file not found:", str(ctx_q.exception))
            self.assertIn(missing_q, str(ctx_q.exception))

            other = os.path.join(td, "not-read.out")
            _invented_banner(other, k="2", cv="0.2", seed="23", loglik="-7.5")
            stray = os.path.join(td, "stray.txt")
            with open(stray, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("%s %s\n" % (other, q_path))
            with self.assertRaises(SystemExit) as ctx_log:
                qbar.main([
                    "--q", q_path, "--ids", ids_path,
                    "--outdir", os.path.join(td, "out-stray"),
                    "--logs", log_a, "--logs-map", stray,
                ])
            self.assertIn("is not in --logs", str(ctx_log.exception))
            self.assertIn(other, str(ctx_log.exception))

            with self.assertRaises(SystemExit) as ctx_flag:
                qbar.main([
                    "--q", q_path, "--ids", ids_path,
                    "--outdir", os.path.join(td, "out-nomap"),
                    "--logs-map", map_path,
                ])
            self.assertEqual(ctx_flag.exception.code, "--logs-map requires --logs")

    def test_parser_defaults_stay(self):
        parser = qbar.build_parser()
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        logs = _cli_flag(parser, "--logs")
        logs_map = _cli_flag(parser, "--logs-map")
        self.assertEqual(logs.nargs, "+")
        self.assertFalse(logs.required)
        self.assertIsNone(logs.default)
        self.assertEqual(
            logs.help,
            "ADMIXTURE stdout files, a quoted wildcard, or a directory. "
            "A directory reads .out and .log. Default is off.",
        )
        self.assertEqual(
            logs_map.help,
            "Two columns, log path and Q path, no header. Each log must be "
            "one of the --logs files, and each Q path must exist.",
        )
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertIsNone(args.logs)
        self.assertIsNone(args.logs_map)
        self.assertEqual(args.id_col, "analysis_IID")
        self.assertEqual(args.group_col, "Dong_Grp")


def _f6_row(k, cv="NA", loglik="NA"):
    # Numbers passed in by the caller are invented.
    return {
        "file": "invented",
        "k": "NA" if k == "NA" else str(k),
        "seed": "NA",
        "cv_error": cv,
        "loglik": loglik,
        "iterations": "NA",
        "converged": "NA",
        "warnings": "NA",
    }


def _f6_by_k(table):
    return {int(row["k"]): row for row in table}


_F6_CAVEAT = (
    "These are heuristics. None of them identifies a true K. "
    "Real populations may not be discrete. Choose K by the biological "
    "question and show several K."
)

_F6_COLUMNS = [
    "k", "n_runs", "cv_median", "cv_min", "cv_max", "loglik_mean",
    "loglik_sd", "delta_k", "min_median_cv", "elbow_k", "plateau_k",
]


class SelectKTests(unittest.TestCase):
    def _assert_summary_repeated(self, table):
        self.assertGreater(len(table), 0)
        for row in table:
            self.assertEqual(list(row.keys()), _F6_COLUMNS)
            self.assertEqual(row["min_median_cv"], table[0]["min_median_cv"])
            self.assertEqual(row["elbow_k"], table[0]["elbow_k"])
            self.assertEqual(row["plateau_k"], table[0]["plateau_k"])

    def test_selectk_module_has_no_module_level_pil_import(self):
        import qbar.selectk as selectk
        source = selectk.__file__
        with open(source, encoding="utf-8") as handle:
            for line in handle:
                self.assertFalse(line.startswith("import PIL"))
                self.assertFalse(line.startswith("from PIL"))

    def test_cv_series_min_median_and_elbow(self):
        # Invented CV errors. Hand calculation:
        # d2(3) = 1.0 - 2*0.5 + 0.4 = 0.4
        # d2(4) = 0.5 - 2*0.4 + 0.39 = 0.09
        # 0.4 is larger than 0.09, so elbow_k is 3.
        # The smallest median is 0.39 at K=5, so min_median_cv is 5.
        from qbar.selectk import select_k_table, select_k_text
        d2_3 = 1.0 - 2 * 0.5 + 0.4
        d2_4 = 0.5 - 2 * 0.4 + 0.39
        self.assertGreater(d2_3, d2_4)
        rows = [
            _f6_row(2, cv="1.0"),
            _f6_row(2, cv="NA"),
            _f6_row(3, cv="0.5"),
            _f6_row(4, cv="0.4"),
            _f6_row(5, cv="0.39"),
            _f6_row("NA", cv="0.01"),
        ]
        table = select_k_table(rows)
        by_k = _f6_by_k(table)
        self.assertEqual(sorted(by_k), [2, 3, 4, 5])
        self.assertEqual(by_k[2]["n_runs"], "2")
        self.assertEqual(by_k[2]["cv_median"], "1.0")
        self.assertEqual(by_k[3]["cv_median"], "0.5")
        self.assertEqual(by_k[4]["cv_median"], "0.4")
        self.assertEqual(by_k[5]["cv_median"], "0.39")
        self.assertEqual(by_k[5]["min_median_cv"], "5")
        self.assertEqual(by_k[5]["elbow_k"], "3")
        self._assert_summary_repeated(table)
        text = select_k_text(table)
        self.assertEqual(text.splitlines()[0], _F6_CAVEAT)
        self.assertNotIn("best K", text)

    def test_plateau_fraction_on_invented_loglik(self):
        # Invented median log-likelihoods at K = 2, 3, 4, 5:
        # -100, -90, -89, -89. One value, so the median is that value.
        # Gain from K-1 to K, divided by abs(median at K):
        # K=3: (-90 - -100) / abs(-90) = 10/90
        # K=4: (-89 - -90) / abs(-89) = 1/89
        # K=5: (-89 - -89) / abs(-89) = 0
        # plateau_fraction is 0.5.
        # 10/90 < 0.5, 1/89 < 0.5, and 0 < 0.5.
        # K=2 has no K-1. The smallest K below 0.5 whose larger
        # consecutive K stay below 0.5 is 3.
        from qbar.selectk import select_k_table
        self.assertLess(10 / 90, 0.5)
        self.assertLess(1 / 89, 0.5)
        self.assertLess(0, 0.5)
        rows = [
            _f6_row(2, loglik="-100"),
            _f6_row(3, loglik="-90"),
            _f6_row(4, loglik="-89"),
            _f6_row(5, loglik="-89"),
        ]
        table = select_k_table(rows, plateau_fraction=0.5)
        by_k = _f6_by_k(table)
        self.assertEqual(by_k[2]["loglik_mean"], "-100.0")
        self.assertEqual(by_k[3]["plateau_k"], "3")
        self._assert_summary_repeated(table)
        for row in table:
            self.assertEqual(row["delta_k"], "NA")

    def test_one_run_per_k_makes_every_delta_na(self):
        # Invented. One numeric log-likelihood at each K.
        from qbar.selectk import select_k_table, select_k_text
        rows = [
            _f6_row(2, cv="0.4", loglik="-10"),
            _f6_row(3, cv="0.3", loglik="-9"),
            _f6_row(4, cv="0.2", loglik="-8"),
        ]
        table = select_k_table(rows)
        for row in table:
            self.assertEqual(row["delta_k"], "NA")
            self.assertEqual(row["loglik_sd"], "NA")
        text = select_k_text(table)
        self.assertIn("fewer than 2", text)
        self.assertEqual(text.splitlines()[0], _F6_CAVEAT)
        self.assertNotIn("best K", text)

    def test_k_gap_makes_delta_na_across_the_gap(self):
        # Invented log-likelihoods, two runs at K = 2, 3, 4, 6. K = 5 is absent.
        # K=3 has both neighbours, so delta_k is a number.
        # K=4 is missing K+1, so the difference across the gap is NA.
        import math
        from qbar.selectk import select_k_table, select_k_text
        rows = []
        values = {2: (0.0, 2.0), 3: (0.0, 2.0), 4: (10.0, 12.0), 6: (10.0, 12.0)}
        for k, pair in values.items():
            for value in pair:
                rows.append(_f6_row(k, loglik=str(value)))
        table = select_k_table(rows)
        by_k = _f6_by_k(table)
        mean2 = (0.0 + 2.0) / 2.0
        mean3 = (0.0 + 2.0) / 2.0
        mean4 = (10.0 + 12.0) / 2.0
        sd3 = math.sqrt(((0.0 - mean3) ** 2 + (2.0 - mean3) ** 2) / 1.0)
        expected3 = abs(mean4 - 2.0 * mean3 + mean2) / sd3
        self.assertEqual(by_k[3]["delta_k"], str(float(expected3)))
        self.assertNotEqual(by_k[3]["delta_k"], "NA")
        self.assertEqual(by_k[4]["delta_k"], "NA")
        self.assertEqual(by_k[2]["delta_k"], "NA")
        self.assertEqual(by_k[6]["delta_k"], "NA")
        text = select_k_text(table)
        self.assertIn("undefined", text)
        self.assertIn("K gap", text)
        self.assertNotIn("best K", text)

    def test_delta_k_matches_evanno_expansion(self):
        # Invented log-likelihoods, two runs at each of K = 2, 3, 4, 5.
        # Hand calculation from the page 2614 expansion on the means:
        # deltaK = |L(K+1) - 2 L(K) + L(K-1)| / s[L(K)]
        # s is the sample standard deviation, divisor n - 1.
        # K=2: 0, 2. K=3: 10, 12. K=4: 14, 18. K=5: 20, 24.
        import math
        from qbar.selectk import select_k_table, select_k_text
        runs = {
            2: (0.0, 2.0),
            3: (10.0, 12.0),
            4: (14.0, 18.0),
            5: (20.0, 24.0),
        }
        rows = []
        for k, pair in runs.items():
            for value in pair:
                rows.append(_f6_row(k, cv="0.5", loglik=str(value)))
        means = {k: (pair[0] + pair[1]) / 2.0 for k, pair in runs.items()}
        sds = {}
        for k, pair in runs.items():
            center = means[k]
            sds[k] = math.sqrt(
                ((pair[0] - center) ** 2 + (pair[1] - center) ** 2) / 1.0
            )
        expected = {
            3: abs(means[4] - 2.0 * means[3] + means[2]) / sds[3],
            4: abs(means[5] - 2.0 * means[4] + means[3]) / sds[4],
        }
        table = select_k_table(rows)
        by_k = _f6_by_k(table)
        self.assertEqual(by_k[2]["delta_k"], "NA")
        self.assertEqual(by_k[5]["delta_k"], "NA")
        self.assertEqual(by_k[3]["delta_k"], str(float(expected[3])))
        self.assertEqual(by_k[4]["delta_k"], str(float(expected[4])))
        self.assertEqual(by_k[3]["loglik_mean"], str(float(means[3])))
        self.assertEqual(by_k[3]["loglik_sd"], str(float(sds[3])))
        self.assertEqual(by_k[3]["n_runs"], "2")
        self._assert_summary_repeated(table)
        text = select_k_text(table)
        self.assertEqual(text.splitlines()[0], _F6_CAVEAT)
        self.assertIn("adaptation", text)
        self.assertIn("does not support K = 1", text)
        self.assertNotIn("best K", text)
        self.assertNotIn("not verified", text)

    def test_zero_sd_makes_delta_na_at_that_k(self):
        # Invented. K=4 has two equal log-likelihoods, so its sd is 0.
        from qbar.selectk import select_k_table, select_k_text
        runs = {2: (0.0, 2.0), 3: (4.0, 6.0), 4: (8.0, 8.0), 5: (10.0, 14.0)}
        rows = []
        for k, pair in runs.items():
            for value in pair:
                rows.append(_f6_row(k, loglik=str(value)))
        table = select_k_table(rows)
        by_k = _f6_by_k(table)
        self.assertEqual(by_k[4]["loglik_sd"], "0.0")
        self.assertEqual(by_k[4]["delta_k"], "NA")
        self.assertNotEqual(by_k[3]["delta_k"], "NA")
        text = select_k_text(table)
        self.assertIn("K=4", text)
        self.assertIn("is 0", text)
        self.assertNotIn("best K", text)

    def test_overlapping_cv_ranges_are_listed_as_pairs(self):
        # Invented. K=2 spans 0.10 to 0.30 and K=3 spans 0.20 to 0.40.
        # K=5 is not a neighbour of K=3.
        from qbar.selectk import select_k_table, select_k_text
        rows = [
            _f6_row(2, cv="0.10"),
            _f6_row(2, cv="0.30"),
            _f6_row(3, cv="0.20"),
            _f6_row(3, cv="0.40"),
            _f6_row(5, cv="0.90"),
        ]
        text = select_k_text(select_k_table(rows))
        self.assertIn("2-3", text)
        self.assertNotIn("3-5", text)
        self.assertNotIn("best K", text)

    def test_select_k_without_logs_is_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            q_path = os.path.join(td, "t.2.Q")
            with open(q_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("0.4 0.6\n")
            with self.assertRaises(SystemExit) as ctx:
                qbar.main([
                    "--q", q_path, "--outdir", os.path.join(td, "out"),
                    "--select-k",
                ])
            self.assertEqual(ctx.exception.code, "--select-k requires --logs")
            with self.assertRaises(SystemExit) as ctx_zh:
                qbar.main([
                    "--q", q_path, "--language", "zh",
                    "--outdir", os.path.join(td, "outzh"),
                    "--select-k",
                ])
            self.assertEqual(ctx_zh.exception.code, "--select-k 需要 --logs")

    def test_logs_without_select_k_writes_no_select_files(self):
        with tempfile.TemporaryDirectory() as td:
            q_path, ids_path = _tiny_q(td)
            log_path = os.path.join(td, "a.out")
            _invented_banner(log_path, k="2", cv="0.4", seed="31", loglik="-8")
            out = os.path.join(td, "out")
            qbar.main([
                "--q", q_path, "--ids", ids_path, "--outdir", out,
                "--logs", log_path,
            ])
            self.assertTrue(os.path.isfile(os.path.join(out, "cv_loglik.tsv")))
            for name in ("select_k.tsv", "select_k.txt", "select_k.png", "select_k.pdf"):
                self.assertFalse(os.path.exists(os.path.join(out, name)))
            self.assertTrue(os.path.isfile(os.path.join(out, "bar_K2.png")))

    def test_select_k_writes_table_text_and_plots(self):
        # Invented banner numbers. The Q file is K=2, so the bar plot stays K=2.
        with tempfile.TemporaryDirectory() as td:
            q_path, ids_path = _tiny_q(td)
            logs = []
            for index, (k, cv, loglik) in enumerate((
                ("2", "1.0", "-100"),
                ("3", "0.5", "-90"),
                ("4", "0.4", "-89"),
                ("5", "0.39", "-89"),
            )):
                path = os.path.join(td, "k%s.out" % k)
                _invented_banner(
                    path, k=k, cv=cv, seed=str(40 + index), loglik=loglik,
                )
                logs.append(path)
            out = os.path.join(td, "out")
            qbar.main([
                "--q", q_path, "--ids", ids_path, "--outdir", out,
                "--logs", *logs, "--select-k", "--plateau-fraction", "0.5",
            ])
            self.assertTrue(os.path.isfile(os.path.join(out, "bar_K2.png")))
            self.assertFalse(os.path.exists(os.path.join(out, "bar_K3.png")))
            tsv = os.path.join(out, "select_k.tsv")
            with open(tsv, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(lines[0].split("\t"), _F6_COLUMNS)
            parsed = [dict(zip(_F6_COLUMNS, line.split("\t"))) for line in lines[1:]]
            self.assertEqual([row["k"] for row in parsed], ["2", "3", "4", "5"])
            self.assertEqual({row["min_median_cv"] for row in parsed}, {"5"})
            self.assertEqual({row["elbow_k"] for row in parsed}, {"3"})
            self.assertEqual({row["plateau_k"] for row in parsed}, {"3"})
            with open(os.path.join(out, "select_k.txt"), encoding="utf-8") as handle:
                text = handle.read()
            self.assertEqual(text.splitlines()[0], _F6_CAVEAT)
            self.assertNotIn("best K", text)
            png = os.path.join(out, "select_k.png")
            pdf = os.path.join(out, "select_k.pdf")
            with Image.open(png) as image:
                self.assertEqual(image.size, (900, 900))
                self.assertEqual(image.mode, "RGB")
            self.assertGreater(os.path.getsize(pdf), 0)

    def test_parser_defaults_stay_with_select_k(self):
        parser = qbar.build_parser()
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        flag = _cli_flag(parser, "--select-k")
        cut = _cli_flag(parser, "--plateau-fraction")
        self.assertEqual(flag.help, (
            "Also write select_k.tsv, select_k.txt, and plots from the CV "
            "and log-likelihood table. These are heuristics."
        ))
        self.assertEqual(cut.default, 0.05)
        self.assertEqual(cut.help, (
            "Plateau cut for --select-k. 0.05 is an arbitrary qbar default, "
            "not a published constant."
        ))
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertFalse(args.select_k)
        self.assertEqual(args.plateau_fraction, 0.05)
        self.assertEqual(args.id_col, "analysis_IID")
        self.assertEqual(args.group_col, "Dong_Grp")
        zh = qbar.build_parser(language="zh")
        self.assertEqual(
            _cli_flag(zh, "--select-k").help,
            "另写 select_k.tsv、select_k.txt 和图，数据来自 CV 和对数似然表。这些只是启发式。",
        )
        self.assertEqual(
            _cli_flag(zh, "--plateau-fraction").help,
            "--select-k 的平台阈值。0.05 是 qbar 自己定的默认值，不是文献里的常数。",
        )
        help_s = parser.format_help()
        self.assertTrue(all(ord(ch) < 128 for ch in help_s))


def _write_q_rows(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(" ".join("%.6f" % float(value) for value in row) + "\n")


def _sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()


def _k2_pair_by_enumeration(left, right):
    """Pearson on columns, then both permutations. Invented matrices only.

    This does not call the mode finder. The score is the mean of the two
    matched Pearson values, the same reduction as a K=2 assignment.
    """
    from qbar.align import col_pearson
    sim = np.zeros((2, 2), dtype=float)
    for old in range(2):
        for new in range(2):
            sim[old, new] = col_pearson(left[:, old], right[:, new])
    scored = []
    for perm in ([0, 1], [1, 0]):
        total = float(np.mean([sim[0, perm[0]], sim[1, perm[1]]]))
        scored.append((total, list(perm)))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][0], scored[0][1], scored[1][0]


class ReplicateModeTests(unittest.TestCase):
    # Matrices below are invented. They are not a real cohort.

    def _block(self):
        return np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ], dtype=float)

    def _other(self):
        return np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ], dtype=float)

    def test_three_invented_matrices_split_into_modes_2_and_1(self):
        from qbar.modes import modes_for_k
        block = self._block()
        swapped = block[:, ::-1].copy()
        other = self._other()
        path_a = "a.2.Q"
        path_b = "b.2.Q"
        path_c = "c.2.Q"
        sim_ab, perm_ab, second_ab = _k2_pair_by_enumeration(block, swapped)
        sim_ac, _perm_ac, _second_ac = _k2_pair_by_enumeration(block, other)
        sim_bc, _perm_bc, _second_bc = _k2_pair_by_enumeration(swapped, other)
        self.assertGreater(sim_ab, second_ab)
        self.assertEqual(perm_ab, [1, 0])
        self.assertGreater(sim_ab, sim_ac)
        self.assertGreater(sim_ab, sim_bc)
        cut = (max(sim_ac, sim_bc) + sim_ab) / 2.0
        self.assertGreaterEqual(cut, 0.0)
        self.assertLessEqual(cut, 1.0)
        # Pass C first so the sort, not the input order, has to pick A.
        result = modes_for_k(
            [(path_c, other), (path_a, block), (path_b, swapped)],
            "greedy", cut, seed=0,
        )
        self.assertEqual(result["pair_similarity"][path_a][path_b], sim_ab)
        self.assertEqual(result["pair_similarity"][path_a][path_c], sim_ac)
        self.assertEqual(result["pair_similarity"][path_b][path_c], sim_bc)
        self.assertEqual(result["pair_perm"][path_a][path_b], perm_ab)
        self.assertEqual(result["reference"], path_a)
        self.assertEqual(result["n_modes"], 2)
        self.assertEqual([mode["size"] for mode in result["modes"]], [2, 1])
        self.assertEqual(result["modes"][0]["members"], [path_a, path_b])
        self.assertEqual(result["modes"][1]["members"], [path_c])
        self.assertEqual(result["major_mode_id"], 1)
        np.testing.assert_array_equal(result["major_mean_q"], block)
        np.testing.assert_array_equal(result["modes"][1]["mean_q"], other)
        by_path = {row["path"]: row for row in result["rows"]}
        self.assertIsNone(by_path[path_a]["sim_to_k_ref"])
        self.assertIsNone(by_path[path_a]["sim_to_mode_ref"])
        self.assertEqual(by_path[path_b]["sim_to_k_ref"], sim_ab)
        self.assertEqual(by_path[path_b]["perm"], [1, 0])
        self.assertTrue(by_path[path_a]["is_mode_rep"])
        self.assertFalse(by_path[path_b]["is_mode_rep"])
        self.assertTrue(by_path[path_c]["is_mode_rep"])
        self.assertIsNone(by_path[path_c]["sim_to_mode_ref"])

    def test_identical_replicates_have_pair_similarity_one(self):
        from qbar.modes import modes_for_k
        # Invented. These two columns have Pearson exactly 1 with themselves.
        exact = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ], dtype=float)
        path_a = "a.2.Q"
        path_b = "b.2.Q"
        for method in ("greedy", "hungarian", "pong", "jaccard"):
            result = modes_for_k(
                [(path_a, exact), (path_b, exact.copy())], method, 0.5,
            )
            self.assertEqual(result["pair_similarity"][path_a][path_b], 1.0, method)
            self.assertEqual(result["n_modes"], 1)
            self.assertEqual(result["pair_perm"][path_a][path_b], [0, 1])

    def test_same_size_modes_rank_by_mean_similarity_before_path(self):
        # Invented. The lower-similarity pair has the smaller path, so path
        # order alone would name it mode 1. Higher mean similarity wins.
        from qbar.modes import modes_for_k
        high = np.array([
            [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
            [0.0, 1.0], [0.0, 1.0], [0.0, 1.0],
        ], dtype=float)
        low_a = np.array([
            [0.2, 0.8], [0.9, 0.1], [0.1, 0.9],
            [0.8, 0.2], [0.3, 0.7], [0.7, 0.3],
        ], dtype=float)
        low_b = np.array([
            [0.25, 0.75], [0.85, 0.15], [0.15, 0.85],
            [0.75, 0.25], [0.35, 0.65], [0.65, 0.35],
        ], dtype=float)
        mats = {
            "a.2.Q": low_a,
            "b.2.Q": low_b,
            "c.2.Q": high,
            "d.2.Q": high.copy(),
        }
        names = sorted(mats)
        within = {}
        cross = []
        for left, right in (("a.2.Q", "b.2.Q"), ("c.2.Q", "d.2.Q")):
            sim, _perm, _second = _k2_pair_by_enumeration(mats[left], mats[right])
            within[(left, right)] = sim
        for left_i, left in enumerate(names):
            for right in names[left_i + 1:]:
                if {left, right} in ({"a.2.Q", "b.2.Q"}, {"c.2.Q", "d.2.Q"}):
                    continue
                sim, _perm, _second = _k2_pair_by_enumeration(mats[left], mats[right])
                cross.append(sim)
        self.assertGreater(within[("c.2.Q", "d.2.Q")], within[("a.2.Q", "b.2.Q")])
        self.assertGreater(min(within.values()), max(cross))
        cut = (max(cross) + min(within.values())) / 2.0
        result = modes_for_k(list(mats.items()), "greedy", cut)
        self.assertEqual([mode["size"] for mode in result["modes"]], [2, 2])
        self.assertEqual(result["modes"][0]["members"], ["c.2.Q", "d.2.Q"])
        self.assertEqual(result["modes"][1]["members"], ["a.2.Q", "b.2.Q"])
        self.assertGreater(result["modes"][0]["mean_sim"], result["modes"][1]["mean_sim"])

    def test_cut_zero_links_permutations_and_a_high_cut_makes_singletons(self):
        from qbar.modes import REPLICATE_COLUMNS, SUMMARY_COLUMNS, modes_for_k, write_replicate_outputs
        # Invented column permutations. Each hand-enumerated pair similarity is 1,
        # so a cut of 0 links all three into one mode.
        exact = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ], dtype=float)
        swapped = exact[:, ::-1].copy()
        path_a = "a.2.Q"
        path_b = "b.2.Q"
        path_c = "c.2.Q"
        copies = [(path_c, exact.copy()), (path_a, exact), (path_b, swapped)]
        for left, right in (
            (exact, swapped),
            (exact, exact),
            (swapped, exact),
        ):
            sim, _perm, _second = _k2_pair_by_enumeration(left, right)
            self.assertEqual(sim, 1.0)
        linked = modes_for_k(copies, "greedy", 0.0)
        self.assertEqual(linked["n_modes"], 1)
        self.assertEqual(linked["major_mode_size"], 3)
        self.assertEqual(linked["major_mode_mean_sim"], 1.0)
        self.assertEqual(linked["reference"], path_a)
        np.testing.assert_array_equal(linked["major_mean_q"], exact)
        # Different invented patterns. Cut 1 is above every pair similarity.
        odd = [
            ("c.2.Q", np.array([
                [1.0, 0.0], [0.8, 0.2], [0.2, 0.8],
                [0.0, 1.0], [0.6, 0.4], [0.3, 0.7],
            ])),
            ("a.2.Q", np.array([
                [0.0, 1.0], [0.4, 0.6], [1.0, 0.0],
                [0.7, 0.3], [0.1, 0.9], [0.9, 0.1],
            ])),
            ("b.2.Q", np.array([
                [0.2, 0.8], [0.2, 0.8], [0.9, 0.1],
                [0.5, 0.5], [0.0, 1.0], [1.0, 0.0],
            ])),
        ]
        sims = []
        for i in range(3):
            for j in range(i + 1, 3):
                sim, _perm, _second = _k2_pair_by_enumeration(odd[i][1], odd[j][1])
                sims.append(sim)
        self.assertTrue(all(sim < 1.0 for sim in sims))
        alone = modes_for_k(odd, "greedy", 1.0)
        self.assertEqual(alone["n_modes"], 3)
        self.assertEqual([mode["size"] for mode in alone["modes"]], [1, 1, 1])
        self.assertIsNone(alone["major_mode_mean_sim"])
        self.assertEqual(alone["modes"][0]["members"], ["a.2.Q"])
        self.assertEqual(alone["modes"][1]["members"], ["b.2.Q"])
        self.assertEqual(alone["modes"][2]["members"], ["c.2.Q"])
        by_path = {row["path"]: row["mode_id"] for row in alone["rows"]}
        self.assertEqual(by_path, {"a.2.Q": 1, "b.2.Q": 2, "c.2.Q": 3})
        with tempfile.TemporaryDirectory() as td:
            written = write_replicate_outputs(td, {2: alone})
            self.assertIn(os.path.join(td, "replicates_summary.tsv"), written)
            with open(os.path.join(td, "replicates_summary.tsv"), encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(lines[0].split("\t"), list(SUMMARY_COLUMNS))
            self.assertEqual(lines[1].split("\t"), ["2", "3", "3", "1", "1", "NA"])
            with open(os.path.join(td, "replicates_K2.tsv"), encoding="utf-8") as handle:
                body = handle.read().splitlines()
            self.assertEqual(body[0].split("\t"), list(REPLICATE_COLUMNS))
            self.assertIn("NA", body[1])

    def test_zero_sum_mean_row_raises(self):
        from qbar.modes import modes_for_k
        # Invented. The first row is zeros in both replicates, so the mean is zeros.
        zero = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ], dtype=float)
        with self.assertRaises(SystemExit) as caught:
            modes_for_k([("a.2.Q", zero), ("b.2.Q", zero.copy())], "greedy", 0.5)
        self.assertEqual(
            caught.exception.code,
            "Mode 1 at K=2 has a row whose mean sums to 0",
        )
        with self.assertRaises(SystemExit) as caught_zh:
            modes_for_k(
                [("a.2.Q", zero), ("b.2.Q", zero.copy())],
                "greedy", 0.5, language="zh",
            )
        self.assertEqual(
            caught_zh.exception.code,
            "K=2 的模式 1 有一行均值和为 0",
        )

    def test_duplicate_k_without_flag_keeps_the_old_message(self):
        with tempfile.TemporaryDirectory() as td:
            path_a = os.path.join(td, "a.2.Q")
            path_b = os.path.join(td, "b.2.Q")
            ids = os.path.join(td, "ids.txt")
            _write_q_rows(path_a, [[1.0, 0.0], [0.0, 1.0]])
            _write_q_rows(path_b, [[1.0, 0.0], [0.0, 1.0]])
            with open(ids, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("s1\ns2\n")
            out = os.path.join(td, "out")
            with self.assertRaises(SystemExit) as caught:
                qbar.main(["--q", path_a, path_b, "--ids", ids, "--outdir", out])
            self.assertEqual(
                caught.exception.code,
                "K=2 has two Q files: %s and %s" % (path_a, path_b),
            )
            self.assertFalse(os.path.isdir(out))

    def test_replicate_flags_are_required_together(self):
        with tempfile.TemporaryDirectory() as td:
            q_path, ids_path = _tiny_q(td)
            out = os.path.join(td, "out")
            with self.assertRaises(SystemExit) as caught:
                qbar.main(["--q", q_path, "--ids", ids_path, "--outdir", out, "--replicates"])
            self.assertEqual(
                caught.exception.code,
                "--replicates requires --mode-sim-cut. No default cut is shipped because none has been calibrated.",
            )
            with self.assertRaises(SystemExit) as caught_zh:
                qbar.main([
                    "--q", q_path, "--ids", ids_path, "--outdir", out,
                    "--replicates", "--language", "zh",
                ])
            self.assertEqual(
                caught_zh.exception.code,
                "--replicates 需要 --mode-sim-cut。尚未校准，所以不提供默认阈值。",
            )
            with self.assertRaises(SystemExit) as caught_cut:
                qbar.main([
                    "--q", q_path, "--ids", ids_path, "--outdir", out,
                    "--mode-sim-cut", "0.4",
                ])
            self.assertEqual(caught_cut.exception.code, "--mode-sim-cut requires --replicates")
            with self.assertRaises(SystemExit) as caught_cut_zh:
                qbar.main([
                    "--q", q_path, "--ids", ids_path, "--outdir", out,
                    "--mode-sim-cut", "0.4", "--language", "zh",
                ])
            self.assertEqual(caught_cut_zh.exception.code, "--mode-sim-cut 需要 --replicates")
            with self.assertRaises(SystemExit) as caught_hi:
                qbar.main([
                    "--q", q_path, "--ids", ids_path, "--outdir", out,
                    "--replicates", "--mode-sim-cut", "1.5",
                ])
            self.assertEqual(
                caught_hi.exception.code,
                "--mode-sim-cut must be between 0 and 1, got 1.5",
            )
            with self.assertRaises(SystemExit) as caught_lo:
                qbar.main([
                    "--q", q_path, "--ids", ids_path, "--outdir", out,
                    "--replicates", "--mode-sim-cut", "-0.1",
                ])
            self.assertIn("-0.1", str(caught_lo.exception.code))

    def test_parser_help_and_default_columns(self):
        parser = qbar.build_parser()
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        self.assertEqual(
            _cli_flag(parser, "--replicates").help,
            "Accept several Q files at one K, group them into modes, and align the major-mode mean across K. Off by default.",
        )
        self.assertEqual(
            _cli_flag(parser, "--mode-sim-cut").help,
            "Similarity at or above which two replicates are linked into one mode. Required with --replicates. Not calibrated.",
        )
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertFalse(args.replicates)
        self.assertIsNone(args.mode_sim_cut)
        self.assertEqual(args.id_col, "analysis_IID")
        self.assertEqual(args.group_col, "Dong_Grp")
        zh = qbar.build_parser(language="zh")
        self.assertEqual(
            _cli_flag(zh, "--replicates").help,
            "同一个 K 接受多份 Q，分成模式，用主模式的均值做跨 K 对齐。默认关闭。",
        )
        self.assertEqual(
            _cli_flag(zh, "--mode-sim-cut").help,
            "两份重复的相似度达到或超过这个值就归入同一模式。使用 --replicates 时必填。未校准。",
        )
        from qbar.messages import text
        for key in (
            "help_replicates", "help_mode_sim_cut", "replicates_requires_cut",
            "mode_sim_cut_requires", "mode_sim_cut_range", "mode_mean_zero_row",
            "replicate_needs_scipy", "replicate_method", "replicate_jaccard_set",
            "replicate_shape", "replicate_empty",
        ):
            english = text(key, "en", mode=1, k=2, cut=0.2, methods="greedy", method="nope",
                           choices="dominant", kind="nope", path="p")
            self.assertTrue(all(ord(ch) < 128 for ch in english), english)

    def test_default_group_columns_still_read(self):
        # Invented Q. The groups header uses the historical default names.
        with tempfile.TemporaryDirectory() as td:
            q_path = os.path.join(td, "t.2.Q")
            ids_path = os.path.join(td, "ids.txt")
            groups = os.path.join(td, "groups.tsv")
            _write_q_rows(q_path, [[1.0, 0.0], [0.0, 1.0]])
            with open(ids_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("s1\ns2\n")
            with open(groups, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("analysis_IID\tDong_Grp\ns1\tA\ns2\tB\n")
            out = os.path.join(td, "out")
            qbar.main([
                "--q", q_path, "--ids", ids_path, "--groups", groups,
                "--outdir", out, "--replicates", "--mode-sim-cut", "0.5",
            ])
            with open(os.path.join(out, "order.tsv"), encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("s1\tA", text)
            self.assertIn("s2\tB", text)
            self.assertFalse(os.path.exists(os.path.join(out, "replicates_summary.tsv")))

    def test_one_file_per_k_matches_the_run_without_the_flag(self):
        # Invented Q. hashlib locks the existing outputs. PDF time is frozen
        # so the check is the bytes, not the clock.
        import time
        from PIL import PdfImagePlugin
        from unittest.mock import patch
        fixed = time.struct_time((2020, 1, 2, 3, 4, 5, 3, 2, 0))
        with tempfile.TemporaryDirectory() as td:
            k2 = os.path.join(td, "sim.2.Q")
            k3 = os.path.join(td, "sim.3.Q")
            ids = os.path.join(td, "ids.txt")
            _write_q_rows(k2, [[1.0, 0.0], [0.0, 1.0]])
            _write_q_rows(k3, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
            with open(ids, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("s1\ns2\n")
            plain = os.path.join(td, "plain")
            flagged = os.path.join(td, "flagged")
            with patch.object(PdfImagePlugin.time, "gmtime", return_value=fixed):
                qbar.main(["--q", k2, k3, "--ids", ids, "--outdir", plain])
                qbar.main([
                    "--q", k2, k3, "--ids", ids, "--outdir", flagged,
                    "--replicates", "--mode-sim-cut", "0.5",
                ])
            names = [
                "order.tsv", "blocks.tsv", "align.tsv",
                "perm_K2.tsv", "perm_K3.tsv",
                "bar_K2.png", "bar_K2.pdf", "bar_K3.png", "bar_K3.pdf",
                "panel.png", "panel.pdf",
            ]
            for name in names:
                self.assertEqual(
                    _sha256(os.path.join(plain, name)),
                    _sha256(os.path.join(flagged, name)),
                    name,
                )
            flagged_names = set(os.listdir(flagged))
            self.assertFalse(any(name.startswith("replicates_") for name in flagged_names))
            self.assertFalse(any(name.startswith("mode_mean_") for name in flagged_names))

    def test_cli_writes_minor_modes_and_aligns_the_major_mean(self):
        # Invented matrices. The major-mode mean equals the block, so a run
        # of that one file matches the replicate run on the existing outputs.
        import time
        from PIL import PdfImagePlugin
        from qbar.modes import REPLICATE_COLUMNS, SUMMARY_COLUMNS
        from unittest.mock import patch
        fixed = time.struct_time((2020, 1, 2, 3, 4, 5, 3, 2, 0))
        block = self._block()
        swapped = block[:, ::-1]
        other = self._other()
        sim_ab, _perm, _second = _k2_pair_by_enumeration(block, swapped)
        sim_ac, _perm_ac, _second_ac = _k2_pair_by_enumeration(block, other)
        sim_bc, _perm_bc, _second_bc = _k2_pair_by_enumeration(swapped, other)
        cut = (max(sim_ac, sim_bc) + sim_ab) / 2.0
        with tempfile.TemporaryDirectory() as td:
            path_a = os.path.join(td, "a.2.Q")
            path_b = os.path.join(td, "b.2.Q")
            path_c = os.path.join(td, "c.2.Q")
            path_k3 = os.path.join(td, "sim.3.Q")
            ids = os.path.join(td, "ids.txt")
            _write_q_rows(path_a, block)
            _write_q_rows(path_b, swapped)
            _write_q_rows(path_c, other)
            _write_q_rows(path_k3, np.column_stack([block, np.zeros(6)]))
            with open(ids, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("s1\ns2\ns3\ns4\ns5\ns6\n")
            rep = os.path.join(td, "rep")
            solo = os.path.join(td, "solo")
            with patch.object(PdfImagePlugin.time, "gmtime", return_value=fixed):
                qbar.main([
                    "--q", path_c, path_a, path_b, path_k3, "--ids", ids,
                    "--outdir", rep, "--replicates", "--mode-sim-cut", str(cut),
                ])
                qbar.main(["--q", path_a, path_k3, "--ids", ids, "--outdir", solo])
            names = [
                "order.tsv", "blocks.tsv", "align.tsv",
                "perm_K2.tsv", "perm_K3.tsv",
                "bar_K2.png", "bar_K2.pdf", "bar_K3.png", "bar_K3.pdf",
                "panel.png", "panel.pdf",
            ]
            for name in names:
                self.assertEqual(
                    _sha256(os.path.join(rep, name)),
                    _sha256(os.path.join(solo, name)),
                    name,
                )
            with open(os.path.join(rep, "replicates_K2.tsv"), encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(lines[0].split("\t"), list(REPLICATE_COLUMNS))
            rows = [dict(zip(REPLICATE_COLUMNS, line.split("\t"))) for line in lines[1:]]
            self.assertEqual([row["replicate_file"] for row in rows], [path_a, path_b, path_c])
            by_file = {row["replicate_file"]: row for row in rows}
            self.assertEqual(by_file[path_a]["mode_id"], "1")
            self.assertEqual(by_file[path_b]["mode_id"], "1")
            self.assertEqual(by_file[path_c]["mode_id"], "2")
            self.assertEqual(by_file[path_a]["is_mode_rep"], "yes")
            self.assertEqual(by_file[path_b]["is_mode_rep"], "no")
            self.assertEqual(by_file[path_c]["is_mode_rep"], "yes")
            self.assertEqual(by_file[path_a]["sim_to_k_ref"], "NA")
            self.assertEqual(by_file[path_a]["sim_to_mode_ref"], "NA")
            self.assertEqual(by_file[path_b]["sim_to_k_ref"], "1.000000")
            self.assertEqual(by_file[path_b]["perm"], "2,1")
            self.assertEqual(by_file[path_c]["sim_to_mode_ref"], "NA")
            self.assertNotEqual(by_file[path_c]["sim_to_k_ref"], "NA")
            self.assertNotIn("1.000000", by_file[path_a]["sim_to_k_ref"])
            with open(os.path.join(rep, "replicates_summary.tsv"), encoding="utf-8") as handle:
                summary = handle.read().splitlines()
            self.assertEqual(summary[0].split("\t"), list(SUMMARY_COLUMNS))
            self.assertEqual(summary[1].split("\t"), ["2", "3", "2", "1", "2", "1.000000"])
            self.assertFalse(os.path.exists(os.path.join(rep, "replicates_K3.tsv")))
            major = np.loadtxt(os.path.join(rep, "mode_mean_K2_mode1.Q"))
            minor = np.loadtxt(os.path.join(rep, "mode_mean_K2_mode2.Q"))
            np.testing.assert_array_equal(major, block)
            np.testing.assert_array_equal(minor, other)
            self.assertTrue(os.path.isfile(os.path.join(rep, "mode_mean_K2_mode2.Q")))

    def test_provenance_lists_every_replicate_file(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            path_a = os.path.join(td, "a.2.Q")
            path_b = os.path.join(td, "b.2.Q")
            ids = os.path.join(td, "ids.txt")
            _write_q_rows(path_a, [[1.0, 0.0], [0.0, 1.0]])
            _write_q_rows(path_b, [[0.0, 1.0], [1.0, 0.0]])
            with open(ids, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("s1\ns2\n")
            out = os.path.join(td, "out")
            qbar.main([
                "--q", path_a, path_b, "--ids", ids, "--outdir", out,
                "--replicates", "--mode-sim-cut", "0.5", "--provenance",
            ])
            with open(os.path.join(out, "run.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
            got = [item["path"] for item in payload["inputs"]]
            self.assertIn(path_a, got)
            self.assertIn(path_b, got)


def _independent_column_gprime(a, b):
    """Column G' from the definition, not from qbar.column_gprime."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n_rows = diff.shape[0]
    dist = np.sqrt(np.sum(diff * diff))
    return float(1.0 - dist / np.sqrt(2.0 * n_rows))


def _independent_matrix_gprime(left, right):
    """Matrix G' = 1 - ||left - right||_F / sqrt(2C)."""
    diff = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    n_rows = diff.shape[0]
    dist = np.sqrt(np.sum(diff * diff))
    return float(1.0 - dist / np.sqrt(2.0 * n_rows))


def _lex_smallest_gprime_perm(q_prev, q_new, mask):
    """Every permutation. Keep the lex-smallest maximiser of matrix G'."""
    import itertools
    q = np.asarray(q_prev, dtype=float)[mask]
    p = np.asarray(q_new, dtype=float)[mask]
    qhat = np.concatenate([q, np.zeros((q.shape[0], 1), dtype=float)], axis=1)
    best_g = None
    best = None
    for perm in itertools.permutations(range(p.shape[1])):
        g = _independent_matrix_gprime(qhat, p[:, list(perm)])
        if best_g is None or g > best_g:
            best_g = g
            best = perm
    return list(best)


class ClumppFullTests(unittest.TestCase):
    def test_lex_smallest_maximiser_on_invented_matrices(self):
        # Invented matrices. The expected perm is enumerated here.
        rng = np.random.default_rng(20261023)
        cases = []
        for k1, n_rows in ((2, 5), (3, 6), (4, 7)):
            for _draw in range(3):
                q = rng.random((n_rows, k1 - 1))
                p = rng.random((n_rows, k1))
                mask = np.ones(n_rows, dtype=bool)
                if n_rows > 3 and int(rng.integers(0, 2)) == 1:
                    mask[int(rng.integers(0, n_rows))] = False
                cases.append((q, p, mask))
        # Invented tie: the two P columns are the same vector, so both
        # permutations share one G'. The lex-smallest perm is [0, 1].
        q_tie = np.array([[1.0], [0.0], [0.4]])
        p_tie = np.array([[1.0, 1.0], [0.0, 0.0], [0.4, 0.4]])
        cases.append((q_tie, p_tie, np.ones(3, dtype=bool)))
        for q, p, mask in cases:
            expect = _lex_smallest_gprime_perm(q, p, mask)
            got, scores = qbar.match_next(q, p, mask, "clumpp-full")
            self.assertEqual(got, expect)
            self.assertEqual(sorted(got), list(range(p.shape[1])))
            self.assertIsNone(scores[-1])
            q_m = np.asarray(q, dtype=float)[mask]
            p_m = np.asarray(p, dtype=float)[mask]
            qhat = np.concatenate([q_m, np.zeros((q_m.shape[0], 1))], axis=1)
            for c in range(q.shape[1]):
                self.assertAlmostEqual(
                    scores[c],
                    _independent_column_gprime(qhat[:, c], p_m[:, got[c]]),
                )

    def test_planted_column_swap_is_recovered(self):
        # Invented block. Raw P columns are old C1, a small extra column, old C2.
        n = 12
        q = np.zeros((n, 2))
        q[:6, 0] = 1.0
        q[6:, 1] = 1.0
        p = np.zeros((n, 3))
        p[:6, 2] = 1.0
        p[6:, 0] = 1.0
        p[:, 1] = 0.05
        mask = np.ones(n, dtype=bool)
        expect = _lex_smallest_gprime_perm(q, p, mask)
        self.assertEqual(expect, [2, 0, 1])
        got, _scores = qbar.match_next(q, p, mask, "clumpp-full")
        self.assertEqual(got, [2, 0, 1])

    def test_k_plus_one_above_8_refuses_and_8_runs(self):
        english = (
            "--align-method clumpp-full searches every permutation and stops "
            "when K+1 > 8 (here K+1 = 9). Use clumpp-largek or clumppling-ilp."
        )
        chinese = (
            "--align-method clumpp-full 会枚举所有排列，K+1 > 8 时停止"
            "（这里 K+1 = 9）。请用 clumpp-largek 或 clumppling-ilp。"
        )
        q8 = np.zeros((2, 8))
        q8[:, 0] = 1.0
        p9 = np.zeros((2, 9))
        p9[:, 0] = 1.0
        mask = np.ones(2, dtype=bool)
        with self.assertRaises(SystemExit) as caught:
            qbar.match_next(q8, p9, mask, "clumpp-full")
        self.assertEqual(caught.exception.code, english)
        with self.assertRaises(SystemExit) as caught_zh:
            qbar.match_next(q8, p9, mask, "clumpp-full", language="zh")
        self.assertEqual(caught_zh.exception.code, chinese)
        groups = ["A", "A"]
        with self.assertRaises(SystemExit) as caught_align:
            qbar.align_qs(
                {8: q8, 9: p9}, groups, "", "all", [], 0.75, True,
                "clumpp-full", language="zh",
            )
        self.assertEqual(caught_align.exception.code, chinese)
        # K+1 = 8 is the last size that still searches. Invented, two rows.
        q7 = np.zeros((2, 7))
        q7[:, 0] = 1.0
        p8 = np.zeros((2, 8))
        p8[:, 3] = 1.0
        got, scores = qbar.match_next(q7, p8, mask, "clumpp-full")
        self.assertEqual(got, _lex_smallest_gprime_perm(q7, p8, mask))
        self.assertEqual(len(got), 8)
        self.assertIsNone(scores[-1])

    def test_core_mask_changes_the_perm_and_score_uses_c(self):
        # Invented. Person 2 fails qmax at K=2, so core drops that row.
        # Dropping it changes the maximiser. Numbers do not sum to 1.
        q = np.array([[0.8], [0.8], [0.9]])
        p = np.array([
            [0.8, 0.75],
            [0.8, 0.75],
            [0.1, 0.7],
        ])
        full = np.ones(3, dtype=bool)
        drop = np.array([True, True, False])
        perm_full, _scores_full = qbar.match_next(q, p, full, "clumpp-full")
        perm_drop, scores_drop = qbar.match_next(q, p, drop, "clumpp-full")
        self.assertEqual(perm_full, _lex_smallest_gprime_perm(q, p, full))
        self.assertEqual(perm_drop, _lex_smallest_gprime_perm(q, p, drop))
        self.assertNotEqual(perm_full, perm_drop)
        dist = np.sqrt(np.sum((q[drop, 0] - p[drop, perm_drop[0]]) ** 2))
        expect = float(1.0 - dist / np.sqrt(2.0 * 2))
        self.assertAlmostEqual(scores_drop[0], expect)
        groups = ["A", "A", "A"]
        _a_all, perm_all, meta_all = qbar.align_qs(
            {1: q, 2: p}, groups, "", "all", ["A"], 0.75, True, "clumpp-full",
        )
        _a_core, perm_core, meta_core = qbar.align_qs(
            {1: q, 2: p}, groups, "", "core", ["A"], 0.75, True, "clumpp-full",
        )
        self.assertEqual(meta_all[2]["n_mask"], 3)
        self.assertEqual(meta_core[2]["n_mask"], 2)
        self.assertEqual(perm_all[2], perm_full)
        self.assertEqual(perm_core[2], perm_drop)
        self.assertNotEqual(perm_all[2], perm_core[2])

    def test_no_pearson_warning_and_report_low_is_na(self):
        q2, q3, _mask = AlignTests()._greedy_vs_hungarian_case()
        groups = ["A"] * q2.shape[0]
        import io
        from contextlib import redirect_stderr
        err_g = io.StringIO()
        with redirect_stderr(err_g):
            qbar.align_qs({2: q2, 3: q3}, groups, "", "all", [], 0.75, True, "greedy")
        self.assertIn("Pearson < 0.5", err_g.getvalue())
        err_c = io.StringIO()
        with redirect_stderr(err_c):
            aligned, perm, meta = qbar.align_qs(
                {2: q2, 3: q3}, groups, "", "all", [], 0.75, True, "clumpp-full",
            )
        self.assertNotIn("Pearson", err_c.getvalue())
        rows, cut = qbar.align_report_rows(aligned, meta, groups, "clumpp-full", perm)
        self.assertIsNone(cut)
        self.assertEqual(qbar.REPORT_LOW, {
            "greedy": 0.5, "hungarian": 0.5, "pong": 0.8, "jaccard": 0.5,
        })
        self.assertTrue(all(row["low_confidence"] == "NA" for row in rows))
        rows_low, cut_low = qbar.align_report_rows(
            aligned, meta, groups, "clumpp-full", perm, low=0.2,
        )
        self.assertEqual(cut_low, 0.2)
        self.assertIn(rows_low[0]["low_confidence"], ("yes", "no"))

    def test_align_tsv_header_is_gprime(self):
        q = np.array([[1.0, 0.0], [0.0, 1.0], [0.2, 0.8]])
        p = np.array([[0.0, 1.0, 0.1], [1.0, 0.0, 0.1], [0.7, 0.2, 0.1]])
        with tempfile.TemporaryDirectory() as tmp:
            for k, matrix in ((2, q), (3, p)):
                np.savetxt(os.path.join(tmp, "t.%d.Q" % k), matrix, fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w") as handle:
                handle.write("a\nb\nc\n")
            out = os.path.join(tmp, "o")
            qbar.main([
                "--q", os.path.join(tmp, "t.2.Q"), os.path.join(tmp, "t.3.Q"),
                "--ids", ids, "--align-method", "clumpp-full", "--outdir", out,
            ])
            with open(os.path.join(out, "align.tsv")) as handle:
                lines = handle.read().splitlines()
        self.assertEqual(lines[0], "K_to\tn_mask\tgprime")
        mask = np.ones(3, dtype=bool)
        _perm, scores = qbar.match_next(q, p, mask, "clumpp-full")
        shown = " ".join("%.3f" % value for value in scores[:-1])
        self.assertEqual(lines[1], "3\t3\t" + shown)

    def test_help_has_one_sentence_and_replicate_pairs_use_pearson(self):
        en = _cli_flag(qbar.build_parser(), "--align-method").help or ""
        self.assertIn(
            "clumpp-full pads the previous Q with one zero column and searches "
            "every permutation of the next Q to maximize G', keeping the "
            "lexicographically smallest permutation on a tie, and stops when "
            "K+1 is above 8.",
            en,
        )
        self.assertTrue(all(ord(ch) < 128 for ch in en))
        zh = _cli_flag(qbar.build_parser(language="zh"), "--align-method").help or ""
        self.assertIn("clumpp-full 在上一份 Q 右侧补一列 0", zh)
        self.assertIn("字典序最小", zh)
        from qbar.modes import modes_for_k
        # Invented same-K pair. The expected mean is the better Pearson assignment.
        left = np.array([
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ])
        right = np.array([
            [0.15, 0.85],
            [0.25, 0.75],
            [0.7, 0.3],
            [0.95, 0.05],
        ])

        def col_r(a, b):
            if np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
                return 0.0
            a = a - a.mean()
            b = b - b.mean()
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

        sim = np.array([
            [col_r(left[:, c], right[:, j]) for j in range(2)]
            for c in range(2)
        ])
        expect = max(
            (sim[0, 0] + sim[1, 1]) / 2.0,
            (sim[0, 1] + sim[1, 0]) / 2.0,
        )
        got = modes_for_k([("a.2.Q", left), ("b.2.Q", right)], "clumpp-full", 0.0)
        greedy = modes_for_k([("a.2.Q", left), ("b.2.Q", right)], "greedy", 0.0)
        self.assertAlmostEqual(got["pair_similarity"]["a.2.Q"]["b.2.Q"], expect)
        self.assertAlmostEqual(
            got["pair_similarity"]["a.2.Q"]["b.2.Q"],
            greedy["pair_similarity"]["a.2.Q"]["b.2.Q"],
        )


class ClumppGreedyTests(unittest.TestCase):
    def test_same_perm_as_clumpp_full_on_random_pairs(self):
        # Invented pairs. numpy Generator seed is fixed.
        from qbar.align import match_next_clumpp_greedy
        rng = np.random.default_rng(20261023)
        for k1 in (2, 3, 4):
            for _draw in range(4):
                n_rows = 8
                q = rng.random((n_rows, k1 - 1))
                p = rng.random((n_rows, k1))
                mask = np.ones(n_rows, dtype=bool)
                if int(rng.integers(0, 2)) == 1:
                    mask[int(rng.integers(0, n_rows))] = False
                expect = _lex_smallest_gprime_perm(q, p, mask)
                full, full_scores = qbar.match_next(q, p, mask, "clumpp-full")
                got, got_scores = qbar.match_next(q, p, mask, "clumpp-greedy")
                ignored, ignored_scores = match_next_clumpp_greedy(
                    q, p, mask, seed=11, repeats=5,
                )
                self.assertEqual(got, expect)
                self.assertEqual(ignored, expect)
                self.assertEqual(full, expect)
                self.assertEqual(len(got_scores), len(full_scores))
                for left, right in zip(got_scores, full_scores):
                    if left is None:
                        self.assertIsNone(right)
                    else:
                        self.assertAlmostEqual(left, right)
                for left, right in zip(ignored_scores, full_scores):
                    if left is None:
                        self.assertIsNone(right)
                    else:
                        self.assertAlmostEqual(left, right)

    def test_refuses_with_its_own_name(self):
        q = np.zeros((2, 8))
        p = np.zeros((2, 9))
        mask = np.ones(2, dtype=bool)
        with self.assertRaises(SystemExit) as caught:
            qbar.match_next(q, p, mask, "clumpp-greedy")
        self.assertEqual(
            caught.exception.code,
            "--align-method clumpp-greedy searches every permutation and stops "
            "when K+1 > 8 (here K+1 = 9). Use clumpp-largek or clumppling-ilp.",
        )

    def test_help_states_the_two_run_agreement(self):
        sentence = (
            "clumpp-greedy returns the same permutation as clumpp-full on one "
            "K to K+1 pair; the published Greedy differs only with more than "
            "two runs at one K."
        )
        en = _cli_flag(qbar.build_parser(), "--align-method").help or ""
        self.assertIn(sentence, en)
        self.assertTrue(all(ord(ch) < 128 for ch in en))
        zh = _cli_flag(qbar.build_parser(language="zh"), "--align-method").help or ""
        self.assertIn("clumpp-greedy 在单个 K 到 K+1 的一对矩阵上与 clumpp-full 返回同一排列", zh)
        self.assertEqual(qbar.build_parser().parse_args(["--q", "x.Q", "--outdir", "o"]).align_method, "greedy")

    def test_known_block_and_tie_match_the_documented_search(self):
        # Invented block. Q columns are [1, 1, 0] and [0, 0, 1].
        # P raw columns are that second column, a zero column, then the first.
        # The documented search pads Q with zeros and keeps the lex-smallest
        # perm of maximum G'. That perm is [2, 0, 1], and the zero column is last.
        from qbar.align import match_next_clumpp_greedy
        q = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ])
        p = np.array([
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ])
        mask = np.ones(3, dtype=bool)
        expect = [2, 0, 1]
        self.assertEqual(_lex_smallest_gprime_perm(q, p, mask), expect)
        got, scores = qbar.match_next(q, p, mask, "clumpp-greedy")
        again, _again_scores = match_next_clumpp_greedy(q, p, mask, seed=3, repeats=4)
        self.assertEqual(got, expect)
        self.assertEqual(again, expect)
        self.assertEqual(got[-1], 1)
        self.assertIsNone(scores[-1])
        # Invented tie. The two P columns are the same, so both perms share G'.
        # The documented tie keeps the lexicographically smallest perm.
        q_tie = np.array([[1.0], [0.0], [0.4]])
        p_tie = np.array([[1.0, 1.0], [0.0, 0.0], [0.4, 0.4]])
        mask_tie = np.ones(3, dtype=bool)
        self.assertEqual(_lex_smallest_gprime_perm(q_tie, p_tie, mask_tie), [0, 1])
        tied, _tied_scores = qbar.match_next(q_tie, p_tie, mask_tie, "clumpp-greedy")
        self.assertEqual(tied, [0, 1])


def _independent_largek_perm(q_prev, q_new, mask):
    """Replay the column-pair locks. Ties: smaller b, then smaller a."""
    q = np.asarray(q_prev, dtype=float)[mask]
    p = np.asarray(q_new, dtype=float)[mask]
    qhat = np.concatenate([q, np.zeros((q.shape[0], 1), dtype=float)], axis=1)
    k1 = p.shape[1]
    score = np.empty((k1, k1), dtype=float)
    for a in range(k1):
        for b in range(k1):
            score[a, b] = _independent_column_gprime(qhat[:, a], p[:, b])
    remaining_a = set(range(k1))
    remaining_b = set(range(k1))
    locked = {}
    saw_tie = False
    while remaining_a:
        best_score = None
        best_key = None
        best_pair = None
        n_at_best = 0
        for a in remaining_a:
            for b in remaining_b:
                value = float(score[a, b])
                key = (value, -int(b), -int(a))
                if best_score is None or value > best_score:
                    best_score = value
                    n_at_best = 1
                    best_key = key
                    best_pair = (a, b)
                elif value == best_score:
                    n_at_best += 1
                    if key > best_key:
                        best_key = key
                        best_pair = (a, b)
        if n_at_best > 1:
            saw_tie = True
        a, b = best_pair
        locked[a] = int(b)
        remaining_a.remove(a)
        remaining_b.remove(b)
    return [locked[a] for a in range(k1)], saw_tie


class ClumppLargekTests(unittest.TestCase):
    def test_replay_includes_ties(self):
        # Invented. Old columns 0 and 1 are the same vector, so several
        # column pairs share G' = 1. Smaller b, then smaller a, locks
        # (0, 0) first and the perm is [0, 1, 2].
        q = np.array([[1.0, 1.0], [0.0, 0.0]])
        p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        mask = np.ones(2, dtype=bool)
        expect, saw_tie = _independent_largek_perm(q, p, mask)
        self.assertTrue(saw_tie)
        self.assertEqual(expect, [0, 1, 2])
        got, scores = qbar.match_next(q, p, mask, "clumpp-largek")
        self.assertEqual(got, expect)
        self.assertIsNone(scores[-1])
        qhat = np.concatenate([q, np.zeros((2, 1))], axis=1)
        for c in range(2):
            self.assertAlmostEqual(
                scores[c],
                _independent_column_gprime(qhat[:, c], p[:, got[c]]),
            )

    def test_replay_on_random_pairs_and_a_full_search_disagreement(self):
        rng = np.random.default_rng(20261023)
        # First draw at K+1 = 3. largek and clumpp-full disagree here.
        q_diff = rng.random((6, 2))
        p_diff = rng.random((6, 3))
        mask6 = np.ones(6, dtype=bool)
        large, _scores = qbar.match_next(q_diff, p_diff, mask6, "clumpp-largek")
        full, _full_scores = qbar.match_next(q_diff, p_diff, mask6, "clumpp-full")
        replay, _tie = _independent_largek_perm(q_diff, p_diff, mask6)
        self.assertEqual(large, replay)
        self.assertEqual(large, [0, 2, 1])
        self.assertEqual(full, [0, 1, 2])
        self.assertNotEqual(large, full)
        for k1 in (2, 3, 4):
            for _draw in range(3):
                n_rows = 7
                q = rng.random((n_rows, k1 - 1))
                p = rng.random((n_rows, k1))
                mask = np.ones(n_rows, dtype=bool)
                got, _scores = qbar.match_next(q, p, mask, "clumpp-largek")
                expect, _saw = _independent_largek_perm(q, p, mask)
                self.assertEqual(got, expect)
                self.assertEqual(sorted(got), list(range(k1)))

    def test_k_plus_one_9_does_not_refuse(self):
        q = np.zeros((3, 8))
        q[:, 0] = 1.0
        p = np.zeros((3, 9))
        p[:, 4] = 1.0
        mask = np.ones(3, dtype=bool)
        with self.assertRaises(SystemExit):
            qbar.match_next(q, p, mask, "clumpp-full")
        got, _scores = qbar.match_next(q, p, mask, "clumpp-largek")
        expect, _saw = _independent_largek_perm(q, p, mask)
        self.assertEqual(got, expect)
        self.assertEqual(len(got), 9)

    def test_help_describes_the_lock_rule(self):
        sentence = (
            "clumpp-largek pads the previous Q with one zero column and "
            "repeatedly locks the highest remaining column pair by column G', "
            "breaking ties by the smaller new-column index and then the "
            "smaller old-column index."
        )
        en = _cli_flag(qbar.build_parser(), "--align-method").help or ""
        self.assertIn(sentence, en)
        self.assertTrue(all(ord(ch) < 128 for ch in en))
        zh = _cli_flag(qbar.build_parser(language="zh"), "--align-method").help or ""
        self.assertIn("clumpp-largek 同样补一列 0", zh)


def _independent_clumppling_cost(q, p):
    """Paper C_ij on already masked matrices. i is a column of P."""
    q = np.asarray(q, dtype=float)
    p = np.asarray(p, dtype=float)
    n_rows = q.shape[0]
    k_old = q.shape[1]
    k_new = p.shape[1]
    cost = np.empty((k_new, k_old), dtype=float)
    for i in range(k_new):
        for j in range(k_old):
            diff = p[:, i] - q[:, j]
            cost[i, j] = float(np.dot(diff, diff)) / (2.0 * float(n_rows))
    return cost


def _independent_min_surjection_cost(cost):
    """Minimum paper cost over surjections from K+1 columns onto K labels."""
    import itertools
    k_new, k_old = cost.shape
    best = None
    for assign in itertools.product(range(k_old), repeat=k_new):
        if len(set(assign)) != k_old:
            continue
        total = 0.0
        for i, j in enumerate(assign):
            total += float(cost[i, j])
        if best is None or total < best:
            best = total
    return best


class ClumpplingIlpTests(unittest.TestCase):
    def test_milp_cost_matches_every_surjection(self):
        from qbar.align import clumppling_ilp_objective
        rng = np.random.default_rng(20261023)
        for k_old in (1, 2, 3, 4):
            q = rng.random((6, k_old))
            p = rng.random((6, k_old + 1))
            mask = np.ones(6, dtype=bool)
            if k_old == 3:
                mask[0] = False
            got = clumppling_ilp_objective(q, p, mask)
            expect = _independent_min_surjection_cost(
                _independent_clumppling_cost(q[mask], p[mask]),
            )
            self.assertAlmostEqual(got, expect, places=8)
            perm, scores = qbar.match_next(q, p, mask, "clumppling-ilp")
            self.assertEqual(sorted(perm), list(range(k_old + 1)))
            self.assertIsNone(scores[-1])
            q_m = q[mask]
            p_m = p[mask]
            for col in range(k_old):
                self.assertAlmostEqual(
                    scores[col],
                    _independent_column_gprime(q_m[:, col], p_m[:, perm[col]]),
                )

    def test_conversion_keeps_the_cheaper_child(self):
        from qbar.align import clumppling_perm_from_w
        # j=0 receives i=0 and i=2. i=0 is cheaper, so it stays and i=2 is last.
        cost = np.array([
            [0.2, 0.9],
            [0.5, 0.1],
            [0.4, 0.3],
        ])
        w = np.array([
            [1, 0],
            [0, 1],
            [1, 0],
        ])
        self.assertEqual(clumppling_perm_from_w(cost, w), [0, 1, 2])
        # The same column, but i=2 is cheaper, so i=2 stays and i=0 is last.
        cost_flip = np.array([
            [0.5, 0.9],
            [0.4, 0.1],
            [0.1, 0.3],
        ])
        self.assertEqual(clumppling_perm_from_w(cost_flip, w), [2, 1, 0])
        # Equal costs: the smaller i stays.
        cost_tie = np.array([
            [0.4, 0.9],
            [0.2, 0.1],
            [0.4, 0.3],
        ])
        self.assertEqual(clumppling_perm_from_w(cost_tie, w), [0, 1, 2])

    def test_status_2_refuses(self):
        from unittest.mock import patch

        class _Result:
            status = 2
            message = "problem is infeasible"
            x = None
            fun = None

        q = np.array([[0.2], [0.8]])
        p = np.array([[0.2, 0.1], [0.8, 0.7]])
        mask = np.ones(2, dtype=bool)
        with patch("scipy.optimize.milp", return_value=_Result()):
            with self.assertRaises(SystemExit) as ctx:
                qbar.match_next(q, p, mask, "clumppling-ilp")
        self.assertEqual(
            str(ctx.exception),
            "clumppling-ilp did not reach an optimal solution "
            "(status 2: problem is infeasible)",
        )
        with patch("scipy.optimize.milp", return_value=_Result()):
            with self.assertRaises(SystemExit) as ctx_zh:
                qbar.match_next(q, p, mask, "clumppling-ilp", language="zh")
        self.assertEqual(
            str(ctx_zh.exception),
            "clumppling-ilp 没有得到最优解（status 2：problem is infeasible）",
        )

    def test_status_0_malformed_assignment_names_the_method(self):
        from unittest.mock import patch

        class _Result:
            def __init__(self, values):
                self.status = 0
                self.message = "optimal"
                self.x = np.asarray(values, dtype=float)
                self.fun = 0.0

        # K+1 = 2, K = 1. Both variables are 0, so column 0 has no ones.
        q = np.array([[0.2], [0.8]])
        p = np.array([[0.2, 0.1], [0.8, 0.7]])
        mask = np.ones(2, dtype=bool)
        column_en = (
            "clumppling-ilp returned a malformed assignment: "
            "column 0 has 0 ones, not 1 or 2."
        )
        column_zh = "clumppling-ilp 返回的分配不完整：第 0 列有 0 个 1，不是 1 或 2。"
        with patch("scipy.optimize.milp", return_value=_Result([0.0, 0.0])):
            with self.assertRaises(SystemExit) as ctx:
                qbar.match_next(q, p, mask, "clumppling-ilp")
        self.assertEqual(ctx.exception.code, column_en)
        with patch("scipy.optimize.milp", return_value=_Result([0.0, 0.0])):
            with self.assertRaises(SystemExit) as ctx_zh:
                qbar.match_next(q, p, mask, "clumppling-ilp", language="zh")
        self.assertEqual(ctx_zh.exception.code, column_zh)
        # K+1 = 3, K = 2. Each old column has one one, so none is doubled.
        q2 = np.array([[0.9, 0.1], [0.2, 0.8]])
        p2 = np.array([[0.9, 0.0, 0.1], [0.2, 0.1, 0.7]])
        mask2 = np.ones(2, dtype=bool)
        double_en = (
            "clumppling-ilp returned a malformed assignment: "
            "it does not double exactly one column."
        )
        double_zh = "clumppling-ilp 返回的分配不完整：没有恰好把一列加倍。"
        flat = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        with patch("scipy.optimize.milp", return_value=_Result(flat)):
            with self.assertRaises(SystemExit) as ctx_double:
                qbar.match_next(q2, p2, mask2, "clumppling-ilp")
        self.assertEqual(ctx_double.exception.code, double_en)
        with patch("scipy.optimize.milp", return_value=_Result(flat)):
            with self.assertRaises(SystemExit) as ctx_double_zh:
                qbar.match_next(q2, p2, mask2, "clumppling-ilp", language="zh")
        self.assertEqual(ctx_double_zh.exception.code, double_zh)

    def test_missing_milp_refuses(self):
        import scipy.optimize as so
        q = np.array([[0.2], [0.8]])
        p = np.array([[0.2, 0.1], [0.8, 0.7]])
        mask = np.ones(2, dtype=bool)
        saved = so.milp
        try:
            del so.milp
            with self.assertRaises(SystemExit) as ctx:
                qbar.match_next(q, p, mask, "clumppling-ilp")
            self.assertEqual(
                str(ctx.exception),
                "clumppling-ilp needs scipy>=1.9.0 (scipy.optimize.milp)",
            )
            with self.assertRaises(SystemExit) as ctx_zh:
                qbar.match_next(q, p, mask, "clumppling-ilp", language="zh")
            self.assertEqual(
                str(ctx_zh.exception),
                "clumppling-ilp 需要 scipy>=1.9.0（scipy.optimize.milp）",
            )
        finally:
            so.milp = saved

    def test_help_describes_the_assignment(self):
        sentence = (
            "clumppling-ilp assigns each column of the next Q to one column "
            "of the previous Q, requires every previous column to receive at "
            "least one, minimizes that squared-difference cost, and places "
            "the extra column last."
        )
        en = _cli_flag(qbar.build_parser(), "--align-method").help or ""
        self.assertIn(sentence, en)
        self.assertTrue(all(ord(ch) < 128 for ch in en))
        zh = _cli_flag(qbar.build_parser(language="zh"), "--align-method").help or ""
        self.assertIn("clumppling-ilp 把下一份 Q 的每一列分给上一份 Q 的一列", zh)


def _independent_pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _brute_match_pearson(a, b):
    """Clipped Pearson used only to rank columns. The reported r stays unclipped."""
    value = _independent_pearson(a, b)
    if value > 1.0:
        return 1.0
    if value < -1.0:
        return -1.0
    return value


def _brute_mse(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = int(d.shape[0])
    if n == 0:
        return 0.0
    return float(np.dot(d, d) / n)


def _brute_greedy_perm(q_prev, q_new, mask):
    """Greedy Pearson. A gap above 1e-12 follows Pearson.

    Inside that window the smaller mean squared difference wins, matching
    ``match_next``. An equal distance keeps the earlier column.
    """
    tie = 1e-12
    k_old = q_prev.shape[1]
    k_new = q_new.shape[1]
    used = set()
    perm = []
    for c in range(k_old):
        best_j, best_r, best_mse = None, -2.0, None
        prev_col = q_prev[mask, c]
        for j in range(k_new):
            if j in used:
                continue
            new_col = q_new[mask, j]
            value = _brute_match_pearson(prev_col, new_col)
            mse = _brute_mse(prev_col, new_col)
            if best_j is None or value > best_r + tie:
                take = True
            elif abs(value - best_r) <= tie and mse < best_mse:
                take = True
            else:
                take = False
            if take:
                best_r, best_j, best_mse = value, j, mse
        perm.append(int(best_j))
        used.add(best_j)
    rest = [j for j in range(k_new) if j not in used]
    perm.append(int(rest[0]))
    return perm


def _brute_hungarian_perm(q_prev, q_new, mask):
    """Lex-first injection of K into K+1 that maximises the Pearson sum."""
    import itertools
    k_old = q_prev.shape[1]
    k_new = q_new.shape[1]
    score = np.empty((k_old, k_new), dtype=float)
    for c in range(k_old):
        for j in range(k_new):
            score[c, j] = _independent_pearson(q_prev[mask, c], q_new[mask, j])
    best = None
    best_sum = None
    for cols in itertools.permutations(range(k_new), k_old):
        total = sum(float(score[c, cols[c]]) for c in range(k_old))
        if best_sum is None or total > best_sum:
            best_sum = total
            best = cols
    perm = [int(j) for j in best]
    used = set(perm)
    rest = [j for j in range(k_new) if j not in used]
    perm.append(int(rest[0]))
    return perm


class AlignCompareTests(unittest.TestCase):
    def test_help_and_default_off(self):
        en = _cli_flag(qbar.build_parser(), "--align-compare").help or ""
        self.assertEqual(
            en,
            "Also write align_compare.tsv and align_compare.txt, comparing "
            "every available align method with the chosen one. No method is "
            "declared better.",
        )
        self.assertTrue(all(ord(ch) < 128 for ch in en))
        zh = _cli_flag(qbar.build_parser(language="zh"), "--align-compare").help or ""
        self.assertEqual(
            zh,
            "另写 align_compare.tsv 和 align_compare.txt，把每种可用的对齐方法和当前方法对照。不判定哪种更好。",
        )
        args = qbar.build_parser().parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertFalse(args.align_compare)

    def test_fixture_marks_disagreeing_columns(self):
        q2, q3, _mask = AlignTests()._greedy_vs_hungarian_case()
        with tempfile.TemporaryDirectory() as tmp:
            path2 = os.path.join(tmp, "t.2.Q")
            path3 = os.path.join(tmp, "t.3.Q")
            np.savetxt(path2, q2, fmt="%.6f")
            np.savetxt(path3, q3, fmt="%.6f")
            loaded2 = np.loadtxt(path2)
            loaded3 = np.loadtxt(path3)
            mask = np.ones(loaded2.shape[0], dtype=bool)
            greedy = _brute_greedy_perm(loaded2, loaded3, mask)
            hungarian = _brute_hungarian_perm(loaded2, loaded3, mask)
            self.assertNotEqual(greedy, hungarian)
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w") as handle:
                handle.write("".join("s%d\n" % i for i in range(loaded2.shape[0])))
            plain = os.path.join(tmp, "plain")
            flagged = os.path.join(tmp, "flagged")
            base = ["--q", path2, path3, "--ids", ids]
            qbar.main(base + ["--outdir", plain])
            flagged_args = qbar.build_parser().parse_args(
                base + ["--align-compare", "--outdir", flagged],
            )
            result = qbar.api.run(flagged_args, base + ["--align-compare", "--outdir", flagged])
            self.assertIn(os.path.join(flagged, "align_compare.tsv"), result.paths)
            self.assertIn(os.path.join(flagged, "align_compare.txt"), result.paths)
            self.assertFalse(os.path.exists(os.path.join(plain, "align_compare.tsv")))
            with open(os.path.join(plain, "align.tsv"), "rb") as handle:
                plain_align = handle.read()
            with open(os.path.join(flagged, "align.tsv"), "rb") as handle:
                flagged_align = handle.read()
            self.assertEqual(plain_align, flagged_align)
            with open(os.path.join(plain, "perm_K3.tsv"), "rb") as handle:
                plain_perm = handle.read()
            with open(os.path.join(flagged, "perm_K3.tsv"), "rb") as handle:
                flagged_perm = handle.read()
            self.assertEqual(plain_perm, flagged_perm)
            tsv_path = os.path.join(flagged, "align_compare.tsv")
            txt_path = os.path.join(flagged, "align_compare.txt")
            self.assertTrue(os.path.isfile(tsv_path))
            self.assertTrue(os.path.isfile(txt_path))
            with open(tsv_path) as handle:
                lines = handle.read().splitlines()
            self.assertEqual(
                lines[0].split("\t"),
                ["K_to", "column", "method", "matched_from", "similarity", "agrees_with_default"],
            )
            body = [line.split("\t") for line in lines[1:]]
            by_method = {}
            for row in body:
                by_method.setdefault(row[2], []).append(row)
            self.assertEqual(
                [row[3] for row in by_method["greedy"]],
                [str(index + 1) for index in greedy],
            )
            self.assertEqual(
                [row[3] for row in by_method["hungarian"]],
                [str(index + 1) for index in hungarian],
            )
            for row_g, row_h, g_col, h_col in zip(
                by_method["greedy"], by_method["hungarian"], greedy, hungarian,
            ):
                self.assertEqual(row_g[5], "yes")
                if g_col != h_col:
                    self.assertEqual(row_h[5], "no")
                else:
                    self.assertEqual(row_h[5], "yes")
            self.assertTrue(any(g_col != h_col for g_col, h_col in zip(greedy, hungarian)))
            with open(txt_path) as handle:
                text = handle.read()
            self.assertIn("No method is declared better.", text)
            self.assertNotIn("winner", text.lower())
            self.assertIn("Different mapping from greedy:", text)
            self.assertIn("hungarian (", text)

    def test_large_k_and_missing_milp_are_named(self):
        rng = np.random.default_rng(20261023)
        q8 = rng.random((4, 8))
        q9 = rng.random((4, 9))
        groups = ["A"] * 4
        _aligned, perm, meta = qbar.align_qs(
            {8: q8, 9: q9}, groups, "", "all", [], 0.75, True, "greedy",
        )
        with tempfile.TemporaryDirectory() as tmp:
            from qbar.report import write_align_compare
            write_align_compare(tmp, {8: q8, 9: q9}, _aligned, meta, perm, "greedy")
            with open(os.path.join(tmp, "align_compare.txt")) as handle:
                text = handle.read()
            self.assertIn("clumpp-full was not compared: K+1 is above 8.", text)
            self.assertIn("clumpp-greedy was not compared: K+1 is above 8.", text)
            self.assertNotIn("winner", text.lower())
            with open(os.path.join(tmp, "align_compare.tsv")) as handle:
                methods = {line.split("\t")[2] for line in handle.read().splitlines()[1:]}
            self.assertNotIn("clumpp-full", methods)
            self.assertNotIn("clumpp-greedy", methods)
            self.assertIn("greedy", methods)
            self.assertIn("clumpp-largek", methods)
            import scipy.optimize as so
            saved = so.milp
            try:
                del so.milp
                write_align_compare(tmp, {8: q8, 9: q9}, _aligned, meta, perm, "greedy")
                with open(os.path.join(tmp, "align_compare.txt")) as handle:
                    missing = handle.read()
                self.assertIn("clumppling-ilp was not compared: scipy import failed.", missing)
            finally:
                so.milp = saved

    def test_align_compare_runs_hungarian_without_scipy(self):
        import builtins
        from unittest import mock
        from qbar.report import write_align_compare
        q2, q3, _mask = AlignTests()._greedy_vs_hungarian_case()
        groups = ["A"] * q2.shape[0]
        aligned, perm, meta = qbar.align_qs(
            {2: q2, 3: q3}, groups, "", "all", [], 0.75, True, "greedy",
        )
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if str(name).startswith("scipy"):
                raise ImportError("no scipy")
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("builtins.__import__", side_effect=fake_import):
                write_align_compare(tmp, {2: q2, 3: q3}, aligned, meta, perm, "greedy")
            with open(os.path.join(tmp, "align_compare.txt"), encoding="utf-8") as handle:
                text = handle.read()
            with open(os.path.join(tmp, "align_compare.tsv"), encoding="utf-8") as handle:
                rows = [line.rstrip("\n").split("\t") for line in handle.read().splitlines()[1:]]
        hungarian = [row[3] for row in rows if row[2] == "hungarian"]
        self.assertEqual(hungarian, ["2", "1", "3"])
        self.assertIn("hungarian (", text)
        self.assertNotIn("hungarian was not compared", text)
        self.assertIn("pong was not compared: scipy import failed.", text)
        self.assertIn("jaccard was not compared: scipy import failed.", text)
        self.assertIn("clumppling-ilp was not compared: scipy import failed.", text)


def _oracle_greedy_counts(q_by_k, n_boot, seed, groups=None, align_groups=None):
    """Greedy resample counts. This does not call bootstrap_support.

    Each replicate draws ``default_rng(seed).integers(0, n, size=n)`` and
    reuses that index vector at every K. The match is ``_brute_greedy_perm``.
    """
    ks = sorted(q_by_k)
    for left, right in zip(ks, ks[1:]):
        if right != left + 1:
            raise AssertionError("oracle fixture has a K gap")
    n = int(np.asarray(q_by_k[ks[0]]).shape[0])
    if groups is None:
        groups = ["NA"] * n
    else:
        groups = list(groups)
    chosen = list(align_groups or [])

    def mask_of(group_list):
        if chosen:
            return np.array([item in set(chosen) for item in group_list])
        return np.ones(len(group_list), dtype=bool)

    def chain(qs, group_list):
        mask = mask_of(group_list)
        if not bool(mask.any()):
            return None
        perm = {ks[0]: list(range(int(np.asarray(qs[ks[0]]).shape[1])))}
        aligned = {ks[0]: np.asarray(qs[ks[0]], dtype=float)}
        for k in ks[:-1]:
            nxt = np.asarray(qs[k + 1], dtype=float)
            perm[k + 1] = _brute_greedy_perm(aligned[k], nxt, mask)
            aligned[k + 1] = nxt[:, perm[k + 1]]
        return perm

    full = chain(q_by_k, groups)
    if full is None:
        raise AssertionError("full-data mask is empty")
    n_same = {k: [0] * len(full[k]) for k in ks[1:]}
    n_empty = 0
    rng = np.random.default_rng(seed)
    for _replicate in range(n_boot):
        idx = rng.integers(0, n, size=n)
        resampled = {k: np.asarray(q_by_k[k], dtype=float)[idx] for k in ks}
        groups_b = [groups[int(i)] for i in idx]
        got = chain(resampled, groups_b)
        if got is None:
            n_empty += 1
            continue
        for k in ks[1:]:
            for c, raw in enumerate(got[k]):
                if int(raw) == int(full[k][c]):
                    n_same[k][c] += 1
    return full, n_same, n_empty


class BootstrapSupportTests(unittest.TestCase):
    def test_help_and_defaults(self):
        en = _cli_flag(qbar.build_parser(), "--bootstrap").help or ""
        self.assertEqual(
            en,
            "Resample individuals with replacement this many times and write "
            "match_support.tsv. Default 0 writes no file.",
        )
        self.assertTrue(all(ord(ch) < 128 for ch in en))
        zh = _cli_flag(qbar.build_parser(language="zh"), "--bootstrap").help or ""
        self.assertEqual(
            zh,
            "按个体有放回重抽样这么多次，并写 match_support.tsv。默认 0，不写文件。",
        )
        en_seed = _cli_flag(qbar.build_parser(), "--bootstrap-seed").help or ""
        self.assertEqual(
            en_seed,
            "Seed for --bootstrap. Used only when --bootstrap is greater than 0. Default 0.",
        )
        self.assertTrue(all(ord(ch) < 128 for ch in en_seed))
        zh_seed = _cli_flag(qbar.build_parser(language="zh"), "--bootstrap-seed").help or ""
        self.assertEqual(
            zh_seed,
            "--bootstrap 的种子。仅在 --bootstrap 大于 0 时使用。默认 0。",
        )
        parser = qbar.build_parser()
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertEqual(args.bootstrap, 0)
        self.assertEqual(args.bootstrap_seed, 0)
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")

    def _block_pair(self):
        q2 = np.vstack([
            np.tile([1.0, 0.0], (4, 1)),
            np.tile([0.0, 1.0], (4, 1)),
        ])
        q3 = np.vstack([
            np.tile([1.0, 0.0, 0.0], (4, 1)),
            np.tile([0.0, 1.0, 0.0], (4, 1)),
        ])
        return {2: q2, 3: q3}

    def _identical_pair(self):
        q2 = np.array([
            [0.95, 0.05],
            [0.80, 0.20],
            [0.70, 0.30],
            [0.55, 0.45],
            [0.40, 0.60],
            [0.25, 0.75],
            [0.10, 0.90],
            [0.60, 0.40],
        ], dtype=float)
        q3 = np.array([
            [0.90, 0.70, 0.70],
            [0.20, 0.85, 0.85],
            [0.75, 0.30, 0.30],
            [0.10, 0.60, 0.60],
            [0.65, 0.15, 0.15],
            [0.30, 0.95, 0.95],
            [0.85, 0.05, 0.05],
            [0.15, 0.50, 0.50],
        ], dtype=float)
        return {2: q2, 3: q3}

    def _assert_rows_match_oracle(self, rows, q_by_k, n_boot, seed, groups=None, align_groups=None):
        full, n_same, n_empty = _oracle_greedy_counts(
            q_by_k, n_boot, seed, groups=groups, align_groups=align_groups,
        )
        ks = sorted(q_by_k)
        expected_n = sum(len(full[k]) for k in ks[1:])
        self.assertEqual(len(rows), expected_n)
        index = 0
        for k in ks[1:]:
            for c, raw in enumerate(full[k]):
                row = rows[index]
                index += 1
                self.assertEqual(row["K_to"], k)
                self.assertEqual(row["aligned_column"], "C%d" % (c + 1))
                self.assertEqual(row["raw_column"], int(raw) + 1)
                self.assertEqual(row["n_boot"], n_boot)
                self.assertEqual(row["n_same"], n_same[k][c])
                self.assertEqual(row["support"], n_same[k][c] / float(n_boot))
                self.assertEqual(row["seed"], seed)
                self.assertEqual(row["method"], "greedy")
                self.assertEqual(row["n_empty_mask"], n_empty)
        return full, n_same, n_empty

    def test_block_diagonal_support_is_one(self):
        from qbar.bootstrap import bootstrap_support
        q_by_k = self._block_pair()
        n_boot = 20
        seed = 0
        rows = bootstrap_support(q_by_k, "greedy", n_boot, seed)
        _full, n_same, n_empty = self._assert_rows_match_oracle(rows, q_by_k, n_boot, seed)
        self.assertEqual(n_empty, 0)
        for counts in n_same.values():
            for count in counts:
                self.assertEqual(count, n_boot)
        self.assertEqual([row["aligned_column"] for row in rows], ["C1", "C2", "C3"])
        for row in rows:
            self.assertEqual(row["support"], 1.0)
            self.assertEqual(row["n_same"], n_boot)

    def test_identical_columns_match_resample_oracle(self):
        from qbar.bootstrap import bootstrap_support
        q_by_k = self._identical_pair()
        q3 = q_by_k[3]
        self.assertTrue(np.allclose(q3[:, 1], q3[:, 2]))
        n_boot = 40
        seed = 0
        rows = bootstrap_support(q_by_k, "greedy", n_boot, seed)
        _full, n_same, n_empty = self._assert_rows_match_oracle(rows, q_by_k, n_boot, seed)
        self.assertEqual(n_empty, 0)
        fractional = [
            count for counts in n_same.values() for count in counts
            if 0 < count < n_boot
        ]
        self.assertTrue(fractional)

    def test_seed_zero_is_repeatable(self):
        from qbar.bootstrap import bootstrap_support
        q_by_k = self._identical_pair()
        first = bootstrap_support(q_by_k, "greedy", 15, 0)
        second = bootstrap_support(q_by_k, "greedy", 15, 0)
        self.assertEqual(first, second)
        self.assertTrue(first)
        self.assertEqual(first[0]["seed"], 0)

    def test_one_replicate_support_is_zero_or_one(self):
        from qbar.bootstrap import bootstrap_support
        rows = bootstrap_support(self._block_pair(), "greedy", 1, 0)
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row["n_boot"], 1)
            self.assertIn(row["n_same"], (0, 1))
            self.assertIn(row["support"], (0.0, 1.0))

    def test_empty_mask_is_counted(self):
        from qbar.bootstrap import bootstrap_support
        q2 = np.array([
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.0, 0.8],
            [0.2, 0.8],
            [0.1, 0.9],
        ], dtype=float)
        q3 = np.array([
            [1.0, 0.0, 0.0],
            [0.9, 0.0, 0.1],
            [0.0, 1.0, 0.0],
            [0.0, 0.8, 0.2],
            [0.0, 0.7, 0.3],
            [0.1, 0.0, 0.9],
        ], dtype=float)
        q_by_k = {2: q2, 3: q3}
        groups = ["A", "A", "B", "B", "B", "B"]
        n_boot = 40
        seed = 0
        rows = bootstrap_support(
            q_by_k, "greedy", n_boot, seed, groups=groups, align_groups=["A"],
        )
        _full, _n_same, n_empty = self._assert_rows_match_oracle(
            rows, q_by_k, n_boot, seed, groups=groups, align_groups=["A"],
        )
        self.assertGreater(n_empty, 0)
        for row in rows:
            self.assertEqual(row["n_empty_mask"], n_empty)
            self.assertLessEqual(row["n_same"], n_boot - n_empty)

    def test_negative_bootstrap_errors(self):
        from qbar.bootstrap import bootstrap_support
        with self.assertRaises(SystemExit) as ctx:
            bootstrap_support({}, "greedy", -3, 0)
        self.assertEqual(
            str(ctx.exception),
            "--bootstrap must be an integer greater than or equal to 0, got -3",
        )
        with self.assertRaises(SystemExit) as ctx_seed:
            bootstrap_support({}, "greedy", 1, -4)
        self.assertEqual(
            str(ctx_seed.exception),
            "--bootstrap-seed must be an integer greater than or equal to 0, got -4",
        )
        self.assertEqual(bootstrap_support(self._block_pair(), "greedy", 0, -1), [])
        with self.assertRaises(SystemExit) as ctx_cli:
            qbar.main(["--q", "missing.Q", "--outdir", "o", "--bootstrap", "-1"])
        self.assertEqual(
            str(ctx_cli.exception),
            "--bootstrap must be an integer greater than or equal to 0, got -1",
        )
        with self.assertRaises(SystemExit) as ctx_zh:
            qbar.main([
                "--q", "missing.Q", "--outdir", "o", "--bootstrap", "-2", "--language", "zh",
            ])
        self.assertEqual(
            str(ctx_zh.exception),
            "--bootstrap 必须是大于或等于 0 的整数，收到 -2",
        )

    def test_bootstrap_zero_writes_no_file(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        q_by_k = self._block_pair()
        with tempfile.TemporaryDirectory() as tmp:
            path2 = os.path.join(tmp, "t.2.Q")
            path3 = os.path.join(tmp, "t.3.Q")
            np.savetxt(path2, q_by_k[2], fmt="%.6f")
            np.savetxt(path3, q_by_k[3], fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w", encoding="utf-8") as handle:
                handle.write("".join("s%d\n" % i for i in range(q_by_k[2].shape[0])))
            plain = os.path.join(tmp, "plain")
            zero = os.path.join(tmp, "zero")
            base = ["--q", path2, path3, "--ids", ids]
            out_plain, err_plain = io.StringIO(), io.StringIO()
            out_zero, err_zero = io.StringIO(), io.StringIO()
            with redirect_stdout(out_plain), redirect_stderr(err_plain):
                qbar.main(base + ["--outdir", plain])
            with redirect_stdout(out_zero), redirect_stderr(err_zero):
                qbar.main(base + [
                    "--bootstrap", "0", "--bootstrap-seed", "-1", "--outdir", zero,
                ])
            self.assertFalse(os.path.exists(os.path.join(plain, "match_support.tsv")))
            self.assertFalse(os.path.exists(os.path.join(zero, "match_support.tsv")))
            self.assertEqual(err_plain.getvalue(), err_zero.getvalue())
            for name in ("align.tsv", "perm_K2.tsv", "perm_K3.tsv", "order.tsv"):
                with open(os.path.join(plain, name), "rb") as handle:
                    left = handle.read()
                with open(os.path.join(zero, name), "rb") as handle:
                    right = handle.read()
                self.assertEqual(left, right, name)

    def test_cli_writes_match_support_header(self):
        q_by_k = self._block_pair()
        with tempfile.TemporaryDirectory() as tmp:
            path2 = os.path.join(tmp, "t.2.Q")
            path3 = os.path.join(tmp, "t.3.Q")
            np.savetxt(path2, q_by_k[2], fmt="%.6f")
            np.savetxt(path3, q_by_k[3], fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w", encoding="utf-8") as handle:
                handle.write("".join("s%d\n" % i for i in range(q_by_k[2].shape[0])))
            out = os.path.join(tmp, "out")
            qbar.main([
                "--q", path2, path3, "--ids", ids, "--outdir", out, "--bootstrap", "3",
            ])
            path = os.path.join(out, "match_support.tsv")
            self.assertTrue(os.path.isfile(path))
            with open(path, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(
                lines[0].split("\t"),
                [
                    "K_to", "aligned_column", "raw_column", "n_boot", "n_same",
                    "support", "seed", "method", "n_empty_mask",
                ],
            )
            body = [line.split("\t") for line in lines[1:]]
            self.assertEqual([row[1] for row in body], ["C1", "C2", "C3"])
            for row in body:
                self.assertEqual(len(row), 9)
                self.assertEqual(row[0], "3")
                self.assertEqual(row[3], "3")
                self.assertEqual(row[5], "%.6f" % (int(row[4]) / float(row[3])))
                self.assertEqual(row[6], "0")
                self.assertEqual(row[7], "greedy")

    def test_anchor_missing_in_a_replicate_stops(self):
        from qbar.bootstrap import bootstrap_support
        q2 = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.2, 0.8],
            [0.3, 0.7],
            [0.4, 0.6],
        ], dtype=float)
        q3 = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.8, 0.2],
            [0.0, 0.7, 0.3],
            [0.1, 0.2, 0.7],
        ], dtype=float)
        groups = ["A", "B", "B", "B", "B"]
        n = len(groups)
        found = None
        for seed in range(30):
            idx = np.random.default_rng(seed).integers(0, n, size=n)
            if "A" not in [groups[int(i)] for i in idx]:
                found = seed
                break
        self.assertIsNotNone(found)
        with self.assertRaises(SystemExit) as ctx:
            bootstrap_support(
                {2: q2, 3: q3}, "greedy", 1, found, groups=groups, anchor="A",
            )
        message = str(ctx.exception)
        self.assertIn("Bootstrap replicate 1 failed:", message)
        self.assertIn("Anchor group A has no one in the samples", message)


def _oracle_rows_p(q_prev, q_new, column, n_perm, seed):
    """Rows-null p from an independent greedy loop. Does not call permutation_p.

    Each draw is ``default_rng(seed).permutation(n)`` on the K+1 matrix.
    T is the unrounded Pearson of the greedy assignment at ``column``.
    The leftover column has no score. ``n_perm`` of 0 does not draw.
    Both return ``NA`` and do not apply the p formula.
    """
    q_prev = np.asarray(q_prev, dtype=float)
    q_new = np.asarray(q_new, dtype=float)
    mask = np.ones(int(q_prev.shape[0]), dtype=bool)
    observed = _brute_greedy_perm(q_prev, q_new, mask)
    raw = int(observed[column])
    if int(column) >= int(q_prev.shape[1]) or int(n_perm) <= 0:
        return raw, "NA", "NA"
    t_obs = _independent_pearson(q_prev[mask, column], q_new[mask, raw])
    rng = np.random.default_rng(seed)
    n_extreme = 0
    n = int(q_new.shape[0])
    for _draw in range(int(n_perm)):
        order = rng.permutation(n)
        q_star = q_new[order]
        got = _brute_greedy_perm(q_prev, q_star, mask)
        paired = int(got[column])
        t_star = _independent_pearson(q_prev[mask, column], q_star[mask, paired])
        if t_star >= t_obs:
            n_extreme += 1
    return raw, n_extreme, (1 + n_extreme) / float(int(n_perm) + 1)


def _oracle_column_p(q_prev, q_new, column, n_perm, seed):
    """Column-null p from an independent Pearson loop. Does not call permutation_p.

    The matched raw column is the greedy one. Its entries are shuffled with
    ``base[default_rng(seed).permutation(n)]``. T* >= T counts a tie.
    """
    mask = np.ones(int(q_prev.shape[0]), dtype=bool)
    observed = _brute_greedy_perm(q_prev, q_new, mask)
    raw = int(observed[column])
    if column >= int(q_prev.shape[1]):
        return raw, "NA", "NA"
    old = np.asarray(q_prev[:, column], dtype=float)
    base = np.asarray(q_new[:, raw], dtype=float).reshape(-1).copy()
    t_obs = _independent_pearson(old, base)
    rng = np.random.default_rng(seed)
    n_extreme = 0
    n = int(base.shape[0])
    for _draw in range(n_perm):
        t_star = _independent_pearson(old, base[rng.permutation(n)])
        if t_star >= t_obs:
            n_extreme += 1
    return raw, n_extreme, (1 + n_extreme) / float(n_perm + 1)


class PermutationPTests(unittest.TestCase):
    def test_help_lists_rows_first(self):
        parser = qbar.build_parser()
        flag = _cli_flag(parser, "--perm-null")
        self.assertEqual(list(flag.choices), ["rows", "column"])
        self.assertIsNone(flag.default)
        help_s = flag.help or ""
        self.assertLess(help_s.index("rows"), help_s.index("column"))
        self.assertTrue(all(ord(ch) < 128 for ch in help_s))
        perm_help = _cli_flag(parser, "--perm").help or ""
        seed_help = _cli_flag(parser, "--perm-seed").help or ""
        self.assertTrue(all(ord(ch) < 128 for ch in perm_help))
        self.assertTrue(all(ord(ch) < 128 for ch in seed_help))
        self.assertIn("Default 0 adds no columns.", perm_help)
        zh = _cli_flag(qbar.build_parser(language="zh"), "--perm-null").help or ""
        self.assertLess(zh.index("rows"), zh.index("column"))
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertEqual(args.perm, 0)
        self.assertEqual(args.perm_seed, 0)
        self.assertIsNone(args.perm_null)
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")

    def _copy_pair(self):
        q_prev = np.array([
            [0.90, 0.10],
            [0.80, 0.20],
            [0.70, 0.30],
            [0.20, 0.80],
            [0.15, 0.85],
            [0.05, 0.95],
        ], dtype=float)
        q_new = np.column_stack([
            q_prev[:, 0].copy(),
            q_prev[:, 1].copy(),
            np.full(6, 0.40),
        ])
        return q_prev, q_new

    def _zero_pair(self):
        q_prev = np.array([
            [0.10, 0.90],
            [0.20, 0.80],
            [0.30, 0.70],
            [0.70, 0.30],
            [0.80, 0.20],
            [0.90, 0.10],
        ], dtype=float)
        q_new = np.column_stack([
            np.zeros(6),
            q_prev[:, 1].copy(),
            np.array([0.95, 0.85, 0.75, 0.25, 0.15, 0.05]),
        ])
        return q_prev, q_new

    def test_copy_column_both_nulls_match_independent_loop(self):
        from qbar.permtest import permutation_p
        q_prev, q_new = self._copy_pair()
        n_perm = 40
        seed = 0
        for null, oracle in (("rows", _oracle_rows_p), ("column", _oracle_column_p)):
            for column in range(q_new.shape[1]):
                raw, n_extreme, p_value = oracle(q_prev, q_new, column, n_perm, seed)
                got = permutation_p(q_prev, q_new, "greedy", column, n_perm, seed, null)
                self.assertEqual(got["null"], null)
                self.assertEqual(got["n_perm"], n_perm)
                self.assertFalse(got["zero_column"])
                if column >= q_prev.shape[1]:
                    self.assertEqual(p_value, "NA")
                    self.assertEqual(got["p"], "NA")
                    self.assertEqual(got["n_extreme"], "NA")
                    continue
                self.assertNotEqual(p_value, "NA")
                self.assertEqual(got["n_extreme"], n_extreme)
                self.assertEqual(got["p"], p_value)
                self.assertEqual(got["p"], (1 + n_extreme) / float(n_perm + 1))

    def test_zero_column_matches_independent_loop(self):
        from qbar.permtest import permutation_p
        q_prev, q_new = self._zero_pair()
        n_perm = 25
        seed = 1
        raw, n_extreme, p_value = _oracle_column_p(q_prev, q_new, 0, n_perm, seed)
        self.assertTrue(np.all(q_new[:, raw] == 0.0))
        self.assertLess(0, q_prev.shape[1])
        got = permutation_p(q_prev, q_new, "greedy", 0, n_perm, seed, "column")
        self.assertTrue(got["zero_column"])
        self.assertNotEqual(got["p"], "NA")
        self.assertEqual(got["n_extreme"], n_extreme)
        self.assertEqual(got["p"], p_value)
        self.assertEqual(n_extreme, n_perm)
        rows_raw, rows_extreme, rows_p = _oracle_rows_p(q_prev, q_new, 0, n_perm, seed)
        self.assertEqual(rows_raw, raw)
        rows_got = permutation_p(q_prev, q_new, "greedy", 0, n_perm, seed, "rows")
        self.assertTrue(rows_got["zero_column"])
        self.assertEqual(rows_got["n_extreme"], rows_extreme)
        self.assertEqual(rows_got["p"], rows_p)

    def test_perm_zero_is_na_and_draws_nothing(self):
        from qbar.permtest import permutation_p
        q_prev, q_new = self._zero_pair()
        got = permutation_p(q_prev, q_new, "greedy", 0, 0, -1, None)
        self.assertEqual(got["n_perm"], 0)
        self.assertEqual(got["n_extreme"], "NA")
        self.assertEqual(got["p"], "NA")
        self.assertEqual(got["null"], "NA")
        self.assertTrue(got["zero_column"])
        _raw, extreme, p_value = _oracle_rows_p(q_prev, q_new, 0, 0, -1)
        self.assertEqual(extreme, "NA")
        self.assertEqual(p_value, "NA")
        self.assertEqual(got["p"], p_value)
        named = permutation_p(q_prev, q_new, "greedy", 1, 0, -3, "rows")
        self.assertEqual(named["p"], "NA")
        self.assertEqual(named["n_extreme"], "NA")
        self.assertEqual(named["null"], "rows")
        self.assertFalse(named["zero_column"])
        leftover = q_new.shape[1] - 1
        _raw, extreme, p_value = _oracle_rows_p(q_prev, q_new, leftover, 4, 0)
        self.assertEqual(extreme, "NA")
        self.assertEqual(p_value, "NA")
        left = permutation_p(q_prev, q_new, "greedy", leftover, 4, 0, "rows")
        self.assertEqual(left["p"], "NA")
        self.assertEqual(left["n_extreme"], "NA")
        self.assertEqual(left["null"], "rows")

    def test_seed_is_repeatable(self):
        from qbar.permtest import permutation_p
        q_prev, q_new = self._copy_pair()
        first = permutation_p(q_prev, q_new, "greedy", 0, 15, 0, "rows")
        second = permutation_p(q_prev, q_new, "greedy", 0, 15, 0, "rows")
        self.assertEqual(first, second)
        column = permutation_p(q_prev, q_new, "greedy", 0, 15, 0, "column")
        column_again = permutation_p(q_prev, q_new, "greedy", 0, 15, 0, "column")
        self.assertEqual(column, column_again)

    def test_missing_null_and_negative_perm_error(self):
        from qbar.permtest import permutation_p
        q_prev, q_new = self._copy_pair()
        with self.assertRaises(SystemExit) as ctx:
            permutation_p(q_prev, q_new, "greedy", 0, 4, 0, None)
        message = str(ctx.exception)
        self.assertLess(message.find("rows"), message.find("column"))
        self.assertIn("rows", message)
        self.assertIn("column", message)
        with self.assertRaises(SystemExit) as ctx_neg:
            permutation_p(q_prev, q_new, "greedy", 0, -5, 0, "rows")
        self.assertEqual(
            str(ctx_neg.exception),
            "--perm must be an integer greater than or equal to 0, got -5",
        )
        with self.assertRaises(SystemExit) as ctx_seed:
            permutation_p(q_prev, q_new, "greedy", 0, 2, -1, "column")
        self.assertEqual(
            str(ctx_seed.exception),
            "--perm-seed must be an integer greater than or equal to 0, got -1",
        )
        with self.assertRaises(SystemExit) as ctx_cli:
            qbar.main(["--q", "missing.Q", "--outdir", "o", "--perm", "3"])
        cli_message = str(ctx_cli.exception)
        self.assertLess(cli_message.find("rows"), cli_message.find("column"))
        with self.assertRaises(SystemExit) as ctx_cli_neg:
            qbar.main(["--q", "missing.Q", "--outdir", "o", "--perm", "-1"])
        self.assertEqual(
            str(ctx_cli_neg.exception),
            "--perm must be an integer greater than or equal to 0, got -1",
        )
        with self.assertRaises(SystemExit) as ctx_zh:
            qbar.main([
                "--q", "missing.Q", "--outdir", "o", "--perm", "-2", "--language", "zh",
            ])
        self.assertEqual(
            str(ctx_zh.exception),
            "--perm 必须是大于或等于 0 的整数，收到 -2",
        )
        with self.assertRaises(SystemExit) as ctx_zh_null:
            qbar.main([
                "--q", "missing.Q", "--outdir", "o", "--perm", "2", "--language", "zh",
            ])
        zh_null = str(ctx_zh_null.exception)
        self.assertLess(zh_null.find("rows"), zh_null.find("column"))

    def _write_pair(self, tmp, q_prev, q_new):
        path_prev = os.path.join(tmp, "t.2.Q")
        path_new = os.path.join(tmp, "t.3.Q")
        np.savetxt(path_prev, q_prev, fmt="%.6f")
        np.savetxt(path_new, q_new, fmt="%.6f")
        ids = os.path.join(tmp, "ids.txt")
        with open(ids, "w", encoding="utf-8") as handle:
            handle.write("".join("s%d\n" % i for i in range(q_prev.shape[0])))
        loaded_prev = np.loadtxt(path_prev)
        loaded_new = np.loadtxt(path_new)
        return path_prev, path_new, ids, loaded_prev, loaded_new

    def test_perm_zero_writes_nothing_new(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        q_prev, q_new = self._copy_pair()
        with tempfile.TemporaryDirectory() as tmp:
            path_prev, path_new, ids, _loaded_prev, _loaded_new = self._write_pair(tmp, q_prev, q_new)
            plain = os.path.join(tmp, "plain")
            zero = os.path.join(tmp, "zero")
            base = ["--q", path_prev, path_new, "--ids", ids]
            out_plain, err_plain = io.StringIO(), io.StringIO()
            out_zero, err_zero = io.StringIO(), io.StringIO()
            with redirect_stdout(out_plain), redirect_stderr(err_plain):
                qbar.main(base + ["--outdir", plain])
            with redirect_stdout(out_zero), redirect_stderr(err_zero):
                qbar.main(base + [
                    "--perm", "0", "--perm-seed", "-1", "--perm-null", "rows", "--outdir", zero,
                ])
            self.assertFalse(os.path.exists(os.path.join(plain, "match_support.tsv")))
            self.assertFalse(os.path.exists(os.path.join(zero, "match_support.tsv")))
            self.assertEqual(err_plain.getvalue(), err_zero.getvalue())
            for name in ("align.tsv", "perm_K2.tsv", "perm_K3.tsv", "order.tsv"):
                with open(os.path.join(plain, name), "rb") as handle:
                    left = handle.read()
                with open(os.path.join(zero, name), "rb") as handle:
                    right = handle.read()
                self.assertEqual(left, right, name)

    def test_cli_rows_header_matches_oracle(self):
        q_prev, q_new = self._copy_pair()
        n_perm = 5
        seed = 0
        with tempfile.TemporaryDirectory() as tmp:
            path_prev, path_new, ids, loaded_prev, loaded_new = self._write_pair(
                tmp, q_prev, q_new,
            )
            out = os.path.join(tmp, "out")
            qbar.main([
                "--q", path_prev, path_new, "--ids", ids, "--outdir", out,
                "--perm", str(n_perm), "--perm-seed", str(seed), "--perm-null", "rows",
            ])
            path = os.path.join(out, "match_support.tsv")
            with open(path, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(
                lines[0].split("\t"),
                [
                    "K_to", "aligned_column", "raw_column", "n_boot", "n_same",
                    "support", "seed", "method", "n_empty_mask",
                    "n_perm", "n_extreme", "p", "null", "zero_column",
                ],
            )
            body = [line.split("\t") for line in lines[1:]]
            self.assertEqual([row[1] for row in body], ["C1", "C2", "C3"])
            for column, row in enumerate(body):
                _raw, n_extreme, p_value = _oracle_rows_p(
                    loaded_prev, loaded_new, column, n_perm, seed,
                )
                self.assertEqual(row[0], "3")
                self.assertEqual(row[3:7], ["NA", "NA", "NA", "NA"])
                self.assertEqual(row[7], "greedy")
                self.assertEqual(row[8], "NA")
                self.assertEqual(row[9], str(n_perm))
                if p_value == "NA":
                    self.assertEqual(row[10], "NA")
                    self.assertEqual(row[11], "NA")
                else:
                    self.assertEqual(row[10], str(n_extreme))
                    self.assertEqual(row[11], "%.6f" % p_value)
                self.assertEqual(row[12], "rows")
                self.assertEqual(row[13], "no")
            again = os.path.join(tmp, "again")
            qbar.main([
                "--q", path_prev, path_new, "--ids", ids, "--outdir", again,
                "--perm", str(n_perm), "--perm-seed", str(seed), "--perm-null", "rows",
            ])
            with open(path, "rb") as handle:
                first_bytes = handle.read()
            with open(os.path.join(again, "match_support.tsv"), "rb") as handle:
                second_bytes = handle.read()
            self.assertEqual(first_bytes, second_bytes)

    def test_cli_column_and_bootstrap_together(self):
        q_prev, q_new = self._copy_pair()
        n_perm = 5
        n_boot = 4
        with tempfile.TemporaryDirectory() as tmp:
            path_prev, path_new, ids, loaded_prev, loaded_new = self._write_pair(
                tmp, q_prev, q_new,
            )
            out = os.path.join(tmp, "out")
            qbar.main([
                "--q", path_prev, path_new, "--ids", ids, "--outdir", out,
                "--bootstrap", str(n_boot), "--bootstrap-seed", "0",
                "--perm", str(n_perm), "--perm-seed", "0", "--perm-null", "column",
            ])
            with open(os.path.join(out, "match_support.tsv"), encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            header = lines[0].split("\t")
            self.assertEqual(header[:9], [
                "K_to", "aligned_column", "raw_column", "n_boot", "n_same",
                "support", "seed", "method", "n_empty_mask",
            ])
            self.assertEqual(header[9:], ["n_perm", "n_extreme", "p", "null", "zero_column"])
            body = [line.split("\t") for line in lines[1:]]
            self.assertEqual(len(body), 3)
            for column, row in enumerate(body):
                self.assertEqual(row[3], str(n_boot))
                self.assertNotEqual(row[5], "NA")
                self.assertEqual(row[5], "%.6f" % (int(row[4]) / float(n_boot)))
                self.assertEqual(row[6], "0")
                self.assertEqual(row[9], str(n_perm))
                self.assertEqual(row[12], "column")
                _raw, n_extreme, p_value = _oracle_column_p(
                    loaded_prev, loaded_new, column, n_perm, 0,
                )
                if p_value == "NA":
                    self.assertEqual(row[10], "NA")
                    self.assertEqual(row[11], "NA")
                else:
                    self.assertEqual(row[10], str(n_extreme))
                    self.assertEqual(row[11], "%.6f" % p_value)
                self.assertIn(row[13], ("yes", "no"))

    def test_f2_column_null_uses_pearson(self):
        from qbar.align import column_gprime, match_next
        from qbar.permtest import permutation_p
        data = np.random.default_rng(1000)
        q_prev = data.random((6, 2))
        q_new = data.random((6, 3))
        mask = np.array([True, True, True, True, False, False])
        perm = [int(item) for item in match_next(q_prev, q_new, mask, "clumpp-largek")[0]]
        self.assertEqual(perm[0], 0)
        old = np.asarray(q_prev[:, 0], dtype=float)
        base = np.asarray(q_new[:, 0], dtype=float).copy()
        n_perm = 40
        seed = 0
        t_pearson = _independent_pearson(old[mask], base[mask])
        diff = old[mask] - base[mask]
        t_gprime = float(1.0 - np.sqrt(np.dot(diff, diff)) / np.sqrt(2.0 * diff.shape[0]))
        self.assertAlmostEqual(t_gprime, column_gprime(old[mask], base[mask]))
        n = int(base.shape[0])

        def _count(score, t_obs):
            rng = np.random.default_rng(seed)
            n_extreme = 0
            for _draw in range(n_perm):
                shuffled = base[rng.permutation(n)]
                if score(old[mask], shuffled[mask]) >= t_obs:
                    n_extreme += 1
            return n_extreme

        n_pearson = _count(_independent_pearson, t_pearson)
        n_gprime = _count(
            lambda a, b: float(1.0 - np.sqrt(np.dot(a - b, a - b)) / np.sqrt(2.0 * a.shape[0])),
            t_gprime,
        )
        self.assertNotEqual(n_pearson, n_gprime)
        got = permutation_p(
            q_prev, q_new, "clumpp-largek", 0, n_perm, seed, "column", mask=mask,
        )
        self.assertEqual(got["n_extreme"], n_pearson)
        self.assertNotEqual(got["n_extreme"], n_gprime)
        self.assertEqual(got["null"], "column")
        self.assertEqual(got["p"], (1 + n_pearson) / float(n_perm + 1))

    def test_chain_uses_aligned_previous_matrix(self):
        rng = np.random.default_rng(20261023)
        n = 8
        qs = {}
        for k in (2, 3, 4):
            drawn = rng.dirichlet(np.ones(k), size=n)
            qs[k] = np.loadtxt(_six_decimals(drawn))
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for k in (2, 3, 4):
                path = os.path.join(tmp, "t.%d.Q" % k)
                np.savetxt(path, qs[k], fmt="%.6f")
                qs[k] = np.loadtxt(path)
                paths.append(path)
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w", encoding="utf-8") as handle:
                handle.write("".join("s%d\n" % i for i in range(n)))
            mask = np.ones(n, dtype=bool)
            aligned = {2: np.asarray(qs[2], dtype=float)}
            perm = {2: [0, 1]}
            for k in (2, 3):
                nxt = np.asarray(qs[k + 1], dtype=float)
                perm[k + 1] = _brute_greedy_perm(aligned[k], nxt, mask)
                aligned[k + 1] = nxt[:, perm[k + 1]]
            self.assertTrue(any(perm[k] != list(range(k)) for k in (3, 4)))
            out = os.path.join(tmp, "out")
            n_perm = 5
            seed = 2
            qbar.main([
                "--q", paths[0], paths[1], paths[2], "--ids", ids, "--outdir", out,
                "--perm", str(n_perm), "--perm-seed", str(seed), "--perm-null", "rows",
            ])
            with open(os.path.join(out, "match_support.tsv"), encoding="utf-8") as handle:
                body = [line.split("\t") for line in handle.read().splitlines()[1:]]
            expected = []
            for k_to in (3, 4):
                for column in range(k_to):
                    _raw, n_extreme, p_value = _oracle_rows_p(
                        aligned[k_to - 1], qs[k_to], column, n_perm, seed,
                    )
                    if p_value == "NA":
                        expected.append((str(k_to), "NA", "NA"))
                    else:
                        expected.append((str(k_to), str(n_extreme), "%.6f" % p_value))
            self.assertEqual(len(body), len(expected))
            for row, (k_to, n_extreme, p_value) in zip(body, expected):
                self.assertEqual(row[0], k_to)
                self.assertEqual(row[10], n_extreme)
                self.assertEqual(row[11], p_value)
                self.assertEqual(row[12], "rows")

    def test_rows_pong_split_parent_uses_merged_pong_sim(self):
        from qbar.permtest import permutation_columns, permutation_p
        q_prev, q_new, mask = AlignTests()._split_case()
        # Seed 1 first separates merged and pairwise counts at this length.
        n_perm = 89
        seed = 1
        parent = 1
        other = 0

        def pong(left, right):
            left = np.asarray(left, dtype=float)
            right = np.asarray(right, dtype=float)
            keep = (left + right) > 0
            n_keep = int(np.count_nonzero(keep))
            if n_keep == 0:
                return 0.0
            diff = left[keep] - right[keep]
            return float(1.0 - np.sqrt(np.dot(diff, diff) / (2.0 * n_keep)))

        def scores_at(q_now):
            perm, sims, split = qbar.match_next_pong(q_prev, q_now, mask)
            kept, rest = int(split["pair"][0]), int(split["pair"][1])
            parent_index = int(split["parent"])

            def slot(column):
                # The split parent on this replicate uses the merged column.
                # A column that is not the parent uses the two-column score.
                if int(column) == parent_index:
                    return pong(
                        q_prev[mask, column],
                        q_now[mask, kept] + q_now[mask, rest],
                    )
                return pong(q_prev[mask, column], q_now[mask, int(perm[column])])

            def kept_child(column):
                if int(column) == parent_index:
                    return pong(q_prev[mask, column], q_now[mask, kept])
                return pong(q_prev[mask, column], q_now[mask, int(perm[column])])

            return {
                "parent_slot": slot(parent),
                "parent_kept": kept_child(parent),
                "other": slot(other),
                "stored_parent": float(sims[parent]),
                "stored_other": float(sims[other]),
                "parent_index": parent_index,
                "kept": kept,
            }

        observed = scores_at(q_new)
        self.assertEqual(observed["parent_index"], parent)
        self.assertEqual(observed["parent_slot"], observed["stored_parent"])
        self.assertEqual(observed["other"], observed["stored_other"])
        self.assertNotEqual(observed["parent_slot"], observed["parent_kept"])
        rng = np.random.default_rng(seed)
        n_merged = n_pairwise = n_other = 0
        n_rows = int(q_new.shape[0])
        for _draw in range(n_perm):
            drawn = scores_at(q_new[rng.permutation(n_rows)])
            self.assertEqual(drawn["parent_slot"], drawn["stored_parent"])
            self.assertEqual(drawn["other"], drawn["stored_other"])
            if drawn["parent_slot"] >= observed["parent_slot"]:
                n_merged += 1
            if drawn["parent_kept"] >= observed["parent_kept"]:
                n_pairwise += 1
            if drawn["other"] >= observed["other"]:
                n_other += 1
        self.assertNotEqual(n_merged, n_pairwise)
        got = permutation_p(q_prev, q_new, "pong", parent, n_perm, seed, "rows")
        self.assertEqual(got["null"], "rows")
        self.assertEqual(got["n_extreme"], n_merged)
        self.assertNotEqual(got["n_extreme"], n_pairwise)
        self.assertEqual(got["p"], (1 + n_merged) / float(n_perm + 1))
        columns = permutation_columns(q_prev, q_new, "pong", n_perm, seed, "rows")
        self.assertEqual(columns[parent]["n_extreme"], n_merged)
        self.assertEqual(columns[other]["n_extreme"], n_other)
        self.assertEqual(columns[other]["p"], (1 + n_other) / float(n_perm + 1))
        self.assertEqual(columns[-1]["p"], "NA")
        self.assertEqual(columns[-1]["n_extreme"], "NA")
        self.assertEqual(columns[-1]["null"], "rows")
        # Column null keeps pairwise pong_sim of the kept child.
        base = np.asarray(q_new[:, observed["kept"]], dtype=float).reshape(-1).copy()
        t_pair = pong(q_prev[mask, parent], base)
        self.assertEqual(t_pair, observed["parent_kept"])
        col_rng = np.random.default_rng(seed)
        n_column = n_merged_threshold = 0
        for _draw in range(n_perm):
            shuffled = base[col_rng.permutation(n_rows)]
            value = pong(q_prev[mask, parent], shuffled)
            if value >= t_pair:
                n_column += 1
            if value >= observed["parent_slot"]:
                n_merged_threshold += 1
        self.assertNotEqual(n_column, n_merged_threshold)
        column_got = permutation_p(
            q_prev, q_new, "pong", parent, n_perm, seed, "column",
        )
        self.assertEqual(column_got["null"], "column")
        self.assertEqual(column_got["n_extreme"], n_column)
        self.assertEqual(column_got["p"], (1 + n_column) / float(n_perm + 1))

    def test_rows_clumpp_full_uses_column_gprime(self):
        import itertools
        from qbar.permtest import permutation_columns, permutation_p
        # One draw from default_rng(7). The matrix-G' optimum is unique, and
        # the column-G' tail count is not the Pearson tail count.
        q_prev = np.array([
            [0.625095466604667, 0.8972138009695755],
            [0.7756856902451935, 0.22520718999059186],
            [0.30016628491122543, 0.8735534453962619],
            [0.005265304565574724, 0.8212284183827663],
            [0.7970694287520462, 0.4679349528437208],
        ], dtype=float)
        q_new = np.array([
            [0.3030324268193135, 0.2784256121007733, 0.2548695876541246],
            [0.4450763058826466, 0.5045482589579533, 0.5534973520744925],
            [0.9955002834343927, 0.7926619192137531, 0.6221792294411627],
            [0.9889601476818849, 0.21530869823559895, 0.16021203385784455],
            [0.6125396042730308, 0.04394200796138337, 0.03568027877359614],
        ], dtype=float)
        column = 0
        n_perm = 30
        seed = 1

        def matrix_g(left, right):
            diff = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
            sum_sq = float(np.sum(diff * diff))
            return float(1.0 - np.sqrt(sum_sq) / np.sqrt(2.0 * float(diff.shape[0])))

        def column_g(left, right):
            diff = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
            sum_sq = float(np.dot(diff, diff))
            return float(1.0 - np.sqrt(sum_sq) / np.sqrt(2.0 * float(diff.shape[0])))

        def best_perm(matrix):
            qhat = np.concatenate(
                [q_prev, np.zeros((q_prev.shape[0], 1), dtype=float)], axis=1,
            )
            best_g = None
            best = None
            n_best = 0
            for perm in itertools.permutations(range(matrix.shape[1])):
                value = matrix_g(qhat, matrix[:, list(perm)])
                if best_g is None or value > best_g:
                    best_g = value
                    best = perm
                    n_best = 1
                elif value == best_g:
                    n_best += 1
            return list(best), n_best

        observed, n_best = best_perm(q_new)
        self.assertEqual(n_best, 1)
        self.assertEqual(observed, [1, 0, 2])
        t_g = column_g(q_prev[:, column], q_new[:, observed[column]])
        t_pearson = _independent_pearson(q_prev[:, column], q_new[:, observed[column]])
        self.assertNotEqual(t_g, t_pearson)
        rng = np.random.default_rng(seed)
        n_g = n_pearson = 0
        n_rows = int(q_new.shape[0])
        for _draw in range(n_perm):
            star = q_new[rng.permutation(n_rows)]
            perm, _n_tied = best_perm(star)
            if column_g(q_prev[:, column], star[:, perm[column]]) >= t_g:
                n_g += 1
            if _independent_pearson(q_prev[:, column], star[:, perm[column]]) >= t_pearson:
                n_pearson += 1
        self.assertNotEqual(n_g, n_pearson)
        got = permutation_p(
            q_prev, q_new, "clumpp-full", column, n_perm, seed, "rows",
        )
        self.assertEqual(got["null"], "rows")
        self.assertEqual(got["n_extreme"], n_g)
        self.assertNotEqual(got["n_extreme"], n_pearson)
        self.assertEqual(got["p"], (1 + n_g) / float(n_perm + 1))
        columns = permutation_columns(
            q_prev, q_new, "clumpp-full", n_perm, seed, "rows",
        )
        self.assertEqual(columns[column]["n_extreme"], n_g)
        self.assertEqual(columns[1]["null"], "rows")
        self.assertNotEqual(columns[1]["p"], "NA")
        self.assertEqual(columns[-1]["p"], "NA")
        self.assertEqual(columns[-1]["n_extreme"], "NA")

    def test_empty_replicate_counts_zero_and_other_errors_stop(self):
        from unittest import mock
        from qbar import permtest
        from qbar.messages import text as msg
        q_prev = np.array([[1.0], [0.0], [1.0], [0.0]], dtype=float)
        q_new = np.array([
            [0.0, 0.0],
            [1.0, 1.0],
            [0.0, 0.0],
            [1.0, 1.0],
        ], dtype=float)
        observed = _independent_pearson(q_prev[:, 0], q_new[:, 0])
        self.assertLess(observed, 0.0)
        real_mask = permtest._mask_of
        calls = {"mask": 0, "assign": 0}
        real_assign = permtest._matched_assignment

        def mask_once(ctx, matrix):
            calls["mask"] += 1
            if calls["mask"] == 1:
                return real_mask(ctx, matrix)
            raise SystemExit(msg("align_empty", "en"))

        def count_assign(*args, **kwargs):
            calls["assign"] += 1
            return real_assign(*args, **kwargs)

        with mock.patch.object(permtest, "_mask_of", side_effect=mask_once), \
                mock.patch.object(permtest, "_matched_assignment", side_effect=count_assign):
            got = permtest.permutation_p(q_prev, q_new, "greedy", 0, 1, 0, "rows")
        self.assertEqual(calls["assign"], 1)
        self.assertEqual(got["n_extreme"], 1)
        self.assertEqual(got["p"], 1.0)
        self.assertEqual(got["null"], "rows")
        self.assertFalse(got["zero_column"])

        def fail_on_replicate(*args, **kwargs):
            calls["assign"] += 1
            if calls["assign"] == 1:
                return real_assign(*args, **kwargs)
            raise SystemExit("matcher failed")

        calls["assign"] = 0
        with mock.patch.object(permtest, "_matched_assignment", side_effect=fail_on_replicate):
            with self.assertRaises(SystemExit) as ctx:
                permtest.permutation_p(q_prev, q_new, "greedy", 0, 1, 0, "rows")
        self.assertEqual(str(ctx.exception), "matcher failed")

        groups = ["A", "A", "A", "A"]
        with self.assertRaises(SystemExit) as ctx_all:
            permtest.permutation_p(
                q_prev, q_new, "greedy", 0, 2, 0, "rows",
                groups=groups, align_mode="all", align_groups=["Z"],
            )
        self.assertEqual(str(ctx_all.exception), msg("align_empty", "en"))
        with self.assertRaises(SystemExit) as ctx_core:
            permtest.permutation_p(
                q_prev, q_new, "greedy", 0, 2, 0, "rows",
                groups=groups, align_mode="core", align_groups=["Z"], qmax=0.75,
            )
        self.assertEqual(str(ctx_core.exception), msg("align_empty_check", "en"))
        with self.assertRaises(SystemExit) as ctx_row:
            permtest.permutation_p(
                q_prev, q_new, "greedy", 0, 2, 0, "rows",
                mask=np.zeros(q_prev.shape[0], dtype=bool),
            )
        self.assertEqual(str(ctx_row.exception), msg("align_empty", "en"))


def _six_decimals(matrix):
    import io
    buffer = io.StringIO()
    np.savetxt(buffer, matrix, fmt="%.6f")
    buffer.seek(0)
    return buffer


_PARENT_HEADER = (
    "K_to\tnew_column\tparent_column\tshare\tci_low\tci_high\talpha\t"
    "n_boot\tsecond_column\tsecond_share\tp_one_parent\tn_perm\t"
    "fraction_outside_unit_interval"
)


def _hand_block():
    """Previous columns are indicators. The new column sits on the first block."""
    q_prev = np.array([
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ], dtype=float)
    new_col = np.array([1.0, 1.0, 0.0, 0.0], dtype=float)
    q_new = np.column_stack([q_prev, new_col])
    return q_prev, new_col, q_new


def _oracle_residual(q_prev, new_col, mask, n_perm, seed):
    """One-parent p from an independent residual loop. Does not call one_vs_two.

    One ``default_rng(seed)`` calls ``permutation(r)`` ``n_perm`` times
    on the masked residual.
    ``T*`` is the second-largest recomputed share. ``c`` stays fixed.
    """
    q_prev = np.asarray(q_prev, dtype=float)
    new_col = np.asarray(new_col, dtype=float).reshape(-1)
    mask = np.asarray(mask, dtype=bool)
    w = new_col[mask]
    prev = q_prev[mask]
    total = float(w.sum())
    if total <= 0.0:
        return {
            "zero_column": True,
            "parent_column": "NA",
            "share": 0.0,
            "second_column": "NA",
            "second_share": "NA",
            "p": "NA",
            "n_extreme": "NA",
            "fraction": "NA",
        }
    shares = (w[:, None] * prev).sum(axis=0) / total
    order = sorted(range(len(shares)), key=lambda c: (-float(shares[c]), c))
    parent = order[0]
    share = float(shares[parent])
    if len(order) < 2:
        return {
            "zero_column": False,
            "parent_column": parent,
            "share": share,
            "second_column": "NA",
            "second_share": "NA",
            "p": "NA",
            "n_extreme": "NA",
            "fraction": "NA",
        }
    second = order[1]
    t_obs = float(shares[second])
    q_c = np.asarray(prev[:, parent], dtype=float)
    denom = float(np.dot(q_c, q_c))
    if denom <= 0.0 or n_perm == 0:
        return {
            "zero_column": False,
            "parent_column": parent,
            "share": share,
            "second_column": second,
            "second_share": t_obs,
            "p": "NA",
            "n_extreme": "NA",
            "fraction": "NA",
        }
    a_hat = float(np.dot(w, q_c) / denom)
    r = np.array(w - a_hat * q_c, dtype=float, copy=True)
    rng = np.random.default_rng(seed)
    n_extreme = 0
    n_outside = 0
    for _draw in range(n_perm):
        r_perm = rng.permutation(r)
        w_star = a_hat * q_c + r_perm
        n_outside += int(np.count_nonzero((w_star < 0.0) | (w_star > 1.0)))
        star_total = float(w_star.sum())
        if star_total <= 0.0:
            star = np.zeros(prev.shape[1])
        else:
            star = (w_star[:, None] * prev).sum(axis=0) / star_total
        star_order = sorted(range(len(star)), key=lambda c: (-float(star[c]), c))
        t_star = float(star[star_order[1]])
        if t_star >= t_obs:
            n_extreme += 1
    fraction = float(n_outside) / float(n_perm * int(w.shape[0]))
    return {
        "zero_column": False,
        "parent_column": parent,
        "share": share,
        "second_column": second,
        "second_share": t_obs,
        "p": (1.0 + float(n_extreme)) / float(n_perm + 1),
        "n_extreme": n_extreme,
        "fraction": fraction,
    }


def _oracle_nearest_rank(shares, alpha):
    """1-based nearest rank. NA when B * alpha / 2 < 1. Does not call parent_share_ci."""
    import math
    ordered = sorted(float(item) for item in shares)
    n_boot = len(ordered)
    half = float(n_boot) * float(alpha) / 2.0
    if half < 1.0:
        return "NA", "NA"
    low_rank = math.ceil(half)
    high_rank = math.ceil(float(n_boot) * (1.0 - float(alpha) / 2.0))
    return ordered[low_rank - 1], ordered[high_rank - 1]


def _oracle_resampled_share(q_prev, new_col, mask, idx, column):
    """One resampled parent share. A masked sum <= 0 contributes 0."""
    picked = np.asarray(idx)
    w = np.asarray(new_col, dtype=float)[picked]
    prev = np.asarray(q_prev, dtype=float)[picked]
    use = np.asarray(mask, dtype=bool)[picked]
    w = w[use]
    prev = prev[use]
    total = float(w.sum())
    if total <= 0.0:
        return 0.0
    shares = (w[:, None] * prev).sum(axis=0) / total
    return float(shares[int(column)])


class ParentShareTests(unittest.TestCase):
    def test_help_defaults_and_readme_exemption_flags(self):
        parser = qbar.build_parser()
        self.assertFalse(_cli_flag(parser, "--parent-ci").default)
        self.assertFalse(_cli_flag(parser, "--parent-test").default)
        self.assertEqual(_cli_flag(parser, "--parent-alpha").default, 0.05)
        for name in ("--parent-ci", "--parent-alpha", "--parent-test"):
            help_s = _cli_flag(parser, name).help or ""
            self.assertTrue(all(ord(ch) < 128 for ch in help_s), name)
            self.assertNotIn("\u2013", help_s)
            self.assertNotIn("\u2014", help_s)
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertFalse(args.parent_ci)
        self.assertFalse(args.parent_test)
        self.assertEqual(args.parent_alpha, 0.05)
        self.assertEqual(args.bootstrap, 0)
        self.assertEqual(args.perm, 0)
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        zh = qbar.build_parser(language="zh")
        self.assertIn("bootstrap", (_cli_flag(zh, "--parent-ci").help or ""))
        self.assertIn("perm", (_cli_flag(zh, "--parent-test").help or ""))
        self.assertNotEqual(
            _cli_flag(parser, "--parent-ci").help,
            _cli_flag(zh, "--parent-ci").help,
        )

    def test_hand_shares_are_one_and_zero(self):
        from qbar.parentshare import one_vs_two
        q_prev, new_col, _q_new = _hand_block()
        # sum(new) = 2. Column 0 weight 2, column 1 weight 0.
        self.assertEqual(1 * 1 + 1 * 1 + 0 * 0 + 0 * 0, 2)
        self.assertEqual(1 * 0 + 1 * 0 + 0 * 1 + 0 * 1, 0)
        mask = np.ones(4, dtype=bool)
        got = one_vs_two(q_prev, new_col, mask, 8, 0)
        self.assertEqual(got["parent_column"], 0)
        self.assertEqual(got["share"], 1.0)
        self.assertEqual(got["second_column"], 1)
        self.assertEqual(got["second_share"], 0.0)
        self.assertFalse(got["zero_column"])
        tied = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=float)
        tie = one_vs_two(tied, np.array([1.0, 1.0]), np.ones(2, dtype=bool), 0, 0)
        self.assertEqual(tie["parent_column"], 0)
        self.assertEqual(tie["share"], 0.5)
        self.assertEqual(tie["second_share"], 0.5)
        self.assertEqual(tie["p"], "NA")

    def test_permutation_matches_independent_loop(self):
        from qbar.parentshare import one_vs_two
        q_prev, new_col, _q_new = _hand_block()
        mask = np.ones(4, dtype=bool)
        n_perm = 12
        seed = 4
        oracle = _oracle_residual(q_prev, new_col, mask, n_perm, seed)
        got = one_vs_two(q_prev, new_col, mask, n_perm, seed)
        self.assertEqual(got["p"], oracle["p"])
        self.assertEqual(got["n_extreme"], oracle["n_extreme"])
        self.assertEqual(got["fraction_outside_unit_interval"], oracle["fraction"])
        self.assertEqual(got["p"], 1.0)
        self.assertEqual(got["fraction_outside_unit_interval"], 0.0)
        q_noisy = np.array([
            [0.95, 0.05],
            [0.80, 0.20],
            [0.70, 0.30],
            [0.40, 0.60],
            [0.25, 0.75],
            [0.10, 0.90],
        ], dtype=float)
        noisy_col = np.array([0.90, 0.85, 0.55, 0.50, 0.20, 0.15], dtype=float)
        noisy_mask = np.array([True, True, True, True, True, False])
        n_perm = 40
        seed = 11
        oracle = _oracle_residual(q_noisy, noisy_col, noisy_mask, n_perm, seed)
        got = one_vs_two(q_noisy, noisy_col, noisy_mask, n_perm, seed)
        self.assertGreater(oracle["n_extreme"], 0)
        self.assertLess(oracle["n_extreme"], n_perm)
        self.assertEqual(got["parent_column"], oracle["parent_column"])
        self.assertEqual(got["share"], oracle["share"])
        self.assertEqual(got["second_column"], oracle["second_column"])
        self.assertEqual(got["second_share"], oracle["second_share"])
        self.assertEqual(got["n_extreme"], oracle["n_extreme"])
        self.assertEqual(got["p"], oracle["p"])
        self.assertEqual(got["p"], (1 + oracle["n_extreme"]) / float(n_perm + 1))
        self.assertEqual(got["fraction_outside_unit_interval"], oracle["fraction"])
        self.assertFalse(got["zero_column"])

    def test_percentile_nearest_rank(self):
        from qbar.parentshare import parent_share_ci
        doc = parent_share_ci.__doc__ or ""
        self.assertIn("nearest-rank", doc)
        self.assertIn("ceil(B * alpha / 2)", doc)
        self.assertIn("ceil(B * (1 - alpha / 2))", doc)
        self.assertIn("B * alpha / 2 < 1", doc)
        got = parent_share_ci(list(range(100)), 0.05)
        self.assertEqual(got["ci_low"], 2.0)
        self.assertEqual(got["ci_high"], 97.0)
        self.assertEqual(got["n_boot"], 100)
        self.assertEqual(got["alpha"], 0.05)
        small = parent_share_ci(list(range(10)), 0.05)
        self.assertEqual(small["ci_low"], "NA")
        self.assertEqual(small["ci_high"], "NA")
        self.assertEqual(small["n_boot"], 10)
        # B * alpha / 2 == 1 is not the NA case.
        edge = parent_share_ci(list(range(40)), 0.05)
        self.assertEqual(edge["ci_low"], 0.0)
        self.assertEqual(edge["ci_high"], 38.0)
        with self.assertRaises(SystemExit) as ctx_zero:
            parent_share_ci([0.0, 1.0], 0)
        self.assertEqual(
            str(ctx_zero.exception),
            "--parent-alpha must be greater than 0 and less than 1, got 0.0",
        )
        with self.assertRaises(SystemExit) as ctx_one:
            parent_share_ci([0.0, 1.0], 1)
        self.assertEqual(
            str(ctx_one.exception),
            "--parent-alpha must be greater than 0 and less than 1, got 1.0",
        )

    def test_zero_sum_of_squares_and_negative_seed(self):
        from qbar.parentshare import one_vs_two
        q_prev = np.zeros((4, 2))
        new_col = np.array([0.4, 0.3, 0.2, 0.1])
        mask = np.ones(4, dtype=bool)
        got = one_vs_two(q_prev, new_col, mask, 10, -1)
        self.assertFalse(got["zero_column"])
        self.assertEqual(got["parent_column"], 0)
        self.assertEqual(got["share"], 0.0)
        self.assertEqual(got["second_share"], 0.0)
        self.assertEqual(got["p"], "NA")
        self.assertEqual(got["fraction_outside_unit_interval"], "NA")
        zeros = one_vs_two(q_prev, np.zeros(4), mask, 5, -1)
        self.assertTrue(zeros["zero_column"])
        self.assertEqual(zeros["p"], "NA")
        self.assertEqual(zeros["share"], 0.0)
        self.assertEqual(zeros["parent_column"], "NA")
        lone = np.array([[1.0], [0.0], [1.0], [0.0]])
        one_col = one_vs_two(lone, np.array([1.0, 1.0, 0.0, 0.0]), mask, 5, -1)
        self.assertEqual(one_col["second_column"], "NA")
        self.assertEqual(one_col["p"], "NA")
        self.assertEqual(one_col["fraction_outside_unit_interval"], "NA")
        running = np.array([[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(SystemExit) as ctx:
            one_vs_two(running, np.array([0.2, 0.8]), np.ones(2, dtype=bool), 3, -1)
        self.assertEqual(
            str(ctx.exception),
            "seed must be an integer greater than or equal to 0, got -1",
        )
        with self.assertRaises(SystemExit) as ctx_n:
            one_vs_two(running, np.array([0.2, 0.8]), np.ones(2, dtype=bool), -2, 0)
        self.assertEqual(
            str(ctx_n.exception),
            "n_perm must be an integer greater than or equal to 0, got -2",
        )

    def test_bootstrap_indices_match_independent_draws(self):
        from qbar.bootstrap import bootstrap_support
        _q_prev, _new_col, q_new = _hand_block()
        q_prev = _hand_block()[0]
        q_by_k = {2: q_prev, 3: q_new}
        n_boot = 12
        seed = 3
        plain = bootstrap_support(q_by_k, "greedy", n_boot, seed)
        found = []
        recorded = bootstrap_support(q_by_k, "greedy", n_boot, seed, indices_out=found)
        self.assertEqual(plain, recorded)
        self.assertEqual(len(found), n_boot)
        rng = np.random.default_rng(seed)
        for got in found:
            expected = rng.integers(0, q_prev.shape[0], size=q_prev.shape[0])
            self.assertTrue(np.array_equal(got, expected))

    def _write_pair(self, tmp, q_prev, q_new):
        path_prev = os.path.join(tmp, "t.2.Q")
        path_new = os.path.join(tmp, "t.3.Q")
        np.savetxt(path_prev, q_prev, fmt="%.6f")
        np.savetxt(path_new, q_new, fmt="%.6f")
        ids = os.path.join(tmp, "ids.txt")
        with open(ids, "w", encoding="utf-8") as handle:
            handle.write("".join("s%d\n" % i for i in range(q_prev.shape[0])))
        return path_prev, path_new, ids, np.loadtxt(path_prev), np.loadtxt(path_new)

    def test_cli_errors(self):
        with self.assertRaises(SystemExit) as ctx_ci:
            qbar.main(["--q", "missing.Q", "--outdir", "o", "--parent-ci"])
        self.assertEqual(
            str(ctx_ci.exception),
            "--parent-ci requires --bootstrap greater than 0. Set --bootstrap.",
        )
        with self.assertRaises(SystemExit) as ctx_ci_zh:
            qbar.main([
                "--q", "missing.Q", "--outdir", "o", "--parent-ci", "--language", "zh",
            ])
        self.assertEqual(str(ctx_ci_zh.exception), "--parent-ci 需要设置 --bootstrap。")
        with self.assertRaises(SystemExit) as ctx_test:
            qbar.main(["--q", "missing.Q", "--outdir", "o", "--parent-test"])
        self.assertEqual(
            str(ctx_test.exception),
            "--parent-test requires --perm greater than 0. Set --perm.",
        )
        with self.assertRaises(SystemExit) as ctx_test_zh:
            qbar.main([
                "--q", "missing.Q", "--outdir", "o", "--parent-test", "--language", "zh",
            ])
        self.assertEqual(str(ctx_test_zh.exception), "--parent-test 需要设置 --perm。")
        with self.assertRaises(SystemExit) as ctx_alpha:
            qbar.main(["--q", "missing.Q", "--outdir", "o", "--parent-alpha", "0"])
        self.assertEqual(
            str(ctx_alpha.exception),
            "--parent-alpha must be greater than 0 and less than 1, got 0.0",
        )
        with self.assertRaises(SystemExit) as ctx_one:
            qbar.main(["--q", "missing.Q", "--outdir", "o", "--parent-alpha", "1"])
        self.assertEqual(
            str(ctx_one.exception),
            "--parent-alpha must be greater than 0 and less than 1, got 1.0",
        )
        with self.assertRaises(SystemExit) as ctx_alpha_zh:
            qbar.main([
                "--q", "missing.Q", "--outdir", "o", "--parent-alpha", "0", "--language", "zh",
            ])
        self.assertEqual(
            str(ctx_alpha_zh.exception),
            "--parent-alpha 必须大于 0 且小于 1，收到 0.0",
        )
        with self.assertRaises(SystemExit) as ctx_null:
            qbar.main([
                "--q", "missing.Q", "--outdir", "o", "--parent-test", "--perm", "4",
            ])
        message = str(ctx_null.exception)
        self.assertIn("--perm requires --perm-null", message)
        self.assertLess(message.find("rows"), message.find("column"))

    def test_zero_column_row_and_header(self):
        q_prev, _new_col, q_good = _hand_block()
        q_zero = np.column_stack([q_prev, np.zeros(4)])
        mask = np.ones(4, dtype=bool)
        perm = _brute_greedy_perm(q_prev, q_zero, mask)
        self.assertTrue(np.all(q_zero[:, perm[-1]] == 0.0))
        with tempfile.TemporaryDirectory() as tmp:
            path_prev, path_new, ids, _loaded_prev, _loaded_new = self._write_pair(
                tmp, q_prev, q_zero,
            )
            out = os.path.join(tmp, "out")
            qbar.main([
                "--q", path_prev, path_new, "--ids", ids, "--outdir", out,
                "--bootstrap", "4", "--parent-ci",
                "--perm", "4", "--perm-null", "rows", "--parent-test",
            ])
            path = os.path.join(out, "parent_share_ci.tsv")
            with open(path, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(lines[0], _PARENT_HEADER)
            self.assertEqual(
                lines[1],
                "3\tC3\tNA\t0.000000\tNA\tNA\tNA\tNA\tNA\tNA\tzero_column\tNA\tNA",
            )
            good_prev, good_new, good_ids, loaded_prev, loaded_new = self._write_pair(
                tmp, q_prev, q_good,
            )
            both = os.path.join(tmp, "both")
            n_boot = 40
            n_perm = 15
            alpha = 0.05
            seed = 0
            qbar.main([
                "--q", good_prev, good_new, "--ids", good_ids, "--outdir", both,
                "--bootstrap", str(n_boot), "--bootstrap-seed", str(seed), "--parent-ci",
                "--perm", str(n_perm), "--perm-seed", str(seed), "--perm-null", "rows",
                "--parent-test",
            ])
            with open(os.path.join(both, "parent_share_ci.tsv"), encoding="utf-8") as handle:
                body = handle.read().splitlines()
            self.assertEqual(body[0], _PARENT_HEADER)
            cells = body[1].split("\t")
            self.assertEqual(len(cells), 13)
            greedy = _brute_greedy_perm(loaded_prev, loaded_new, mask)
            new_col = loaded_new[:, greedy[-1]]
            oracle = _oracle_residual(loaded_prev, new_col, mask, n_perm, seed)
            self.assertEqual(oracle["parent_column"], 0)
            self.assertEqual(oracle["share"], 1.0)
            self.assertEqual(oracle["second_share"], 0.0)
            self.assertEqual(cells[0], "3")
            self.assertEqual(cells[1], "C3")
            self.assertEqual(cells[2], "C1")
            self.assertEqual(cells[3], "1.000000")
            self.assertEqual(cells[8], "C2")
            self.assertEqual(cells[9], "0.000000")
            self.assertEqual(cells[6], "0.050000")
            self.assertEqual(cells[7], str(n_boot))
            self.assertEqual(cells[10], "%.6f" % oracle["p"])
            self.assertEqual(cells[11], str(n_perm))
            self.assertEqual(cells[12], "%.6f" % oracle["fraction"])
            rng = np.random.default_rng(seed)
            series = []
            for _draw in range(n_boot):
                idx = rng.integers(0, loaded_prev.shape[0], size=loaded_prev.shape[0])
                series.append(_oracle_resampled_share(
                    loaded_prev, new_col, mask, idx, oracle["parent_column"],
                ))
            low, high = _oracle_nearest_rank(series, alpha)
            self.assertNotEqual(low, "NA")
            self.assertEqual(cells[4], "%.6f" % low)
            self.assertEqual(cells[5], "%.6f" % high)
            with open(os.path.join(both, "match_support.tsv"), encoding="utf-8") as handle:
                support_header = handle.readline().rstrip("\n").split("\t")
            self.assertNotIn("p_one_parent", support_header)
            self.assertIn("n_perm", support_header)

    def test_off_part_is_na_and_default_has_no_file(self):
        q_prev, _new_col, q_new = _hand_block()
        with tempfile.TemporaryDirectory() as tmp:
            path_prev, path_new, ids, loaded_prev, loaded_new = self._write_pair(
                tmp, q_prev, q_new,
            )
            base = ["--q", path_prev, path_new, "--ids", ids]
            plain = os.path.join(tmp, "plain")
            qbar.main(base + ["--outdir", plain, "--bootstrap", "5", "--perm", "5", "--perm-null", "rows"])
            self.assertFalse(os.path.exists(os.path.join(plain, "parent_share_ci.tsv")))
            self.assertTrue(os.path.exists(os.path.join(plain, "match_support.tsv")))
            ci_only = os.path.join(tmp, "ci")
            n_boot = 40
            qbar.main(base + [
                "--outdir", ci_only, "--bootstrap", str(n_boot), "--bootstrap-seed", "0",
                "--parent-ci",
            ])
            with open(os.path.join(ci_only, "parent_share_ci.tsv"), encoding="utf-8") as handle:
                ci_cells = handle.read().splitlines()[1].split("\t")
            self.assertEqual(ci_cells[10:], ["NA", "NA", "NA"])
            self.assertEqual(ci_cells[6], "0.050000")
            self.assertEqual(ci_cells[7], str(n_boot))
            self.assertNotEqual(ci_cells[4], "NA")
            self.assertEqual(ci_cells[3], "1.000000")
            self.assertEqual(ci_cells[8], "C2")
            test_only = os.path.join(tmp, "test")
            n_perm = 15
            qbar.main(base + [
                "--outdir", test_only, "--perm", str(n_perm), "--perm-seed", "0",
                "--perm-null", "rows", "--parent-test",
            ])
            with open(os.path.join(test_only, "parent_share_ci.tsv"), encoding="utf-8") as handle:
                test_cells = handle.read().splitlines()[1].split("\t")
            self.assertEqual(test_cells[4:8], ["NA", "NA", "NA", "NA"])
            self.assertNotEqual(test_cells[10], "NA")
            self.assertEqual(test_cells[11], str(n_perm))
            self.assertNotEqual(test_cells[12], "NA")
            mask = np.ones(loaded_prev.shape[0], dtype=bool)
            greedy = _brute_greedy_perm(loaded_prev, loaded_new, mask)
            oracle = _oracle_residual(loaded_prev, loaded_new[:, greedy[-1]], mask, n_perm, 0)
            self.assertEqual(test_cells[10], "%.6f" % oracle["p"])
            boot_only = os.path.join(tmp, "boot")
            qbar.main(base + ["--outdir", boot_only, "--bootstrap", str(n_boot), "--bootstrap-seed", "0"])
            with open(os.path.join(ci_only, "match_support.tsv"), "rb") as handle:
                flagged = handle.read()
            with open(os.path.join(boot_only, "match_support.tsv"), "rb") as handle:
                plain_support = handle.read()
            self.assertEqual(flagged, plain_support)
            with open(os.path.join(ci_only, "order.tsv"), "rb") as handle:
                flagged_order = handle.read()
            with open(os.path.join(boot_only, "order.tsv"), "rb") as handle:
                plain_order = handle.read()
            self.assertEqual(flagged_order, plain_order)
            self.assertFalse(os.path.exists(os.path.join(boot_only, "parent_share_ci.tsv")))
            single = os.path.join(tmp, "single")
            qbar.main([
                "--q", path_prev, "--ids", ids, "--outdir", single,
                "--bootstrap", "3", "--parent-ci",
                "--perm", "3", "--perm-null", "column", "--parent-test",
            ])
            self.assertFalse(os.path.exists(os.path.join(single, "parent_share_ci.tsv")))
            self.assertFalse(os.path.exists(os.path.join(single, "match_support.tsv")))
            no_align = os.path.join(tmp, "noalign")
            qbar.main(base + [
                "--outdir", no_align, "--no-align",
                "--bootstrap", "3", "--parent-ci",
            ])
            self.assertFalse(os.path.exists(os.path.join(no_align, "parent_share_ci.tsv")))


class LowConfidenceTests(unittest.TestCase):
    def test_hand_ten_matches(self):
        from qbar.lowconf import score_matches
        # pred_low, truth_wrong. Counted by hand, not by a second scorer.
        # T T tp, T T tp, T F fp, F T fn, F T fn, then five F F tn.
        pred = [True, True, True, False, False, False, False, False, False, False]
        truth = [True, True, False, True, True, False, False, False, False, False]
        hand_tp = 2
        hand_fp = 1
        hand_fn = 2
        hand_tn = 5
        self.assertEqual(hand_tp + hand_fp + hand_fn + hand_tn, 10)
        self.assertEqual(sum(1 for item in pred if item is True), 3)
        self.assertEqual(sum(1 for item in truth if item is True), 4)
        got = score_matches(pred, truth)
        self.assertEqual(list(got), ["tp", "fp", "fn", "tn", "precision", "recall"])
        self.assertIs(type(got["tp"]), int)
        self.assertIs(type(got["fp"]), int)
        self.assertIs(type(got["fn"]), int)
        self.assertIs(type(got["tn"]), int)
        self.assertEqual(got["tp"], hand_tp)
        self.assertEqual(got["fp"], hand_fp)
        self.assertEqual(got["fn"], hand_fn)
        self.assertEqual(got["tn"], hand_tn)
        self.assertIsInstance(got["precision"], float)
        self.assertIsInstance(got["recall"], float)
        self.assertEqual(got["precision"], hand_tp / (hand_tp + hand_fp))
        self.assertEqual(got["recall"], hand_tp / (hand_tp + hand_fn))
        self.assertEqual(got["precision"], 2 / 3)
        self.assertEqual(got["recall"], 1 / 2)
        got_np = score_matches(np.array(pred), np.array(truth))
        self.assertEqual(got_np, got)

    def test_zero_denominators_are_none(self):
        from qbar.lowconf import score_matches
        # No flagged match: tp + fp = 0, so precision is None.
        # One truly wrong match is not flagged: recall is 0 / 1.
        no_flag = score_matches([False, False], [True, False])
        self.assertEqual((no_flag["tp"], no_flag["fp"], no_flag["fn"], no_flag["tn"]), (0, 0, 1, 1))
        self.assertIsNone(no_flag["precision"])
        self.assertEqual(no_flag["recall"], 0 / 1)
        # No truly wrong match: tp + fn = 0, so recall is None.
        # One flag is a false positive: precision is 0 / 1.
        no_wrong = score_matches([True, False], [False, False])
        self.assertEqual((no_wrong["tp"], no_wrong["fp"], no_wrong["fn"], no_wrong["tn"]), (0, 1, 0, 1))
        self.assertIsNone(no_wrong["recall"])
        self.assertEqual(no_wrong["precision"], 0 / 1)
        # Both denominators are 0.
        neither = score_matches([False], [False])
        self.assertEqual((neither["tp"], neither["fp"], neither["fn"], neither["tn"]), (0, 0, 0, 1))
        self.assertIsNone(neither["precision"])
        self.assertIsNone(neither["recall"])
        empty = score_matches([], [])
        self.assertEqual((empty["tp"], empty["fp"], empty["fn"], empty["tn"]), (0, 0, 0, 0))
        self.assertIsNone(empty["precision"])
        self.assertIsNone(empty["recall"])

    def test_length_mismatch_and_non_bool_are_errors(self):
        from qbar.lowconf import score_matches
        with self.assertRaises(SystemExit) as mismatch:
            score_matches([True, False], [True])
        self.assertEqual(
            str(mismatch.exception),
            "score_matches needs equal-length boolean sequences, got 2 and 1",
        )
        with self.assertRaises(SystemExit) as mismatch_zh:
            score_matches([True], [True, False], language="zh")
        self.assertEqual(
            str(mismatch_zh.exception),
            "score_matches 需要等长布尔序列，收到 1 和 2",
        )
        with self.assertRaises(SystemExit) as bad:
            score_matches([1, 0], [True, False])
        self.assertEqual(str(bad.exception), "score_matches needs boolean values, got 1")
        with self.assertRaises(SystemExit) as bad_zh:
            score_matches([True, False], [0, 1], language="zh")
        self.assertEqual(str(bad_zh.exception), "score_matches 需要布尔值，收到 0")

    def test_report_low_values_stay_fixed(self):
        self.assertEqual(qbar.REPORT_LOW, {
            "greedy": 0.5,
            "hungarian": 0.5,
            "pong": 0.8,
            "jaccard": 0.5,
        })
        self.assertEqual(set(qbar.REPORT_LOW), {"greedy", "hungarian", "pong", "jaccard"})

    def test_reader_missing_column_and_bad_number(self):
        from qbar.lowconf import read_low_confidence_table
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "missing.tsv")
            with open(missing, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("method\tcut\tprecision\trecall\tn_matches\n")
                handle.write("greedy\t0.5\t0.67\t0.5\t10\n")
            with self.assertRaises(SystemExit) as missing_en:
                read_low_confidence_table(missing)
            self.assertEqual(
                str(missing_en.exception),
                "--low-confidence-table is missing columns: split",
            )
            with self.assertRaises(SystemExit) as missing_zh:
                read_low_confidence_table(missing, language="zh")
            self.assertEqual(
                str(missing_zh.exception),
                "--low-confidence-table 缺少列：split",
            )
            bad = os.path.join(tmp, "bad.tsv")
            with open(bad, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("method\tcut\tprecision\trecall\tn_matches\tsplit\n")
                handle.write("greedy\t0.5\tabc\t0.5\t10\theld-out\n")
            with self.assertRaises(SystemExit) as bad_en:
                read_low_confidence_table(bad)
            self.assertEqual(
                str(bad_en.exception),
                "--low-confidence-table row 1 column precision is not a number: abc",
            )
            with self.assertRaises(SystemExit) as bad_zh:
                read_low_confidence_table(bad, language="zh")
            self.assertEqual(
                str(bad_zh.exception),
                "--low-confidence-table 第 1 行的 precision 不是数字：abc",
            )

    def test_help_defaults_and_column_names(self):
        parser = qbar.build_parser()
        flag = _cli_flag(parser, "--low-confidence-table")
        self.assertIsNone(flag.default)
        help_s = flag.help or ""
        self.assertTrue(all(ord(ch) < 128 for ch in help_s))
        self.assertNotIn("\u2013", help_s)
        self.assertNotIn("\u2014", help_s)
        self.assertNotIn("recommended", help_s.lower())
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertIsNone(args.low_confidence_table)
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        zh = qbar.build_parser(language="zh")
        zh_help = _cli_flag(zh, "--low-confidence-table").help or ""
        self.assertNotEqual(zh_help, help_s)
        self.assertIn("低置信", zh_help)
        self.assertNotIn("\u2013", zh_help)
        self.assertNotIn("\u2014", zh_help)

    def _pair(self, tmp):
        q2 = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        q3 = np.array([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ])
        path2 = os.path.join(tmp, "t.2.Q")
        path3 = os.path.join(tmp, "t.3.Q")
        np.savetxt(path2, q2, fmt="%.6f")
        np.savetxt(path3, q3, fmt="%.6f")
        ids = os.path.join(tmp, "ids.txt")
        with open(ids, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("s0\ns1\ns2\ns3\n")
        return path2, path3, ids

    def _table(self, path, body):
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(body)
            if not body.endswith("\n"):
                handle.write("\n")

    def test_cli_copies_active_method_rows_and_keeps_prefix(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from qbar.lowconf import read_low_confidence_table
        with tempfile.TemporaryDirectory() as tmp:
            path2, path3, ids = self._pair(tmp)
            table = os.path.join(tmp, "scores.tsv")
            self._table(table, "\n".join([
                "split\tmethod\tcut\tprecision\trecall\tn_matches\tnote",
                "held-out\tgreedy\t0.5\t0.666667\t0.5\t10\tmade-up",
                "training\tgreedy\t0.8\tNA\t0.25\t8\tmade-up",
                "held-out\thungarian\t0.5\t0.5\t0.5\t4\tmade-up",
            ]))
            parsed = read_low_confidence_table(table)
            self.assertEqual(
                [row["method"] for row in parsed],
                ["greedy", "greedy", "hungarian"],
            )
            self.assertEqual(list(parsed[0]), [
                "method", "cut", "precision", "recall", "n_matches", "split",
            ])
            self.assertEqual(parsed[1]["precision"], "NA")
            self.assertNotIn("note", parsed[0])
            base = ["--q", path2, path3, "--ids", ids, "--align-method", "greedy"]
            plain = os.path.join(tmp, "plain")
            copied = os.path.join(tmp, "copied")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                qbar.main(base + ["--align-report", "--outdir", plain])
                qbar.main(base + [
                    "--align-report", "--low-confidence-table", table, "--outdir", copied,
                ])
            with open(os.path.join(plain, "align_report.txt"), "rb") as handle:
                before = handle.read()
            with open(os.path.join(copied, "align_report.txt"), "rb") as handle:
                after = handle.read()
            self.assertTrue(after.startswith(before))
            self.assertGreater(len(after), len(before))
            suffix = after[len(before):]
            self.assertEqual(suffix.decode("utf-8"), "\n".join([
                "",
                "Low-confidence table",
                "Copied rows for this align method. These rows do not change the low-confidence cut used above.",
                "method\tcut\tprecision\trecall\tn_matches\tsplit",
                "greedy\t0.5\t0.666667\t0.5\t10\theld-out",
                "greedy\t0.8\tNA\t0.25\t8\ttraining",
                "",
            ]))
            self.assertNotIn(b"hungarian", suffix)
            self.assertNotIn(b"made-up", suffix)
            self.assertNotIn(b"recommended", after.lower())
            self.assertNotIn(b"Low-confidence table", before)
            self.assertIn(b"low confidence: similarity < 0.5\n", before)
            with open(os.path.join(plain, "align_report.tsv"), "rb") as handle:
                plain_tsv = handle.read()
            with open(os.path.join(copied, "align_report.tsv"), "rb") as handle:
                copied_tsv = handle.read()
            self.assertEqual(copied_tsv, plain_tsv)
            header = plain_tsv.decode("utf-8").splitlines()[0].split("\t")
            idx = header.index("low_confidence")
            lows = [line.split("\t")[idx] for line in plain_tsv.decode("utf-8").splitlines()[1:]]
            self.assertTrue(lows)
            self.assertTrue(all(item in ("yes", "no", "NA") for item in lows))
            self.assertEqual(qbar.REPORT_LOW["greedy"], 0.5)
            low_dir = os.path.join(tmp, "explicit")
            low_plain = os.path.join(tmp, "explicit-plain")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                qbar.main(base + [
                    "--align-report", "--align-report-low", "0.2", "--outdir", low_plain,
                ])
                qbar.main(base + [
                    "--align-report", "--align-report-low", "0.2",
                    "--low-confidence-table", table, "--outdir", low_dir,
                ])
            with open(os.path.join(low_plain, "align_report.txt"), "rb") as handle:
                low_before = handle.read()
            with open(os.path.join(low_dir, "align_report.txt"), "rb") as handle:
                low_after = handle.read()
            self.assertTrue(low_after.startswith(low_before))
            self.assertIn(b"low confidence: similarity < 0.2\n", low_before)
            self.assertEqual(qbar.REPORT_LOW, {
                "greedy": 0.5, "hungarian": 0.5, "pong": 0.8, "jaccard": 0.5,
            })

    def test_missing_method_warns_and_adds_no_block(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        with tempfile.TemporaryDirectory() as tmp:
            path2, path3, ids = self._pair(tmp)
            table = os.path.join(tmp, "hungarian-only.tsv")
            self._table(table, "\n".join([
                "method\tcut\tprecision\trecall\tn_matches\tsplit",
                "hungarian\t0.5\t0.5\t0.5\t4\theld-out",
            ]))
            base = ["--q", path2, path3, "--ids", ids]
            plain = os.path.join(tmp, "plain")
            missing = os.path.join(tmp, "missing")
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                qbar.main(base + ["--align-report", "--outdir", plain])
                qbar.main(base + [
                    "--align-report", "--low-confidence-table", table,
                    "--align-method", "greedy", "--outdir", missing,
                ])
            self.assertEqual(
                err.getvalue().strip(),
                "Warning: --low-confidence-table has no rows for method greedy. The low-confidence cut is unchanged.",
            )
            with open(os.path.join(plain, "align_report.txt"), "rb") as handle:
                before = handle.read()
            with open(os.path.join(missing, "align_report.txt"), "rb") as handle:
                after = handle.read()
            self.assertEqual(after, before)
            self.assertNotIn(b"Low-confidence table", after)
            with open(os.path.join(plain, "align_report.tsv"), "rb") as handle:
                plain_tsv = handle.read()
            with open(os.path.join(missing, "align_report.tsv"), "rb") as handle:
                missing_tsv = handle.read()
            self.assertEqual(missing_tsv, plain_tsv)
            err_zh = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err_zh):
                qbar.main(base + [
                    "--align-report", "--low-confidence-table", table,
                    "--align-method", "greedy", "--language", "zh",
                    "--outdir", os.path.join(tmp, "zh"),
                ])
            self.assertEqual(
                err_zh.getvalue().strip(),
                "注意：--low-confidence-table 没有方法 greedy 的行。低置信阈值不变。",
            )

    def test_bom_table_is_accepted_and_copied(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        with tempfile.TemporaryDirectory() as tmp:
            path2, path3, ids = self._pair(tmp)
            table = os.path.join(tmp, "bom.tsv")
            body = "\n".join([
                "method\tcut\tprecision\trecall\tn_matches\tsplit",
                "greedy\t0.5\t0.67\t0.5\t10\theld-out",
                "",
            ])
            with open(table, "wb") as handle:
                handle.write(b"\xef\xbb\xbf" + body.encode("utf-8"))
            out = os.path.join(tmp, "out")
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                qbar.main([
                    "--q", path2, path3, "--ids", ids, "--align-method", "greedy",
                    "--align-report", "--low-confidence-table", table, "--outdir", out,
                ])
            self.assertEqual(err.getvalue(), "")
            with open(os.path.join(out, "align_report.txt"), encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn(
                "Copied rows for this align method. These rows do not change the low-confidence cut used above.",
                text,
            )
            self.assertIn("greedy\t0.5\t0.67\t0.5\t10\theld-out\n", text)
            self.assertNotIn("\ufeff", text)

    def test_table_without_align_report_warns(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        with tempfile.TemporaryDirectory() as tmp:
            path2, path3, ids = self._pair(tmp)
            table = os.path.join(tmp, "scores.tsv")
            self._table(table, "\n".join([
                "method\tcut\tprecision\trecall\tn_matches\tsplit",
                "greedy\t0.5\t0.67\t0.5\t10\theld-out",
            ]))
            base = ["--q", path2, path3, "--ids", ids]
            err = io.StringIO()
            out = os.path.join(tmp, "unused")
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                qbar.main(base + ["--low-confidence-table", table, "--outdir", out])
            self.assertEqual(
                err.getvalue().strip(),
                "Warning: --low-confidence-table is unused without --align-report.",
            )
            self.assertFalse(os.path.exists(os.path.join(out, "align_report.txt")))
            err_zh = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err_zh):
                qbar.main(base + [
                    "--low-confidence-table", table, "--language", "zh",
                    "--outdir", os.path.join(tmp, "unused-zh"),
                ])
            self.assertEqual(
                err_zh.getvalue().strip(),
                "注意：没有 --align-report 时不使用 --low-confidence-table。",
            )
            err_single = io.StringIO()
            single = os.path.join(tmp, "single")
            with redirect_stdout(io.StringIO()), redirect_stderr(err_single):
                qbar.main([
                    "--q", path2, "--ids", ids, "--align-report",
                    "--low-confidence-table", table, "--outdir", single,
                ])
            self.assertEqual(
                err_single.getvalue().strip(),
                "Warning: --low-confidence-table is unused because this run wrote no alignment report.",
            )
            self.assertFalse(os.path.exists(os.path.join(single, "align_report.txt")))


def _pdf_without_dates(path):
    """Drop Pillow CreationDate and ModDate, matching tools/compare_outputs.py."""
    import re
    with open(path, "rb") as handle:
        data = handle.read()
    return re.compile(br"/(?:CreationDate|ModDate)[ \t]+\([^)\r\n]*\)").sub(b"", data)


def _hex_rgb(text):
    h = text.strip().lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


class ClusterFlowTests(unittest.TestCase):
    def _indicators(self):
        return np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ])

    def _run(self, prev, new, weight="share", meta=None, method="greedy", **kwargs):
        from qbar.flow import cluster_flow
        prev = np.asarray(prev, dtype=float)
        new = np.asarray(new, dtype=float)
        if meta is None:
            meta = {3: {"mask": np.ones(prev.shape[0], dtype=bool)}}
        return cluster_flow(
            {2: prev, 3: new}, meta, method, weight, **kwargs,
        )

    def test_flow_module_has_no_module_level_pil_import(self):
        import inspect
        import qbar.flow as flow
        from qbar.plot_static import write_cluster_flow_plot
        with open(flow.__file__, encoding="utf-8") as handle:
            blob = handle.read()
        for line in blob.splitlines():
            self.assertFalse(line.startswith("import PIL"))
            self.assertFalse(line.startswith("from PIL"))
        blob += inspect.getsource(write_cluster_flow_plot)
        self.assertNotIn("\u2013", blob)
        self.assertNotIn("\u2014", blob)
        self.assertNotIn("descent", blob.lower())
        self.assertNotIn("genealogy", blob.lower())
        self.assertIn("membership weight", inspect.getsource(write_cluster_flow_plot))

    def test_help_defaults_and_column_names(self):
        parser = qbar.build_parser()
        flow_flag = _cli_flag(parser, "--cluster-flow")
        weight_flag = _cli_flag(parser, "--flow-weight")
        self.assertEqual(flow_flag.default, "none")
        self.assertEqual(weight_flag.default, "share")
        self.assertEqual(list(flow_flag.choices), ["none", "sankey"])
        self.assertEqual(list(weight_flag.choices), ["share", "jaccard"])
        for flag in (flow_flag, weight_flag):
            help_s = flag.help or ""
            self.assertTrue(all(ord(ch) < 128 for ch in help_s))
            self.assertNotIn("\u2013", help_s)
            self.assertNotIn("\u2014", help_s)
            self.assertNotIn("descent", help_s.lower())
            self.assertNotIn("genealogy", help_s.lower())
        self.assertIn("membership weight", flow_flag.help)
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertEqual(args.cluster_flow, "none")
        self.assertEqual(args.flow_weight, "share")
        self.assertEqual(args.id_col, "analysis_IID")
        self.assertEqual(args.group_col, "Dong_Grp")
        zh = qbar.build_parser(language="zh")
        zh_help = _cli_flag(zh, "--cluster-flow").help or ""
        self.assertNotEqual(zh_help, flow_flag.help)
        self.assertIn("成员权重", zh_help)
        self.assertNotIn("\u2013", zh_help)
        self.assertNotIn("\u2014", zh_help)

    def test_block_column_one_edge_weight_one(self):
        # Two blocks. Previous columns are indicators.
        # New column (0.7, 0.7, 0, 0). Denominator 0.7+0.7+0+0 = 1.4.
        # Column 0 numerator 0.7*1 + 0.7*1 + 0*0 + 0*0 = 1.4.
        # Column 1 numerator 0.7*0 + 0.7*0 + 0*1 + 0*1 = 0.
        # Shares (1, 0). One edge of weight 1.
        from qbar.flow import FLOW_COLUMNS, write_cluster_flow_tsv
        num0 = 0.7 * 1 + 0.7 * 1 + 0 * 0 + 0 * 0
        num1 = 0.7 * 0 + 0.7 * 0 + 0 * 1 + 0 * 1
        den = 0.7 + 0.7 + 0 + 0
        self.assertEqual(num0 / den, 1.0)
        self.assertEqual(num1 / den, 0.0)
        new = np.array([[0.7], [0.7], [0.0], [0.0]])
        edges = self._run(self._indicators(), new)
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["col_from"], "C1")
        self.assertEqual(edges[0]["col_to"], "C1")
        self.assertEqual(edges[0]["weight"], 1.0)
        self.assertEqual(edges[0]["weight_definition"], "share")
        self.assertEqual(edges[0]["method"], "greedy")
        self.assertEqual(edges[0]["low_confidence"], "NA")
        self.assertEqual(edges[0]["K_from"], 2)
        self.assertEqual(edges[0]["K_to"], 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cluster_flow.tsv")
            write_cluster_flow_tsv(path, edges)
            with open(path, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
        self.assertEqual(lines[0], "\t".join(FLOW_COLUMNS))
        self.assertEqual(lines[1], "2\tC1\t3\tC1\t1.000000\tshare\tgreedy\tNA")
        self.assertEqual(len(lines), 2)

    def test_half_column_two_edges_of_weight_half(self):
        # (0.5, 0, 0.5, 0) on the same indicators.
        # num0 = 0.5*1 + 0*1 + 0.5*0 + 0*1 = 0.5
        # num1 = 0.5*0 + 0*0 + 0.5*1 + 0*1 = 0.5
        # den = 1. Two edges, 0.5 and 0.5. This is also a tie: both stay.
        num0 = 0.5 * 1 + 0 * 1 + 0.5 * 0 + 0 * 1
        num1 = 0.5 * 0 + 0 * 0 + 0.5 * 1 + 0 * 1
        den = 0.5 + 0 + 0.5 + 0
        self.assertEqual(num0 / den, 0.5)
        self.assertEqual(num1 / den, 0.5)
        self.assertEqual(num0 / den + num1 / den, 1.0)
        new = np.array([[0.5], [0.0], [0.5], [0.0]])
        edges = self._run(self._indicators(), new)
        self.assertEqual(len(edges), 2)
        self.assertEqual([edge["col_from"] for edge in edges], ["C1", "C2"])
        self.assertEqual([edge["weight"] for edge in edges], [0.5, 0.5])
        self.assertEqual(sum(edge["weight"] for edge in edges), 1.0)
        # Previous masked rows are indicators, so each sums to 1.
        self.assertTrue(np.all(self._indicators().sum(axis=1) == 1.0))

    def test_destination_weights_sum_to_parent_shares(self):
        # Previous rows are [0.4, 0.4], which sum to 0.8, not 1.
        # New column is 1 on four rows. Denominator 4.
        # Each source numerator is 4 * 1 * 0.4. Each share is 0.4.
        # Edge weights sum to 0.8, the sum of the shares.
        prev = np.array([[0.4, 0.4]] * 4)
        new = np.array([[1.0]] * 4)
        num = 4 * 1.0 * 0.4
        den = 4 * 1.0
        share = num / den
        self.assertAlmostEqual(share + share, 0.8, places=6)
        edges = self._run(prev, new)
        self.assertEqual(len(edges), 2)
        self.assertAlmostEqual(sum(edge["weight"] for edge in edges), share + share, places=6)
        self.assertAlmostEqual(edges[0]["weight"], share, places=6)
        self.assertAlmostEqual(edges[1]["weight"], share, places=6)

    def test_merge_is_two_edges(self):
        # One source carries weight 1 on two destination columns.
        # Those are two edges. They are not collapsed to one parent.
        prev = np.array([[1.0, 0.0]] * 4)
        new = np.array([[0.7, 0.3]] * 4)
        # dest 0: numerator 4 * 0.7 * 1, denominator 4 * 0.7, share 1 on C1.
        # dest 1: numerator 4 * 0.3 * 1, denominator 4 * 0.3, share 1 on C1.
        self.assertEqual((4 * 0.7 * 1) / (4 * 0.7), 1.0)
        self.assertEqual((4 * 0.3 * 1) / (4 * 0.3), 1.0)
        edges = self._run(prev, new)
        self.assertEqual(len(edges), 2)
        self.assertEqual([edge["col_from"] for edge in edges], ["C1", "C1"])
        self.assertEqual([edge["col_to"] for edge in edges], ["C1", "C2"])
        self.assertEqual([edge["weight"] for edge in edges], [1.0, 1.0])

    def test_tie_keeps_both_edges(self):
        # Equal shares 0.5 and 0.5. The lower index is not used to drop C2.
        new = np.array([[0.5], [0.0], [0.5], [0.0]])
        edges = self._run(self._indicators(), new)
        self.assertEqual({edge["col_from"] for edge in edges}, {"C1", "C2"})
        self.assertEqual(len(edges), 2)
        self.assertNotEqual(len(edges), 1)

    def test_zero_column_has_no_edges(self):
        # A zero destination column emits no edges.
        # The second column sums to 0. The first is the block column of weight 1.
        new = np.array([
            [0.7, 0.0],
            [0.7, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ])
        edges = self._run(self._indicators(), new, weight="share")
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["col_to"], "C1")
        self.assertEqual(edges[0]["weight"], 1.0)
        self.assertFalse(any(edge["col_to"] == "C2" for edge in edges))
        # All-zero matrix. Dominant argmax would put every tied zero on
        # column 0, so a Jaccard without the zero-column rule would be
        # positive. Both weights emit nothing.
        zeros = np.zeros((4, 2))
        self.assertEqual(self._run(self._indicators(), zeros, weight="share"), [])
        self.assertEqual(self._run(self._indicators(), zeros, weight="jaccard"), [])

    def test_jaccard_matches_hand_sets(self):
        # Dominant member sets, lowest index on a tie. No call to jaccard_matrix.
        # prev C1 {0,1,4} C2 {2,3}
        # new  C1 {0,4}   C2 {1,2,3}
        # C1->C1 = |{0,4}| / |{0,1,4}| = 2/3
        # C1->C2 = |{1}| / |{0,1,2,3,4}| = 1/5
        # C2->C1 = 0
        # C2->C2 = |{2,3}| / |{1,2,3}| = 2/3
        prev = np.array([
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ])
        new = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ])

        def dominant(row):
            best_i = 0
            best_v = row[0]
            for i in range(1, len(row)):
                if row[i] > best_v:
                    best_v = row[i]
                    best_i = i
            return best_i

        prev_sets = [set(), set()]
        new_sets = [set(), set()]
        for i, row in enumerate(prev.tolist()):
            prev_sets[dominant(row)].add(i)
        for i, row in enumerate(new.tolist()):
            new_sets[dominant(row)].add(i)
        self.assertEqual(prev_sets, [{0, 1, 4}, {2, 3}])
        self.assertEqual(new_sets, [{0, 4}, {1, 2, 3}])
        hand = {}
        for s, a in enumerate(prev_sets):
            for c, b in enumerate(new_sets):
                union = a | b
                if not union:
                    hand[(s, c)] = 0.0
                else:
                    hand[(s, c)] = len(a & b) / len(union)
        self.assertEqual(hand[(0, 0)], 2.0 / 3.0)
        self.assertEqual(hand[(0, 1)], 1.0 / 5.0)
        self.assertEqual(hand[(1, 0)], 0.0)
        self.assertEqual(hand[(1, 1)], 2.0 / 3.0)
        edges = self._run(prev, new, weight="jaccard")
        got = {(edge["col_from"], edge["col_to"]): edge["weight"] for edge in edges}
        self.assertEqual(set(got), {("C1", "C1"), ("C1", "C2"), ("C2", "C2")})
        self.assertEqual(got[("C1", "C1")], 2.0 / 3.0)
        self.assertEqual(got[("C1", "C2")], 1.0 / 5.0)
        self.assertEqual(got[("C2", "C2")], 2.0 / 3.0)
        self.assertTrue(all(edge["weight_definition"] == "jaccard" for edge in edges))
        from qbar.flow import write_cluster_flow_tsv
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cluster_flow.tsv")
            write_cluster_flow_tsv(path, edges)
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
        self.assertIn("0.666667", text)
        self.assertIn("0.200000", text)

    def test_jaccard_set_and_cut_change_the_edges(self):
        # One row [0.6, 0.6]. Dominant keeps column 0, so one edge of weight 1.
        # Threshold 0.5 keeps both columns, so four edges of weight 1.
        # Threshold 0.7 keeps neither, so no edges.
        row = np.array([[0.6, 0.6]])
        dominant = self._run(row, row, weight="jaccard", jaccard_set="dominant", jaccard_cut=0.5)
        self.assertEqual(len(dominant), 1)
        self.assertEqual(dominant[0]["col_from"], "C1")
        self.assertEqual(dominant[0]["col_to"], "C1")
        self.assertEqual(dominant[0]["weight"], 1.0)
        wide = self._run(row, row, weight="jaccard", jaccard_set="threshold", jaccard_cut=0.5)
        self.assertEqual(len(wide), 4)
        self.assertTrue(all(edge["weight"] == 1.0 for edge in wide))
        high = self._run(row, row, weight="jaccard", jaccard_set="threshold", jaccard_cut=0.7)
        self.assertEqual(high, [])

    def test_mask_uses_the_report_rows(self):
        # Mask keeps the first block only. (0.5, 0) over indicators is all column 0.
        # num0 = 0.5 * 1, den = 0.5, share 1. The second block is outside the mask.
        new = np.array([[0.5], [0.0], [0.5], [0.0]])
        meta = {3: {"mask": np.array([True, True, False, False])}}
        num0 = 0.5 * 1 + 0 * 1
        den = 0.5 + 0
        self.assertEqual(num0 / den, 1.0)
        edges = self._run(self._indicators(), new, meta=meta)
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["col_from"], "C1")
        self.assertEqual(edges[0]["weight"], 1.0)

    def test_low_confidence_follows_the_destination_column(self):
        prev = np.array([[1.0, 0.0]] * 4)
        new = np.array([[0.7, 0.3]] * 4)
        report_rows = [
            {"K_to": 2, "column": "C1", "low_confidence": "yes"},
            {"K_to": 3, "column": "C1", "low_confidence": "no"},
            {"K_to": 3, "column": "C1", "low_confidence": "yes"},
            {"K_to": 3, "column": "C2", "low_confidence": "NA"},
        ]
        edges = self._run(prev, new, report_rows=report_rows)
        by_dest = {edge["col_to"]: edge["low_confidence"] for edge in edges}
        self.assertEqual(by_dest["C1"], "no")
        self.assertEqual(by_dest["C2"], "NA")
        plain = self._run(prev, new)
        self.assertTrue(all(edge["low_confidence"] == "NA" for edge in plain))

    def test_gap_matches_align_qs(self):
        from qbar.flow import cluster_flow
        from qbar.messages import text as msg
        prev = self._indicators()
        new = np.zeros((4, 4))
        aligned = {2: prev, 4: new}
        with self.assertRaises(SystemExit) as got:
            cluster_flow(aligned, {}, "greedy", "share")
        with self.assertRaises(SystemExit) as align:
            qbar.align_qs(
                {2: prev, 4: np.zeros((4, 4))},
                ["A", "A", "A", "A"], "", "all", [], 0.75, True,
            )
        self.assertEqual(got.exception.code, align.exception.code)
        self.assertEqual(got.exception.code, msg("k_gap", "en", k=3))
        with self.assertRaises(SystemExit) as zh:
            cluster_flow(aligned, {}, "greedy", "share", language="zh")
        self.assertEqual(zh.exception.code, msg("k_gap", "zh", k=3))
        self.assertEqual(cluster_flow({2: prev}, {}, "greedy", "share"), [])

    def test_flow_weight_without_sankey_is_an_error(self):
        with self.assertRaises(SystemExit) as ctx:
            qbar.main([
                "--q", "x.Q", "--outdir", "o", "--flow-weight", "jaccard",
            ])
        self.assertEqual(
            ctx.exception.code,
            "--flow-weight jaccard requires --cluster-flow sankey.",
        )
        with self.assertRaises(SystemExit) as zh:
            qbar.main([
                "--q", "x.Q", "--outdir", "o", "--language", "zh",
                "--flow-weight", "jaccard",
            ])
        self.assertEqual(
            zh.exception.code,
            "--flow-weight jaccard 需要 --cluster-flow sankey。",
        )

    def _write_q(self, directory):
        path2 = os.path.join(directory, "t.2.Q")
        path3 = os.path.join(directory, "t.3.Q")
        np.savetxt(path2, self._indicators(), fmt="%.6f")
        np.savetxt(path3, [
            [0.3, 0.0, 0.7],
            [0.3, 0.0, 0.7],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ], fmt="%.6f")
        ids = os.path.join(directory, "ids.txt")
        with open(ids, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("s0\ns1\ns2\ns3\n")
        return path2, path3, ids

    def test_cli_sankey_files_and_default_writes_none(self):
        from qbar.plot_static import FLOW_CANVAS, FLOW_FIGURE_TITLE
        header = (
            "K_from\tcol_from\tK_to\tcol_to\tweight\t"
            "weight_definition\tmethod\tlow_confidence"
        )
        # The 0.3 and 0.7 columns both have Pearson 1 with previous C1.
        # Smaller mean squared difference keeps the 0.7 column as aligned C1
        # and leaves the 0.3 column as the new C3.
        # C1 (0.7, 0.7, 0, 0): all of the mass is on previous C1, weight 1.
        # C2 (0, 0, 1, 1): all of the mass is on previous C2, weight 1.
        # C3 (0.3, 0.3, 0, 0): all of the mass is on previous C1, weight 1.
        # With --align-report, matched C1 and C2 are similarity 1, so "no".
        # C3 is the new column, so the report flag is NA.
        den1 = 0.3 + 0.3 + 0 + 0
        self.assertEqual((0.3 + 0.3) / den1, 1.0)
        self.assertEqual((1.0 + 1.0) / (1.0 + 1.0), 1.0)
        self.assertEqual((0.7 + 0.7) / (0.7 + 0.7), 1.0)
        expected = [
            "2\tC1\t3\tC1\t1.000000\tshare\tgreedy\tno",
            "2\tC2\t3\tC2\t1.000000\tshare\tgreedy\tno",
            "2\tC1\t3\tC3\t1.000000\tshare\tgreedy\tNA",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path2, path3, ids = self._write_q(tmp)
            base = ["--q", path2, path3, "--ids", ids, "--align-report"]
            out_a = os.path.join(tmp, "a")
            out_b = os.path.join(tmp, "b")
            sankey = base + ["--cluster-flow", "sankey", "--flow-weight", "share"]
            self.assertEqual(qbar.main(sankey + ["--outdir", out_a]), 0)
            self.assertEqual(qbar.main(sankey + ["--outdir", out_b]), 0)
            tsv_a = os.path.join(out_a, "cluster_flow.tsv")
            with open(tsv_a, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(lines[0], header)
            self.assertEqual(lines[1:], expected)
            with open(tsv_a, "rb") as handle:
                tsv_bytes_a = handle.read()
            with open(os.path.join(out_b, "cluster_flow.tsv"), "rb") as handle:
                tsv_bytes_b = handle.read()
            self.assertEqual(tsv_bytes_a, tsv_bytes_b)
            png_a = os.path.join(out_a, "cluster_flow.png")
            png_b = os.path.join(out_b, "cluster_flow.png")
            pdf_a = os.path.join(out_a, "cluster_flow.pdf")
            pdf_b = os.path.join(out_b, "cluster_flow.pdf")
            with open(png_a, "rb") as handle:
                png_bytes_a = handle.read()
            with open(png_b, "rb") as handle:
                png_bytes_b = handle.read()
            self.assertEqual(png_bytes_a, png_bytes_b)
            self.assertEqual(_pdf_without_dates(pdf_a), _pdf_without_dates(pdf_b))
            with open(pdf_a, "rb") as handle:
                self.assertTrue(handle.read().startswith(b"%PDF"))
            # cluster_flow.html is absent unless --html is also set.
            for name in ("cluster_flow.html",):
                self.assertFalse(os.path.exists(os.path.join(out_a, name)))
            with Image.open(png_a) as img:
                self.assertEqual(img.size, FLOW_CANVAS)
                arr = np.asarray(img.convert("RGB"))
            colours = []
            for k in (2, 3):
                with open(os.path.join(out_a, "perm_K%d.tsv" % k), encoding="utf-8") as handle:
                    next(handle)
                    for line in handle:
                        colours.append(_hex_rgb(line.split("\t")[2]))
            for rgb in colours:
                self.assertTrue(
                    (arr == np.array(rgb)).all(axis=2).any(),
                    "missing bar colour %s" % (rgb,),
                )
            self.assertEqual(FLOW_FIGURE_TITLE, "membership weight")
            plain = os.path.join(tmp, "plain")
            self.assertEqual(qbar.main(base + [
                "--cluster-flow", "none", "--flow-weight", "share", "--outdir", plain,
            ]), 0)
            for name in (
                "cluster_flow.tsv", "cluster_flow.png", "cluster_flow.pdf",
                "cluster_flow.html",
            ):
                self.assertFalse(os.path.exists(os.path.join(plain, name)))
            jac = os.path.join(tmp, "jac")
            self.assertEqual(qbar.main(base + [
                "--cluster-flow", "sankey", "--flow-weight", "jaccard",
                "--outdir", jac,
            ]), 0)
            with open(os.path.join(jac, "cluster_flow.tsv"), encoding="utf-8") as handle:
                jac_lines = handle.read().splitlines()
            self.assertEqual(jac_lines[0], header)
            # Dominant sets after the L2 tie-break:
            # previous C1 {0,1}, C2 {2,3}
            # new C1 {0,1} (0.7 beats 0.3), C2 {2,3}, C3 empty
            # C1->C1 = 2/2 = 1, C2->C2 = 2/2 = 1. The empty column has no edge.
            self.assertEqual(jac_lines[1:], [
                "2\tC1\t3\tC1\t1.000000\tjaccard\tgreedy\tno",
                "2\tC2\t3\tC2\t1.000000\tjaccard\tgreedy\tno",
            ])

    def test_masked_band_is_half_the_node_height(self):
        # Four rows. Previous columns are indicators.
        # New column (1, 0, 1, 0). Mask keeps the first two rows.
        # Masked C1 numerator 1*1 + 0*1 = 1. Denominator 1+0 = 1. Weight 1.
        # C2 numerator is 0. One edge.
        # All-row sum 1+0+1+0 = 2. N_all = 4. Mean = 1/2.
        # Masked sum 1+0 = 1.
        # Thickness = 1 * 1 / 4 * scale. Node height = (1/2) * scale.
        # Those are 10 and 20 when scale is 40, so the band is half the node.
        new = np.array([[1.0], [0.0], [1.0], [0.0]])
        meta = {3: {"mask": np.array([True, True, False, False])}}
        num0 = 1.0 * 1.0 + 0.0 * 1.0
        den = 1.0 + 0.0
        self.assertEqual(num0 / den, 1.0)
        edges = self._run(self._indicators(), new, meta=meta)
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["col_from"], "C1")
        self.assertEqual(edges[0]["col_to"], "C1")
        self.assertEqual(edges[0]["weight"], 1.0)
        self.assertEqual(edges[0]["dest_masked_sum"], 1.0)
        from qbar.plot_static import flow_band_thickness
        scale = 40.0
        thick = flow_band_thickness(edges[0]["weight"], 1.0, 4, scale)
        self.assertEqual(thick, 10.0)
        self.assertEqual(thick, 20.0 / 2.0)
        # Every row used: masked sum is 2, so thickness equals the node height.
        self.assertEqual(flow_band_thickness(1.0, 2.0, 4, scale), 20.0)

    def test_no_align_with_sankey_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path2, path3, ids = self._write_q(tmp)
            with self.assertRaises(SystemExit) as ctx:
                qbar.main([
                    "--q", path2, path3, "--ids", ids, "--no-align",
                    "--cluster-flow", "sankey",
                    "--outdir", os.path.join(tmp, "out"),
                ])
            self.assertEqual(
                ctx.exception.code,
                "--cluster-flow sankey needs alignment across K; remove --no-align.",
            )
            with self.assertRaises(SystemExit) as zh:
                qbar.main([
                    "--q", path2, path3, "--ids", ids, "--no-align",
                    "--cluster-flow", "sankey", "--language", "zh",
                    "--outdir", os.path.join(tmp, "zh"),
                ])
            self.assertEqual(
                zh.exception.code,
                "--cluster-flow sankey 需要跨 K 对齐；去掉 --no-align。",
            )

    def test_no_align_gap_still_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path2 = os.path.join(tmp, "t.2.Q")
            path4 = os.path.join(tmp, "t.4.Q")
            np.savetxt(path2, self._indicators(), fmt="%.6f")
            np.savetxt(path4, np.full((4, 4), 0.25), fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("s0\ns1\ns2\ns3\n")
            with self.assertRaises(SystemExit) as ctx:
                qbar.main([
                    "--q", path2, path4, "--ids", ids, "--no-align",
                    "--cluster-flow", "sankey", "--outdir", os.path.join(tmp, "out"),
                ])
            self.assertEqual(
                ctx.exception.code,
                "Cross-K alignment requires consecutive K. Missing K=3",
            )

    def _check_flow_script(self, html_path):
        import shutil
        node = shutil.which("node")
        if not node:
            return
        harness = "\n".join([
            'var fs = require("fs");',
            'var assert = require("assert");',
            'var html = fs.readFileSync(process.argv[2], "utf8");',
            "function grab(id) {",
            "  var needle = 'id=\"' + id + '\">';",
            "  var start = html.indexOf(needle) + needle.length;",
            "  var end = html.indexOf('</script>', start);",
            "  return html.slice(start, end);",
            "}",
            'var data = JSON.parse(grab("qbar-flow-data"));',
            'var src = grab("qbar-flow-draw");',
            'var api = new Function(src + "\\nreturn {flowLinkIndexAt: flowLinkIndexAt, flowCurvePoint: flowCurvePoint, flowNodeBox: flowNodeBox, flowTooltip: flowTooltip};")();',
            "var edge = data.edges[0];",
            "var from = api.flowNodeBox(data, edge.K_from, edge.col_from);",
            "var to = api.flowNodeBox(data, edge.K_to, edge.col_to);",
            "assert.ok(from);",
            "assert.ok(to);",
            "var c1 = api.flowNodeBox(data, edge.K_from, \"C1\");",
            "var c2 = api.flowNodeBox(data, edge.K_from, \"C2\");",
            "assert.ok(c1.y > c2.y);",
            "var mid = api.flowCurvePoint(from, to, 0.5);",
            "assert.strictEqual(api.flowLinkIndexAt(data, mid.x, mid.y), 0);",
            "assert.strictEqual(api.flowLinkIndexAt(data, 0, 0), -1);",
            "var tip = api.flowTooltip(edge);",
            "assert.ok(tip.indexOf(\"K_from: \" + edge.K_from) >= 0);",
            "assert.ok(tip.indexOf(\"col_from: \" + edge.col_from) >= 0);",
            "assert.ok(tip.indexOf(\"K_to: \" + edge.K_to) >= 0);",
            "assert.ok(tip.indexOf(\"col_to: \" + edge.col_to) >= 0);",
            "assert.ok(tip.indexOf(\"weight: \") >= 0);",
            "assert.ok(tip.indexOf(\"weight_definition: \" + edge.weight_definition) >= 0);",
            "assert.ok(tip.indexOf(\"method: \" + edge.method) >= 0);",
            "assert.ok(tip.indexOf(\"low_confidence: \" + edge.low_confidence) >= 0);",
            "assert.strictEqual(tip.indexOf(\"innerHTML\"), -1);",
            "",
        ])
        with open(html_path, encoding="utf-8") as handle:
            script = _html_script(handle.read(), "qbar-flow-draw")
        folder = os.path.dirname(html_path)
        script_path = os.path.join(folder, "flow-draw.js")
        harness_path = os.path.join(folder, "flow-hit.js")
        with open(script_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(script)
        with open(harness_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(harness)
        checked = subprocess.run(
            [node, "--check", script_path],
            capture_output=True,
            text=True,
        )
        self.assertEqual(checked.returncode, 0, checked.stderr)
        ran = subprocess.run(
            [node, harness_path, html_path],
            capture_output=True,
            text=True,
        )
        self.assertEqual(ran.returncode, 0, ran.stderr + ran.stdout)

    def test_cluster_flow_html_requires_both_flags(self):
        import json
        from qbar.html_panel import flow_script, round_q, write_cluster_flow_html
        script = flow_script()
        self.assertNotIn("http", script.lower())
        self.assertNotIn("//", script)
        self.assertNotIn("innerHTML", script)
        self.assertIn("textContent", script)
        self.assertIn("function flowLinkIndexAt", script)
        help_s = _cli_flag(qbar.build_parser(), "--cluster-flow").help or ""
        self.assertIn("cluster_flow.html", help_s)
        self.assertIn("--html", help_s)
        zh_help = _cli_flag(qbar.build_parser(language="zh"), "--cluster-flow").help or ""
        self.assertIn("cluster_flow.html", zh_help)
        nasty = '</script><b>"&'
        with tempfile.TemporaryDirectory() as tmp:
            first = os.path.join(tmp, "a.html")
            second = os.path.join(tmp, "b.html")
            edges = [{
                "K_from": 2,
                "col_from": nasty,
                "K_to": 3,
                "col_to": "C1",
                "weight": 2.0 / 3.0,
                "weight_definition": "share",
                "method": nasty,
                "low_confidence": "NA",
                "dest_masked_sum": 9.5,
            }]
            hexes = {2: ["#112233", "#445566"], 3: ["#778899"]}
            write_cluster_flow_html(first, edges, hexes)
            write_cluster_flow_html(second, edges, hexes)
            with open(first, "rb") as handle:
                blob_a = handle.read()
            with open(second, "rb") as handle:
                blob_b = handle.read()
            self.assertEqual(blob_a, blob_b)
            html = blob_a.decode("utf-8")
            self.assertNotIn("http://", html.lower())
            self.assertNotIn("https://", html.lower())
            self.assertNotIn("</script><b>", html)
            self.assertEqual(html.count("</script>"), 2)
            self.assertNotIn("dest_masked_sum", html)
            _assert_html_offline(self, html)
            payload = json.loads(_html_script(html, "qbar-flow-data").strip())
            edge = payload["edges"][0]
            self.assertEqual(edge["col_from"], nasty)
            self.assertEqual(edge["method"], nasty)
            self.assertEqual(edge["col_to"], "C1")
            self.assertEqual(edge["weight"], round_q(2.0 / 3.0))
            self.assertEqual("%.6f" % edge["weight"], "0.666667")
            self.assertEqual(list(edge), [
                "K_from", "col_from", "K_to", "col_to", "weight",
                "weight_definition", "method", "low_confidence",
            ])
        with tempfile.TemporaryDirectory() as tmp:
            path2, path3, ids = self._write_q(tmp)
            both_a = os.path.join(tmp, "both-a")
            both_b = os.path.join(tmp, "both-b")
            sankey_only = os.path.join(tmp, "sankey")
            html_only = os.path.join(tmp, "html-only")
            one = os.path.join(tmp, "one")
            base = ["--q", path2, path3, "--ids", ids, "--align-report"]
            both_cmd = base + ["--cluster-flow", "sankey", "--html"]
            args_a = qbar.build_parser().parse_args(both_cmd + ["--outdir", both_a])
            result_a = qbar.run(args_a, both_cmd + ["--outdir", both_a])
            args_b = qbar.build_parser().parse_args(both_cmd + ["--outdir", both_b])
            qbar.run(args_b, both_cmd + ["--outdir", both_b])
            html_a = os.path.join(both_a, "cluster_flow.html")
            html_b = os.path.join(both_b, "cluster_flow.html")
            self.assertTrue(os.path.isfile(html_a))
            self.assertIn(html_a, result_a.paths)
            self.assertTrue(os.path.isfile(os.path.join(both_a, "panel.html")))
            self.assertTrue(os.path.isfile(os.path.join(both_a, "cluster_flow.tsv")))
            with open(html_a, "rb") as handle:
                raw_a = handle.read()
            with open(html_b, "rb") as handle:
                raw_b = handle.read()
            self.assertEqual(raw_a, raw_b)
            text = raw_a.decode("utf-8")
            self.assertNotIn("http://", text.lower())
            self.assertNotIn("https://", text.lower())
            _assert_html_offline(self, text)
            payload = json.loads(_html_script(text, "qbar-flow-data").strip())
            with open(os.path.join(both_a, "cluster_flow.tsv"), encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(lines[0].split("\t"), [
                "K_from", "col_from", "K_to", "col_to", "weight",
                "weight_definition", "method", "low_confidence",
            ])
            data_lines = lines[1:]
            self.assertEqual(len(payload["edges"]), len(data_lines))
            self.assertGreater(len(data_lines), 0)
            for got, line in zip(payload["edges"], data_lines):
                parts = line.split("\t")
                self.assertEqual(got["K_from"], int(parts[0]))
                self.assertEqual(got["col_from"], parts[1])
                self.assertEqual(got["K_to"], int(parts[2]))
                self.assertEqual(got["col_to"], parts[3])
                self.assertEqual("%.6f" % got["weight"], parts[4])
                self.assertEqual(got["weight"], round_q(float(parts[4])))
                self.assertEqual(got["weight_definition"], parts[5])
                self.assertEqual(got["method"], parts[6])
                self.assertEqual(got["low_confidence"], parts[7])
            for column in payload["columns"]:
                k = column["k"]
                with open(os.path.join(both_a, "perm_K%d.tsv" % k), encoding="utf-8") as handle:
                    perm_lines = handle.read().splitlines()
                perm_hex = [line.split("\t")[2] for line in perm_lines[1:]]
                self.assertEqual(column["hex"], perm_hex)
                self.assertEqual(
                    column["names"],
                    ["C%d" % (index + 1) for index in range(k)],
                )
            self._check_flow_script(html_a)
            self.assertEqual(qbar.main(base + [
                "--cluster-flow", "sankey", "--outdir", sankey_only,
            ]), 0)
            self.assertFalse(os.path.exists(os.path.join(sankey_only, "cluster_flow.html")))
            self.assertTrue(os.path.isfile(os.path.join(sankey_only, "cluster_flow.tsv")))
            self.assertEqual(qbar.main(base + ["--html", "--outdir", html_only]), 0)
            self.assertTrue(os.path.isfile(os.path.join(html_only, "panel.html")))
            self.assertFalse(os.path.exists(os.path.join(html_only, "cluster_flow.html")))
            self.assertFalse(os.path.exists(os.path.join(html_only, "cluster_flow.tsv")))
            self.assertEqual(qbar.main([
                "--q", path2, "--ids", ids, "--cluster-flow", "sankey", "--html",
                "--outdir", one,
            ]), 0)
            one_html = os.path.join(one, "cluster_flow.html")
            self.assertTrue(os.path.isfile(one_html))
            with open(one_html, encoding="utf-8") as handle:
                one_payload = json.loads(_html_script(handle.read(), "qbar-flow-data").strip())
            self.assertEqual(one_payload["edges"], [])
            self.assertEqual([column["k"] for column in one_payload["columns"]], [2])


class GlobalHclustTests(unittest.TestCase):
    def _fixed_q(self):
        # 6 by 3, written here. No constant row, so correlation does not jitter.
        q = np.array([
            [0.70, 0.20, 0.10],
            [0.65, 0.25, 0.10],
            [0.10, 0.20, 0.70],
            [0.15, 0.15, 0.70],
            [0.40, 0.40, 0.20],
            [0.20, 0.70, 0.10],
        ], dtype=float)
        self.assertTrue(np.all(q.std(axis=1) > 0))
        return q

    def _write_q(self, tmp, q, groups=None, name=None):
        q = np.asarray(q, dtype=float)
        if name is None:
            name = "t.%d.Q" % q.shape[1]
        path = os.path.join(tmp, name)
        np.savetxt(path, q, fmt="%.6f")
        ids = os.path.join(tmp, "ids.txt")
        with open(ids, "w", encoding="utf-8", newline="\n") as handle:
            for i in range(len(q)):
                handle.write("s%02d\n" % i)
        cmd = ["--q", path, "--ids", ids]
        if groups is not None:
            gpath = os.path.join(tmp, "groups.tsv")
            with open(gpath, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("analysis_IID\tDong_Grp\n")
                for i, group in enumerate(groups):
                    handle.write("s%02d\t%s\n" % (i, group))
            cmd.extend(["--groups", gpath])
        return cmd

    def _order_from_tsv(self, path):
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        self.assertEqual(lines[0].split("\t"), ["rank", "iid", "group"])
        return [int(line.split("\t")[1][1:]) for line in lines[1:]]

    def _scipy_leaves(self, q, dist, link, olo):
        from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
        from scipy.spatial.distance import pdist
        z = linkage(np.asarray(q, dtype=float), method=link, metric=dist)
        if olo:
            z = optimal_leaf_ordering(z, pdist(np.asarray(q, dtype=float), metric=dist))
        return z, [int(x) for x in leaves_list(z)]

    def test_fixed_matrix_matches_scipy_with_and_without_olo(self):
        q = self._fixed_q()
        cases = (
            ("euclidean", "average", False),
            ("euclidean", "average", True),
            ("correlation", "average", False),
            ("correlation", "complete", True),
            ("euclidean", "ward", False),
        )
        for dist, link, olo in cases:
            _z, want = self._scipy_leaves(q, dist, link, olo)
            self.assertEqual(qbar.hclust_order(q, dist, link, olo=olo), want)
            self.assertEqual(qbar.linkage_matrix(q, dist, link, olo=olo).shape, (5, 4))
            got = qbar.linkage_matrix(q, dist, link, olo=olo)
            self.assertTrue(np.allclose(got, _z))
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._write_q(tmp, q)
            out = os.path.join(tmp, "out")
            qbar.main(cmd + [
                "--order-mode", "global-hclust",
                "--hclust-dist", "euclidean",
                "--hclust-linkage", "average",
                "--outdir", out,
            ])
            _z, want = self._scipy_leaves(q, "euclidean", "average", False)
            self.assertEqual(self._order_from_tsv(os.path.join(out, "order.tsv")), want)
            out_olo = os.path.join(tmp, "olo")
            qbar.main(cmd + [
                "--order-mode", "global-hclust",
                "--hclust-dist", "euclidean",
                "--hclust-linkage", "average",
                "--hclust-olo",
                "--outdir", out_olo,
            ])
            _z, want_olo = self._scipy_leaves(q, "euclidean", "average", True)
            self.assertEqual(self._order_from_tsv(os.path.join(out_olo, "order.tsv")), want_olo)

    def test_group_order_matches_hand_euclidean_means(self):
        # Two groups have a single merge, so the leaf order can stay the input
        # order. Three groups make the closest pair sit together.
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])
        c = np.array([0.9, 0.1, 0.0])
        dab = (1.0 - 0.0) ** 2 + (0.0 - 1.0) ** 2 + (0.0 - 0.0) ** 2
        dac = (1.0 - 0.9) ** 2 + (0.0 - 0.1) ** 2 + (0.0 - 0.0) ** 2
        dbc = (0.0 - 0.9) ** 2 + (1.0 - 0.1) ** 2 + (0.0 - 0.0) ** 2
        self.assertEqual(dab, 2.0)
        self.assertAlmostEqual(dac, 0.02)
        self.assertAlmostEqual(dbc, 1.62)
        self.assertLess(dac, dab)
        self.assertLess(dac, dbc)
        q = np.vstack([a, a, a, b, b, b, c, c, c])
        groups = ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
        got = qbar.group_hclust_order(q, groups, "euclidean", "average", False)
        labels = [groups[i] for i in got]
        spans = []
        for label in labels:
            if not spans or spans[-1] != label:
                spans.append(label)
        self.assertEqual(sorted(spans), ["A", "B", "C"])
        self.assertEqual(len(labels), 9)
        # Each group stays contiguous: three identical labels in a row.
        self.assertEqual(len(spans), 3)
        self.assertEqual(labels, [label for label in spans for _i in range(3)])
        # Closest means are A and C, so B is not between them.
        self.assertTrue(
            (spans[0] == "B" and set(spans[1:]) == {"A", "C"})
            or (spans[2] == "B" and set(spans[:2]) == {"A", "C"})
        )
        means = np.vstack([a, b, c])
        _z, leaves = self._scipy_leaves(means, "euclidean", "average", False)
        want = [["A", "B", "C"][i] for i in leaves]
        self.assertEqual(spans, want)
        # Rows inside a group stay in input order.
        for label, start in (("A", 0), ("B", 3), ("C", 6)):
            self.assertEqual([i for i in got if groups[i] == label], list(range(start, start + 3)))
        one = qbar.group_hclust_order(q[:3], ["A", "A", "A"], "euclidean", "average", False)
        self.assertEqual(one, [0, 1, 2])
        # Two groups: still contiguous. Record whether SciPy reorders them.
        two_q = np.vstack([a, a, a, c, c, c])
        two_groups = ["A", "A", "A", "C", "C", "C"]
        two = qbar.group_hclust_order(two_q, two_groups, "euclidean", "average", False)
        two_labels = []
        for label in (two_groups[i] for i in two):
            if not two_labels or two_labels[-1] != label:
                two_labels.append(label)
        self.assertEqual(len(two_labels), 2)
        _z2, two_leaves = self._scipy_leaves(np.vstack([a, c]), "euclidean", "average", False)
        self.assertEqual(two_labels, [["A", "C"][i] for i in two_leaves])

    def test_leaf_x_uses_renderer_left_margin(self):
        from qbar.plot_static import BAR_LEFT, sample_leaf_x
        self.assertEqual(BAR_LEFT, 56)
        n = 4
        bar_w = 400
        for i in range(n):
            self.assertEqual(
                sample_leaf_x(i, n, bar_w, BAR_LEFT),
                BAR_LEFT + (i + 0.5) * bar_w / n,
            )

    def test_dendrogram_height_and_leaf_columns(self):
        from PIL import Image
        from qbar.plot_static import (
            BAR_LEFT,
            DENDRO_PANEL_PX,
            dendrogram_panel_height,
            render,
        )
        q = np.array([
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=float)
        z, leaves = self._scipy_leaves(q, "euclidean", "average", False)
        self.assertEqual(qbar.hclust_order(q, "euclidean", "average"), leaves)
        rank_of = [0] * 4
        for rank, obs in enumerate(leaves):
            rank_of[obs] = rank
        spec = {"layers": [{"kind": "samples", "Z": z, "ranks": rank_of}]}
        self.assertEqual(DENDRO_PANEL_PX, 160)
        panel_h = dendrogram_panel_height(float(z[:, 2].max()))
        self.assertEqual(panel_h, 160)
        image = np.full((8, 4, 3), 255, dtype=np.uint8)
        rows = [{"k": 2, "image": image, "legend": [("#0072b2", "C1")]}]
        spans = [{"name": "A", "start": 0, "end": 4}]
        with tempfile.TemporaryDirectory() as tmp:
            plain = os.path.join(tmp, "plain.png")
            topped = os.path.join(tmp, "top.png")
            render(plain, rows, spans, 400, 40, "", dendrogram=None)
            render(topped, rows, spans, 400, 40, "", dendrogram=spec)
            with Image.open(plain) as base, Image.open(topped) as drawn:
                self.assertEqual(drawn.size[0], base.size[0])
                self.assertEqual(drawn.size[1], base.size[1] + panel_h)
                ink = (31, 41, 55)
                # title_h is 8 when the title is empty. Distance 0 is the bottom edge.
                y_bottom = 8 + panel_h
                for i in range(4):
                    x = int(round(BAR_LEFT + (i + 0.5) * 400 / 4))
                    column = [drawn.getpixel((x, y)) for y in range(8, y_bottom)]
                    self.assertIn(ink, column)

    def test_dendrogram_band_is_160_for_tall_and_short_trees(self):
        from PIL import Image
        from qbar.plot_static import dendrogram_distance_label, render
        image = np.full((8, 2, 3), 255, dtype=np.uint8)
        rows = [{"k": 2, "image": image, "legend": [("#0072b2", "C1")]}]
        spans = [
            {"name": "A", "start": 0, "end": 1},
            {"name": "B", "start": 1, "end": 2},
        ]
        self.assertEqual(dendrogram_distance_label(15.046), "max distance 15.046")
        self.assertEqual(dendrogram_distance_label(0.5), "max distance 0.500")
        self.assertEqual(dendrogram_distance_label(0), "max distance 0.000")

        def spec_for(distance, kind):
            z = np.array([[0.0, 1.0, float(distance), 2.0]])
            if kind == "samples":
                layer = {"kind": "samples", "Z": z, "ranks": [0, 1]}
            else:
                layer = {"kind": "groups", "Z": z, "spans": spans}
            return {"layers": [layer]}

        with tempfile.TemporaryDirectory() as tmp:
            plain = os.path.join(tmp, "plain.png")
            render(plain, rows, spans, 400, 40, "", dendrogram=None)
            with Image.open(plain) as base:
                base_w, base_h = base.size
            for distance in (15.0, 0.5):
                for kind in ("samples", "groups"):
                    path = os.path.join(tmp, "%s-%s.png" % (kind, distance))
                    render(path, rows, spans, 400, 40, "", dendrogram=spec_for(distance, kind))
                    with Image.open(path) as drawn:
                        self.assertEqual(drawn.size[0], base_w)
                        self.assertEqual(drawn.size[1] - base_h, 160)
            zero = os.path.join(tmp, "zero.png")
            render(zero, rows, spans, 400, 40, "", dendrogram=spec_for(0.0, "samples"))
            with Image.open(zero) as drawn:
                self.assertEqual(drawn.size[1] - base_h, 160)

    def test_byte_arithmetic_and_cap_resolution(self):
        self.assertEqual(qbar.pdist_nbytes(10000), 399960000)
        self.assertEqual(qbar.pdist_nbytes(100000), 39999600000)
        self.assertEqual(qbar.pdist_nbytes(10), 360)
        self.assertLess(360, 1000)
        # N=10 needs 360 bytes, so a cap of 1000 does not refuse.
        qbar.check_hclust_bytes(10, 1000)
        with self.assertRaises(SystemExit) as ctx:
            qbar.check_hclust_bytes(10, 100)
        self.assertIn("N=10", ctx.exception.code)
        self.assertIn("360", ctx.exception.code)
        self.assertIn("100", ctx.exception.code)
        self.assertIn("within-group", ctx.exception.code)
        self.assertIn("--hclust-pre dominant", ctx.exception.code)
        n = 40000
        nbytes = qbar.pdist_nbytes(n)
        self.assertGreater(nbytes, 4294967296)
        self.assertEqual(
            qbar.resolve_hclust_max_bytes(None, "global-hclust", "global"),
            4294967296,
        )
        self.assertEqual(
            qbar.resolve_hclust_max_bytes(None, "group-hclust", "between"),
            4294967296,
        )
        self.assertIsNone(qbar.resolve_hclust_max_bytes(None, "group-hclust", "within"))
        self.assertIsNone(qbar.resolve_hclust_max_bytes(None, "within", "within"))
        self.assertIsNone(qbar.resolve_hclust_max_bytes(None, "within", "global"))
        self.assertIsNone(qbar.resolve_hclust_max_bytes(0, "global-hclust", "global"))
        self.assertEqual(qbar.resolve_hclust_max_bytes(1000, "within", "within"), 1000)
        with self.assertRaises(SystemExit):
            qbar.resolve_hclust_max_bytes(-1, "within", "within")
        # Default cap refuses the all-rows vector and the between-group vector only.
        with self.assertRaises(SystemExit):
            qbar.check_hclust_bytes(n, qbar.resolve_hclust_max_bytes(None, "global-hclust", "global"))
        with self.assertRaises(SystemExit):
            qbar.check_hclust_bytes(n, qbar.resolve_hclust_max_bytes(None, "group-hclust", "between"))
        qbar.check_hclust_bytes(n, qbar.resolve_hclust_max_bytes(None, "group-hclust", "within"))
        qbar.check_hclust_bytes(n, qbar.resolve_hclust_max_bytes(None, "within", "within"))
        # A dominant block that is not every row is uncapped when the flag is omitted.
        self.assertIsNone(qbar.cap_for_tree(None, "global-hclust", "global", 10, n))
        self.assertEqual(qbar.cap_for_tree(None, "global-hclust", "global", n, n), 4294967296)
        self.assertEqual(qbar.cap_for_tree(100, "global-hclust", "global", 10, n), 100)

    def test_cap_refuses_before_any_output_file(self):
        q = np.full((10, 2), 0.5)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._write_q(tmp, q)
            out = os.path.join(tmp, "out")
            with self.assertRaises(SystemExit) as ctx:
                qbar.main(cmd + [
                    "--order-mode", "global-hclust",
                    "--hclust-max-bytes", "100",
                    "--outdir", out,
                ])
            self.assertIn("N=10", ctx.exception.code)
            self.assertIn("360", ctx.exception.code)
            self.assertIn("100", ctx.exception.code)
            self.assertFalse(os.path.exists(out))
            # 360 is not above 1000, so this cap runs and writes the linkage.
            ok = os.path.join(tmp, "ok")
            qbar.main(cmd + [
                "--order-mode", "global-hclust",
                "--hclust-max-bytes", "1000",
                "--outdir", ok,
            ])
            self.assertTrue(os.path.isfile(os.path.join(ok, "linkage_global.tsv")))
            negative = os.path.join(tmp, "neg")
            with self.assertRaises(SystemExit) as neg:
                qbar.main(cmd + [
                    "--order-mode", "global-hclust",
                    "--hclust-max-bytes", "-1",
                    "--outdir", negative,
                ])
            self.assertIn("0 or greater", neg.exception.code)
            self.assertFalse(os.path.exists(negative))
            # An explicit cap also applies inside --order-mode within.
            within = os.path.join(tmp, "within")
            with self.assertRaises(SystemExit) as wctx:
                qbar.main(cmd + [
                    "--order-mode", "within",
                    "--within", "hclust",
                    "--hclust-max-bytes", "100",
                    "--outdir", within,
                ])
            self.assertIn("360", wctx.exception.code)
            self.assertFalse(os.path.exists(within))

    def test_within_hclust_writes_no_linkage_and_matches_default(self):
        import hashlib
        import re
        q = self._fixed_q()
        date = re.compile(br"/(?:CreationDate|ModDate)[ \t]+\([^)\r\n]*\)")

        def digest(folder):
            found = []
            for dirpath, _dirs, files in os.walk(folder):
                for name in files:
                    full = os.path.join(dirpath, name)
                    rel = os.path.relpath(full, folder)
                    with open(full, "rb") as handle:
                        data = handle.read()
                    if name.lower().endswith(".pdf"):
                        data = date.sub(b"", data)
                    found.append((rel, hashlib.sha256(data).hexdigest()))
            return sorted(found)

        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._write_q(tmp, q)
            plain = os.path.join(tmp, "plain")
            flagged = os.path.join(tmp, "flagged")
            qbar.main(cmd + ["--within", "hclust", "--hclust-dist", "euclidean", "--outdir", plain])
            qbar.main(cmd + [
                "--within", "hclust",
                "--hclust-dist", "euclidean",
                "--order-mode", "within",
                "--group-order", "input",
                "--dendrogram", "none",
                "--outdir", flagged,
            ])
            # args.txt stores the command, so naming the default flags changes that file.
            plain_files = [item for item in digest(plain) if item[0] != "args.txt"]
            flagged_files = [item for item in digest(flagged) if item[0] != "args.txt"]
            self.assertEqual(plain_files, flagged_files)
            for folder in (plain, flagged):
                names = os.listdir(folder)
                self.assertFalse(any(name.startswith("linkage_") for name in names))

    def test_linkage_tsv_scipy_coding_and_index(self):
        q = self._fixed_q()
        groups = ["A", "A", "A", "B", "C", "C"]
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._write_q(tmp, q, groups)
            out = os.path.join(tmp, "out")
            qbar.main(cmd + [
                "--order-mode", "group-hclust",
                "--group-order", "hclust",
                "--within", "hclust",
                "--hclust-dist", "euclidean",
                "--hclust-linkage", "average",
                "--outdir", out,
            ])
            between = os.path.join(out, "linkage_between_groups.tsv")
            with open(between, encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(lines[0].split("\t"), ["row", "idx1", "idx2", "distance", "count"])
            means = np.vstack([
                q[0:3].mean(axis=0),
                q[3:4].mean(axis=0),
                q[4:6].mean(axis=0),
            ])
            z, _leaves = self._scipy_leaves(means, "euclidean", "average", False)
            self.assertEqual(len(lines), 1 + z.shape[0])
            for i, row in enumerate(z):
                fields = lines[i + 1].split("\t")
                self.assertEqual(fields, [
                    str(i),
                    str(int(round(float(row[0])))),
                    str(int(round(float(row[1])))),
                    "%.6f" % float(row[2]),
                    str(int(round(float(row[3])))),
                ])
            self.assertTrue(any(
                int(line.split("\t")[1]) >= 3 or int(line.split("\t")[2]) >= 3
                for line in lines[1:]
            ))
            self.assertNotIn("A", os.path.basename(between))
            with open(os.path.join(out, "linkage_index.tsv"), encoding="utf-8") as handle:
                index_lines = handle.read().splitlines()
            self.assertEqual(index_lines, ["index\tgroup", "1\tA", "2\tB", "3\tC"])
            self.assertTrue(os.path.isfile(os.path.join(out, "linkage_group_1.tsv")))
            self.assertFalse(os.path.isfile(os.path.join(out, "linkage_group_2.tsv")))
            self.assertTrue(os.path.isfile(os.path.join(out, "linkage_group_3.tsv")))
            with open(os.path.join(out, "linkage_group_1.tsv"), encoding="utf-8") as handle:
                group_lines = handle.read().splitlines()
            gz, _gleaves = self._scipy_leaves(q[0:3], "euclidean", "average", False)
            self.assertEqual(group_lines[0].split("\t"), ["row", "idx1", "idx2", "distance", "count"])
            self.assertEqual(len(group_lines), 1 + gz.shape[0])
            self.assertNotIn("linkage_global.tsv", os.listdir(out))
            # input group order is first appearance. B, A, B, A is not alphabetical.
            seen = np.array([
                [0.2, 0.8],
                [0.9, 0.1],
                [0.3, 0.7],
                [0.8, 0.2],
            ], dtype=float)
            seen_cmd = self._write_q(tmp, seen, ["B", "A", "B", "A"], name="seen.2.Q")
            first = os.path.join(tmp, "first")
            qbar.main(seen_cmd + [
                "--order-mode", "group-hclust",
                "--group-order", "input",
                "--within", "input",
                "--outdir", first,
            ])
            with open(os.path.join(first, "order.tsv"), encoding="utf-8") as handle:
                got_groups = [line.split("\t")[2] for line in handle.read().splitlines()[1:]]
            self.assertEqual(got_groups, ["B", "B", "A", "A"])
            self.assertFalse(os.path.exists(os.path.join(first, "linkage_between_groups.tsv")))
            self.assertFalse(os.path.exists(os.path.join(first, "linkage_index.tsv")))

    def test_dendrogram_top_errors_for_within_and_input_group_order(self):
        q = self._fixed_q()[:4]
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._write_q(tmp, q, ["A", "A", "B", "B"])
            out = os.path.join(tmp, "out")
            with self.assertRaises(SystemExit) as ctx:
                qbar.main(cmd + ["--dendrogram", "top", "--outdir", out])
            self.assertEqual(
                ctx.exception.code,
                "--dendrogram top needs --order-mode global-hclust, or --order-mode group-hclust with --group-order hclust.",
            )
            self.assertFalse(os.path.exists(out))
            with self.assertRaises(SystemExit) as zh:
                qbar.main(cmd + ["--dendrogram", "top", "--language", "zh", "--outdir", os.path.join(tmp, "zh")])
            self.assertIn("global-hclust", zh.exception.code)
            self.assertIn("group-hclust", zh.exception.code)
            with self.assertRaises(SystemExit) as grouped:
                qbar.main(cmd + [
                    "--order-mode", "group-hclust",
                    "--group-order", "input",
                    "--dendrogram", "top",
                    "--outdir", os.path.join(tmp, "input"),
                ])
            self.assertEqual(grouped.exception.code, ctx.exception.code)
            with self.assertRaises(SystemExit) as needs:
                qbar.main(cmd + ["--group-order", "hclust", "--outdir", os.path.join(tmp, "bad")])
            self.assertEqual(
                needs.exception.code,
                "--group-order hclust requires --order-mode group-hclust.",
            )
            self.assertFalse(os.path.exists(os.path.join(tmp, "input")))
            self.assertFalse(os.path.exists(os.path.join(tmp, "bad")))

    def test_help_defaults_are_ascii_and_columns_stay(self):
        parser = qbar.build_parser()
        self.assertEqual(_cli_flag(parser, "--order-mode").default, "within")
        self.assertEqual(_cli_flag(parser, "--group-order").default, "input")
        self.assertEqual(_cli_flag(parser, "--dendrogram").default, "none")
        self.assertIsNone(_cli_flag(parser, "--hclust-max-bytes").default)
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        for name in ("--order-mode", "--group-order", "--dendrogram", "--hclust-max-bytes"):
            help_s = _cli_flag(parser, name).help or ""
            self.assertTrue(all(ord(ch) < 128 for ch in help_s), name)
            self.assertNotIn("\u2013", help_s)
            self.assertNotIn("\u2014", help_s)
        import qbar.order as order_mod
        with open(order_mod.__file__, encoding="utf-8") as handle:
            blob = handle.read()
        for line in blob.splitlines():
            stripped = line.strip()
            self.assertFalse(stripped.startswith("import PIL"))
            self.assertFalse(stripped.startswith("from PIL"))
            self.assertFalse(stripped.startswith("import matplotlib"))
            self.assertFalse(stripped.startswith("from matplotlib"))

    def test_global_run_writes_linkage_and_taller_png(self):
        from PIL import Image
        q = self._fixed_q()
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._write_q(tmp, q, ["A", "B", "A", "B", "A", "B"])
            plain = os.path.join(tmp, "plain")
            topped = os.path.join(tmp, "top")
            qbar.main(cmd + ["--order-mode", "global-hclust", "--hclust-dist", "euclidean", "--outdir", plain])
            qbar.main(cmd + [
                "--order-mode", "global-hclust",
                "--hclust-dist", "euclidean",
                "--dendrogram", "top",
                "--outdir", topped,
            ])
            self.assertTrue(os.path.isfile(os.path.join(plain, "linkage_global.tsv")))
            self.assertFalse(any(name.startswith("linkage_group_") for name in os.listdir(plain)))
            with Image.open(os.path.join(plain, "bar_K3.png")) as base, Image.open(os.path.join(topped, "bar_K3.png")) as drawn:
                self.assertEqual(drawn.size[0], base.size[0])
                self.assertGreater(drawn.size[1], base.size[1])


class AutoGroupsTests(unittest.TestCase):
    SENTENCE = (
        "Groups derived from Q are for display and ordering. "
        "Using them as evidence for the same Q is circular."
    )

    def _hand(self):
        return np.array([
            [0.9, 0.1],
            [0.2, 0.8],
            [0.5, 0.5],
        ], dtype=float)

    def _write_case(self, tmp, rows, ids=None, groups=None, name=None):
        rows = np.asarray(rows, dtype=float)
        if ids is None:
            ids = ["s%02d" % i for i in range(len(rows))]
        if name is None:
            name = "t.%d.Q" % rows.shape[1]
        qpath = os.path.join(tmp, name)
        with open(qpath, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(" ".join("%.6f" % float(value) for value in row) + "\n")
        idpath = os.path.join(tmp, "ids.txt")
        with open(idpath, "w", encoding="utf-8", newline="\n") as handle:
            for iid in ids:
                handle.write(iid + "\n")
        cmd = ["--q", qpath, "--ids", idpath]
        if groups is not None:
            gpath = os.path.join(tmp, "groups.tsv")
            with open(gpath, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("analysis_IID\tDong_Grp\n")
                for iid, group in zip(ids, groups):
                    handle.write("%s\t%s\n" % (iid, group))
            cmd.extend(["--groups", gpath, "--id-col", "analysis_IID", "--group-col", "Dong_Grp"])
        return cmd, ids

    def _groups(self, rows):
        return [row[1] for row in rows]

    def test_help_defaults_are_ascii_and_id_columns_stay(self):
        parser = qbar.build_parser()
        self.assertEqual(_cli_flag(parser, "--auto-groups").default, "none")
        self.assertIsNone(_cli_flag(parser, "--auto-k").default)
        self.assertEqual(_cli_flag(parser, "--admix-cut").default, 0.5)
        self.assertIsNone(_cli_flag(parser, "--auto-g").default)
        self.assertEqual(_cli_flag(parser, "--auto-seed").default, 0)
        self.assertIsNone(_cli_flag(parser, "--pca").default)
        self.assertIsNone(_cli_flag(parser, "--pca-n").default)
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        for name in (
            "--auto-groups", "--auto-k", "--admix-cut", "--auto-g",
            "--auto-seed", "--pca", "--pca-n",
        ):
            help_s = _cli_flag(parser, name).help or ""
            self.assertTrue(all(ord(ch) < 128 for ch in help_s), name)
            self.assertNotIn("\u2013", help_s)
            self.assertNotIn("\u2014", help_s)
        import qbar.autogroups as auto_mod
        with open(auto_mod.__file__, encoding="utf-8") as handle:
            blob = handle.read()
        for line in blob.splitlines():
            stripped = line.strip()
            self.assertFalse(stripped.startswith("import PIL"))
            self.assertFalse(stripped.startswith("from PIL"))
            self.assertFalse(stripped.startswith("import matplotlib"))
        zh = qbar.build_parser(language="zh")
        self.assertNotEqual(
            _cli_flag(parser, "--auto-groups").help,
            _cli_flag(zh, "--auto-groups").help,
        )

    def test_major_and_strict_threshold_on_the_hand_matrix(self):
        from qbar.autogroups import auto_groups
        q = self._hand()
        ids = ["a", "b", "c"]
        major = auto_groups(q, ids, "major", k=2)
        self.assertEqual(self._groups(major), ["C1", "C2", "C1"])
        self.assertEqual(["%.6f" % row[4] for row in major], ["0.900000", "0.800000", "0.500000"])
        self.assertEqual([row[5] for row in major], ["C1", "C2", "C1"])
        at_half = auto_groups(q, ids, "threshold", cut=0.5, k=2)
        self.assertEqual(self._groups(at_half), ["C1", "C2", "C1"])
        self.assertNotIn("admixed", self._groups(at_half))
        at_six = auto_groups(q, ids, "threshold", cut=0.6, k=2)
        self.assertEqual(at_six[2][1], "admixed")
        self.assertEqual(at_six[0][1], "C1")
        self.assertEqual(at_six[1][1], "C2")
        self.assertEqual(at_six[2][5], "C1")
        # 0 is outside (0, 1]. 1 is inside, so a maximum of 1 is not admixed.
        with self.assertRaises(SystemExit) as low:
            auto_groups(q, ids, "threshold", cut=0, k=2)
        self.assertIn("above 0", low.exception.code)
        with self.assertRaises(SystemExit) as high:
            auto_groups(q, ids, "threshold", cut=1.5, k=2)
        self.assertIn("at most 1", high.exception.code)
        ones = np.array([[1.0, 0.0], [0.4, 0.6]], dtype=float)
        at_one = auto_groups(ones, ["a", "b"], "threshold", cut=1, k=2)
        self.assertEqual(self._groups(at_one), ["C1", "admixed"])

    def test_kmeans_seed_and_separated_blobs(self):
        from qbar.autogroups import auto_groups
        left = np.array([[0.0, 0.0], [0.1, -0.05], [-0.05, 0.1], [0.05, 0.05]], dtype=float)
        right = np.array([[10.0, 10.0], [10.2, 9.9], [9.8, 10.1], [10.05, 10.15]], dtype=float)
        data = np.vstack([left, right])
        ids = ["p%d" % i for i in range(len(data))]
        first = auto_groups(data, ids, "kmeans", g=2, seed=0, k=2)
        second = auto_groups(data, ids, "kmeans", g=2, seed=0, k=2)
        labels = self._groups(first)
        self.assertEqual(labels, self._groups(second))
        self.assertEqual(len(set(labels[:4])), 1)
        self.assertEqual(len(set(labels[4:])), 1)
        self.assertNotEqual(labels[0], labels[4])
        self.assertEqual(labels[0], "G1")
        self.assertEqual(labels[4], "G2")
        self.assertIn("restarts=10", first[0][3])
        self.assertIn("input=q", first[0][3])
        self.assertNotIn("whiten", first[0][3])

    def test_hclust_matches_scipy_fcluster_relabelled_in_the_test(self):
        from scipy.cluster.hierarchy import fcluster, linkage
        from qbar.autogroups import auto_groups
        q = np.array([
            [0.0, 0.0],
            [0.2, 0.1],
            [5.0, 5.0],
            [5.2, 4.8],
            [4.9, 5.1],
        ], dtype=float)
        ids = ["h%d" % i for i in range(len(q))]
        z = linkage(q, method="average", metric="euclidean")
        raw = [int(label) for label in fcluster(z, t=2, criterion="maxclust")]
        names = {}
        want = []
        next_id = 1
        for label in raw:
            if label not in names:
                names[label] = "G%d" % next_id
                next_id += 1
            want.append(names[label])
        self.assertEqual(len(set(want)), 2)
        got = auto_groups(
            q, ids, "hclust", g=2, dist="euclidean", link="average", olo=False, k=2,
        )
        self.assertEqual(self._groups(got), want)
        tied = np.array([[0.2, 0.8], [0.2, 0.8], [0.2, 0.8]], dtype=float)
        with self.assertRaises(SystemExit) as ctx:
            auto_groups(tied, ["a", "b", "c"], "hclust", g=2, dist="euclidean", link="average", k=2)
        self.assertIn("1", ctx.exception.code)
        self.assertIn("2", ctx.exception.code)
        self.assertIn("maxclust", ctx.exception.code)

    def test_hclust_pre_ignored_warns(self):
        from contextlib import redirect_stderr
        from io import StringIO
        q = np.array([
            [0.95, 0.05],
            [0.90, 0.10],
            [0.10, 0.90],
            [0.05, 0.95],
            [0.08, 0.92],
        ], dtype=float)
        flags = [
            "--auto-groups", "hclust", "--auto-g", "2",
            "--hclust-dist", "euclidean", "--hclust-linkage", "average",
        ]
        english = (
            "Warning: --hclust-pre is not used by --auto-groups hclust. "
            "The tree uses every row."
        )
        chinese = "注意：--auto-groups hclust 不使用 --hclust-pre。树使用全部行。"
        with tempfile.TemporaryDirectory() as tmp:
            cmd, _ids = self._write_case(tmp, q)
            out = os.path.join(tmp, "pre")
            buf = StringIO()
            with redirect_stderr(buf):
                qbar.main(cmd + flags + ["--hclust-pre", "dominant", "--outdir", out])
            self.assertEqual(buf.getvalue().strip(), english)
            with open(os.path.join(out, "groups_auto.tsv"), encoding="utf-8") as handle:
                table = handle.read()
            self.assertNotIn("dominant", table)
            self.assertIn("dist=euclidean", table)
            quiet = StringIO()
            with redirect_stderr(quiet):
                qbar.main(cmd + flags + ["--outdir", os.path.join(tmp, "plain")])
            self.assertNotIn("--hclust-pre", quiet.getvalue())
            zh_buf = StringIO()
            with redirect_stderr(zh_buf):
                qbar.main(cmd + flags + [
                    "--language", "zh", "--hclust-pre", "dominant",
                    "--outdir", os.path.join(tmp, "zh"),
                ])
            self.assertEqual(zh_buf.getvalue().strip(), chinese)

    def test_hclust_byte_cap_refuses_before_pdist(self):
        import scipy.spatial.distance as distance
        from qbar.autogroups import auto_groups, auto_hclust_cap
        self.assertEqual(auto_hclust_cap(None, 4), 4294967296)
        self.assertIsNone(auto_hclust_cap(0, 4))
        q = np.array([
            [0.1, 0.9],
            [0.2, 0.8],
            [0.8, 0.2],
            [0.7, 0.3],
        ], dtype=float)
        calls = {"n": 0}
        real = distance.pdist

        def wrapped(*args, **kwargs):
            calls["n"] += 1
            return real(*args, **kwargs)

        distance.pdist = wrapped
        try:
            with self.assertRaises(SystemExit) as ctx:
                auto_groups(
                    q, ["a", "b", "c", "d"], "hclust",
                    g=2, dist="euclidean", link="average", max_bytes=1, k=2,
                )
            self.assertEqual(calls["n"], 0)
            self.assertIn("N=4", ctx.exception.code)
            self.assertIn("48", ctx.exception.code)
            self.assertIn("above --hclust-max-bytes 1", ctx.exception.code)
            calls["n"] = 0
            with self.assertRaises(SystemExit) as too_many:
                auto_groups(q, ["a", "b", "c", "d"], "hclust", g=5, dist="euclidean", k=2)
            self.assertEqual(calls["n"], 0)
            self.assertIn("greater than the number of rows", too_many.exception.code)
        finally:
            distance.pdist = real

    def test_round_trip_contingency_and_default_writes_nothing(self):
        from qbar.autogroups import CIRCULAR_SENTENCE
        q = self._hand()
        self.assertEqual(CIRCULAR_SENTENCE, self.SENTENCE)
        with tempfile.TemporaryDirectory() as tmp:
            cmd, ids = self._write_case(tmp, q, groups=["A", "B", ""])
            plain = os.path.join(tmp, "plain")
            named = os.path.join(tmp, "named")
            qbar.main(cmd + ["--outdir", plain])
            self.assertTrue(os.path.isfile(os.path.join(plain, "order.tsv")))
            self.assertFalse(os.path.exists(os.path.join(plain, "groups_auto.tsv")))
            self.assertFalse(os.path.exists(os.path.join(plain, "groups_auto_summary.txt")))
            qbar.main(cmd + [
                "--auto-groups", "none", "--admix-cut", "0.5", "--auto-seed", "0",
                "--outdir", named,
            ])
            self.assertFalse(os.path.exists(os.path.join(named, "groups_auto.tsv")))
            out = os.path.join(tmp, "major")
            qbar.main(cmd + ["--auto-groups", "major", "--outdir", out])
            path = os.path.join(out, "groups_auto.tsv")
            with open(path, encoding="utf-8", newline="\n") as handle:
                text = handle.read()
            self.assertEqual(text, "\n".join([
                "id\tgroup\tmethod\tparameters\tmax_q\ttop_column",
                "s00\tC1\tmajor\tk=2;input=q\t0.900000\tC1",
                "s01\tC2\tmajor\tk=2;input=q\t0.800000\tC2",
                "s02\tC1\tmajor\tk=2;input=q\t0.500000\tC1",
            ]) + "\n")
            loaded = qbar.load_groups(path, ids, "id", "group", "NA")
            self.assertEqual(loaded, ["C1", "C2", "C1"])
            with open(os.path.join(out, "groups_auto_summary.txt"), encoding="utf-8") as handle:
                summary = handle.read().splitlines()
            self.assertIn(self.SENTENCE, summary)
            self.assertNotIn("Rand", "\n".join(summary))
            self.assertIn("C1\t2", summary)
            self.assertIn("C2\t1", summary)
            self.assertEqual(summary[summary.index("auto\tA\tB\tNA") + 1], "C1\t1\t0\t1")
            self.assertEqual(summary[summary.index("auto\tA\tB\tNA") + 2], "C2\t0\t1\t0")
            self.assertIn("rest name is included and is last when absent", "\n".join(summary))
            with open(os.path.join(out, "order.tsv"), encoding="utf-8") as handle:
                order_lines = handle.read().splitlines()
            self.assertEqual(
                [line.split("\t")[2] for line in order_lines[1:]],
                ["A", "B", "NA"],
            )
            with open(os.path.join(plain, "order.tsv"), "rb") as left, open(os.path.join(out, "order.tsv"), "rb") as right:
                self.assertEqual(left.read(), right.read())
            bare = os.path.join(tmp, "bare")
            cmd_only, _ids = self._write_case(tmp, q)
            qbar.main(cmd_only + ["--auto-groups", "major", "--outdir", bare])
            with open(os.path.join(bare, "groups_auto_summary.txt"), encoding="utf-8") as handle:
                bare_summary = handle.read()
            self.assertIn(self.SENTENCE, bare_summary)
            self.assertNotIn("contingency", bare_summary)

    def test_auto_k_uses_the_selected_aligned_matrix(self):
        q2 = self._hand()
        q3 = np.array([
            [0.1, 0.1, 0.8],
            [0.2, 0.7, 0.1],
            [0.3, 0.3, 0.4],
        ], dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            cmd2, _ids = self._write_case(tmp, q2, name="t.2.Q")
            qpath = os.path.join(tmp, "t.3.Q")
            with open(qpath, "w", encoding="utf-8", newline="\n") as handle:
                for row in q3:
                    handle.write(" ".join("%.6f" % float(value) for value in row) + "\n")
            cmd = ["--q", cmd2[1], qpath, "--ids", cmd2[3], "--no-align"]
            out_hi = os.path.join(tmp, "hi")
            out_lo = os.path.join(tmp, "lo")
            qbar.main(cmd + ["--auto-groups", "major", "--outdir", out_hi])
            qbar.main(cmd + ["--auto-groups", "major", "--auto-k", "2", "--outdir", out_lo])
            with open(os.path.join(out_hi, "groups_auto.tsv"), encoding="utf-8") as handle:
                hi = [line.split("\t")[1] for line in handle.read().splitlines()[1:]]
            with open(os.path.join(out_lo, "groups_auto.tsv"), encoding="utf-8") as handle:
                lo = handle.read()
            self.assertEqual(hi, ["C3", "C2", "C3"])
            self.assertIn("k=2;input=q", lo)
            self.assertIn("s00\tC1\t", lo)
            self.assertIn("s01\tC2\t", lo)
            self.assertIn("s02\tC1\t", lo)

    def test_flag_combinations_and_chinese_threshold_message(self):
        q = self._hand()
        with tempfile.TemporaryDirectory() as tmp:
            cmd, _ids = self._write_case(tmp, q)
            blocked = os.path.join(tmp, "blocked")
            with self.assertRaises(SystemExit) as ctx:
                qbar.main(cmd + ["--auto-groups", "none", "--admix-cut", "0.6", "--outdir", blocked])
            self.assertEqual(
                ctx.exception.code,
                "--admix-cut 0.6 requires --auto-groups threshold.",
            )
            self.assertFalse(os.path.exists(blocked))
            with self.assertRaises(SystemExit) as zh:
                qbar.main(cmd + [
                    "--language", "zh", "--auto-groups", "none", "--admix-cut", "0.6",
                    "--outdir", os.path.join(tmp, "zh"),
                ])
            self.assertEqual(zh.exception.code, "--admix-cut 0.6 需要 --auto-groups threshold。")
            with self.assertRaises(SystemExit) as missing_g:
                qbar.main(cmd + ["--auto-groups", "kmeans", "--outdir", os.path.join(tmp, "nog")])
            self.assertIn("requires --auto-g", missing_g.exception.code)
            with self.assertRaises(SystemExit) as seed:
                qbar.main(cmd + [
                    "--auto-groups", "hclust", "--auto-g", "2", "--auto-seed", "4",
                    "--outdir", os.path.join(tmp, "seed"),
                ])
            self.assertIn("requires --auto-groups kmeans", seed.exception.code)
            with self.assertRaises(SystemExit) as only_n:
                qbar.main(cmd + ["--pca-n", "2", "--outdir", os.path.join(tmp, "n")])
            self.assertEqual(only_n.exception.code, "--pca-n requires --pca.")
            too_big = os.path.join(tmp, "toobig")
            with self.assertRaises(SystemExit) as above:
                qbar.main(cmd + ["--auto-groups", "kmeans", "--auto-g", "5", "--outdir", too_big])
            self.assertIn("greater than the number of rows 3", above.exception.code)
            self.assertFalse(os.path.exists(too_big))
            cap = os.path.join(tmp, "cap")
            with self.assertRaises(SystemExit) as capped:
                qbar.main(cmd + [
                    "--auto-groups", "hclust", "--auto-g", "2",
                    "--hclust-max-bytes", "1", "--outdir", cap,
                ])
            self.assertIn("N=3", capped.exception.code)
            self.assertIn("24", capped.exception.code)
            self.assertFalse(os.path.exists(cap))

    def test_pca_reader_and_major_rejects_pca(self):
        from qbar.autogroups import auto_groups, read_plink19_eigenvec
        ids = ["aa", "bb", "cc"]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "toy.eigenvec")
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("\n".join([
                    "fam1 aa 0.10 0.20 0.30",
                    "fam2 bb -0.40 0.50 0.60",
                    "fam3 cc 0.70 -0.80 0.90",
                    "fam9 zz 1.00 2.00 3.00",
                ]) + "\n")
            scores, ignored = read_plink19_eigenvec(path, ["bb", "aa"], 2)
            self.assertEqual(ignored, 2)
            self.assertTrue(np.allclose(scores, [[-0.40, 0.50], [0.10, 0.20]]))
            dup = os.path.join(tmp, "dup.eigenvec")
            with open(dup, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("fam1 aa 0.1 0.2\nfam2 aa 0.3 0.4\n")
            with self.assertRaises(SystemExit) as dup_err:
                read_plink19_eigenvec(dup, ["aa"], 1)
            self.assertIn("duplicate IID aa", dup_err.exception.code)
            missing = os.path.join(tmp, "miss.eigenvec")
            with open(missing, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("fam1 aa 0.1 0.2\nfam2 bb 0.3 0.4\n")
            with self.assertRaises(SystemExit) as miss_err:
                read_plink19_eigenvec(missing, ["aa", "gone"], 1)
            self.assertIn("gone", miss_err.exception.code)
            header = os.path.join(tmp, "header.eigenvec")
            with open(header, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("FID IID PC1 PC2\nfam1 aa 0.1 0.2\n")
            with self.assertRaises(SystemExit) as header_err:
                read_plink19_eigenvec(header, ["aa"], 2)
            self.assertIn("only the PLINK 1.9 eigenvec layout is read", header_err.exception.code)
            hashed = os.path.join(tmp, "hash.eigenvec")
            with open(hashed, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("#eigvals: 1.0 2.0\nfam1 aa 0.1 0.2\n")
            with self.assertRaises(SystemExit) as hash_err:
                read_plink19_eigenvec(hashed, ["aa"], 1)
            self.assertIn("PLINK 1.9", hash_err.exception.code)
            bad = os.path.join(tmp, "bad.eigenvec")
            with open(bad, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("fam1 aa 0.1 0.2\nfam2 bb zz 0.4\n")
            with self.assertRaises(SystemExit) as bad_err:
                read_plink19_eigenvec(bad, ["aa", "bb"], 2)
            self.assertIn("non-numeric score", bad_err.exception.code)
            self.assertNotIn("only the PLINK 1.9", bad_err.exception.code)
            with self.assertRaises(SystemExit) as wide:
                read_plink19_eigenvec(path, ids, 4)
            self.assertIn("got 4", wide.exception.code)
            self.assertIn("3 score columns", wide.exception.code)
            q = np.array([
                [0.9, 0.1],
                [0.8, 0.2],
                [0.1, 0.9],
                [0.2, 0.8],
            ], dtype=float)
            blob = os.path.join(tmp, "blob.eigenvec")
            with open(blob, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("\n".join([
                    "f a 0.0 0.0",
                    "f b 0.1 0.0",
                    "f c 10.0 10.0",
                    "f d 10.1 10.0",
                    "f z 3.0 3.0",
                ]) + "\n")
            pca_ids = ["a", "b", "c", "d"]
            pca, n_ignored = read_plink19_eigenvec(blob, pca_ids, 2)
            self.assertEqual(n_ignored, 1)
            labels = self._groups(auto_groups(
                q, pca_ids, "kmeans", g=2, seed=1, data=pca, pca_n=2, k=2,
            ))
            self.assertEqual(labels, ["G1", "G1", "G2", "G2"])
            self.assertTrue(auto_groups(
                q, pca_ids, "kmeans", g=2, seed=1, data=pca, pca_n=2, k=2,
            )[0][3].startswith("g=2;seed=1;restarts=10;input=pca;pca_n=2"))
            cmd, _file_ids = self._write_case(tmp, q, ids=pca_ids, name="blob.2.Q")
            out = os.path.join(tmp, "out")
            qbar.main(cmd + [
                "--auto-groups", "kmeans", "--auto-g", "2", "--auto-seed", "1",
                "--pca", blob, "--pca-n", "2", "--outdir", out,
            ])
            with open(os.path.join(out, "groups_auto_summary.txt"), encoding="utf-8") as handle:
                summary = handle.read()
            self.assertIn("eigenvec_rows_ignored\t1", summary)
            self.assertIn(self.SENTENCE, summary)
            self.assertIn("kmeans_whiten\tno", summary)
            refused = os.path.join(tmp, "refused")
            with self.assertRaises(SystemExit) as major_pca:
                qbar.main(cmd + [
                    "--auto-groups", "major", "--pca", blob, "--pca-n", "2",
                    "--outdir", refused,
                ])
            self.assertIn("--pca requires --auto-groups hclust or kmeans.", major_pca.exception.code)
            self.assertFalse(os.path.exists(refused))
            beyond = os.path.join(tmp, "beyond")
            with self.assertRaises(SystemExit) as n_err:
                qbar.main(cmd + [
                    "--auto-groups", "hclust", "--auto-g", "2",
                    "--pca", blob, "--pca-n", "5", "--outdir", beyond,
                ])
            self.assertIn("got 5", n_err.exception.code)
            self.assertFalse(os.path.exists(beyond))


# Copied from matplotlib 3.9.2. Not computed by the code under test.
# tab10: lib/matplotlib/_color_data.py TABLEAU_COLORS, source order.
# set1, dark2, paired: lib/matplotlib/_cm.py ColorBrewer tuples,
# hex from round(255 * channel) on those literals.
_TAB10_HEX = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]
_SET1_HEX = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
    "#ffff33", "#a65628", "#f781bf", "#999999",
]
_DARK2_HEX = [
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a",
    "#66a61e", "#e6ab02", "#a6761d", "#666666",
]
_PAIRED_HEX = [
    "#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#fb9a99", "#e31a1c",
    "#fdbf6f", "#ff7f00", "#cab2d6", "#6a3d9a", "#ffff99", "#b15928",
]
_SCIENCE_HEX = [
    "#4470b7", "#dc1f26", "#981b1e", "#f7922c",
    "#835ca6", "#0b5475", "#fbee61", "#f6a3b1",
]
_CLASSIC_HEX = [
    "#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00",
    "#56b4e9", "#f0e442", "#332288", "#88ccee", "#44aa99",
    "#117733", "#999933", "#ddcc77", "#cc6677", "#882255",
    "#aa4499", "#661100", "#6699cc", "#888888", "#8d6e63",
]


class PaletteTests(unittest.TestCase):
    def _ids(self, tmp, n):
        path = os.path.join(tmp, "ids.txt")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            for i in range(n):
                handle.write("s%d\n" % i)
        return path

    def _write_q(self, tmp, rows):
        rows = [list(row) for row in rows]
        k = len(rows[0])
        path = os.path.join(tmp, "sim.%d.Q" % k)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(" ".join("%.6f" % float(v) for v in row) + "\n")
        return path

    def _perm_hexes(self, out, k):
        path = os.path.join(out, "perm_K%d.tsv" % k)
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        self.assertEqual(lines[0], "C\traw\thex\towners")
        return [line.split("\t")[2] for line in lines[1:]]

    def test_classic_palette_and_perm_hex(self):
        self.assertEqual(list(qbar.PALETTE), _CLASSIC_HEX)
        self.assertEqual(_CLASSIC_HEX[:7], [
            "#0072b2", "#d55e00", "#009e73", "#cc79a7",
            "#e69f00", "#56b4e9", "#f0e442",
        ])
        owners = [[] for _ in range(7)]
        self.assertEqual(
            qbar.assign_colors(7, owners, {}, {}, palette="classic"),
            _CLASSIC_HEX[:7],
        )
        # Column 0 is taken by a colour outside the old list, so column c
        # still starts its search at index c. That is the previous next_free.
        shifted = qbar.assign_colors(
            3, [[], [], []], {}, {1: "#ff00ff"}, palette="classic",
        )
        self.assertEqual(shifted, ["#ff00ff", "#d55e00", "#009e73"])
        with tempfile.TemporaryDirectory() as tmp:
            qpath = self._write_q(tmp, [[1, 0, 0, 0, 0, 0, 0]])
            ids = self._ids(tmp, 1)
            out = os.path.join(tmp, "out")
            self.assertEqual(qbar.main([
                "--q", qpath, "--ids", ids, "--palette", "classic",
                "--no-align", "--outdir", out,
            ]), 0)
            self.assertEqual(self._perm_hexes(out, 7), _CLASSIC_HEX[:7])

    def test_default_science_then_unused_classic(self):
        parser = qbar.build_parser()
        self.assertEqual(_cli_flag(parser, "--palette").default, "science")
        self.assertEqual(list(_cli_flag(parser, "--palette").choices), list(qbar.PALETTE_NAMES))
        self.assertEqual(_cli_flag(parser, "--color-lock").default, "off")
        self.assertFalse(_cli_flag(parser, "--greyscale-preview").default)
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        help_s = _cli_flag(parser, "--palette").help or ""
        self.assertTrue(all(ord(ch) < 128 for ch in help_s))
        self.assertIn("classic is the previous 20 colours", help_s)
        zh = _cli_flag(qbar.build_parser(language="zh"), "--palette").help or ""
        self.assertIn("原来的 20 色", zh)
        self.assertEqual(list(qbar.SCIENCE_PALETTE), _SCIENCE_HEX)
        self.assertNotIn("#989697", [h.lower() for h in qbar.SCIENCE_PALETTE])
        owners8 = [[] for _ in range(8)]
        self.assertEqual(qbar.assign_colors(8, owners8, {}, {}), _SCIENCE_HEX)
        owners10 = [[] for _ in range(10)]
        got10 = qbar.assign_colors(10, owners10, {}, {}, palette="science")
        self.assertEqual(got10[:8], _SCIENCE_HEX)
        self.assertEqual(got10[8:], ["#0072b2", "#d55e00"])
        seq = qbar.palette_sequence("science")
        self.assertEqual(seq[8:10], ["#0072b2", "#d55e00"])
        self.assertEqual(qbar.next_free(set(), len(seq), "science"), qbar.hsv_hex(len(seq)))
        with tempfile.TemporaryDirectory() as tmp:
            q8 = self._write_q(tmp, [[1, 0, 0, 0, 0, 0, 0, 0]])
            q10 = self._write_q(tmp, [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
            ids = self._ids(tmp, 1)
            out = os.path.join(tmp, "out")
            self.assertEqual(qbar.main([
                "--q", q8, q10, "--ids", ids, "--no-align", "--outdir", out,
            ]), 0)
            self.assertEqual(self._perm_hexes(out, 8), _SCIENCE_HEX)
            self.assertEqual(self._perm_hexes(out, 10), _SCIENCE_HEX + ["#0072b2", "#d55e00"])
            self.assertFalse(os.path.exists(os.path.join(out, "panel_grey.png")))

    def test_matplotlib_palette_literals(self):
        self.assertEqual(list(qbar.TAB10_PALETTE), _TAB10_HEX)
        self.assertEqual(list(qbar.SET1_PALETTE), _SET1_HEX)
        self.assertEqual(list(qbar.DARK2_PALETTE), _DARK2_HEX)
        self.assertEqual(list(qbar.PAIRED_PALETTE), _PAIRED_HEX)
        for name, literal in (
            ("tab10", _TAB10_HEX),
            ("set1", _SET1_HEX),
            ("dark2", _DARK2_HEX),
            ("paired", _PAIRED_HEX),
        ):
            got = qbar.assign_colors(len(literal), [[] for _ in literal], {}, {}, palette=name)
            self.assertEqual(got, literal)
            seq = qbar.palette_sequence(name)
            self.assertEqual(seq[:len(literal)], literal)
            self.assertEqual(seq[len(literal):len(literal) + 2], ["#0072b2", "#d55e00"])

    def test_color_lock_shares_hex_and_color_wins(self):
        # Owners differ across K, so an unlocked run gives C1 two hex values.
        # --no-align keeps the file column order.
        k2 = [
            [0.9, 0.1],
            [0.2, 0.8],
            [0.7, 0.3],
        ]
        k3 = [
            [0.2, 0.7, 0.1],
            [0.8, 0.1, 0.1],
            [0.1, 0.2, 0.7],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            q2 = self._write_q(tmp, k2)
            q3 = self._write_q(tmp, k3)
            ids = self._ids(tmp, 3)
            groups = os.path.join(tmp, "groups.tsv")
            with open(groups, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("id\tgroup\ns0\tA\ns1\tB\ns2\tC\n")
            base = [
                "--q", q2, q3, "--ids", ids,
                "--groups", groups, "--id-col", "id", "--group-col", "group",
                "--no-align",
                "--color", "A=#aa0000", "--color", "B=#00aa00", "--color", "C=#0000aa",
            ]
            unlocked = os.path.join(tmp, "unlocked")
            locked = os.path.join(tmp, "locked")
            forced = os.path.join(tmp, "forced")
            self.assertEqual(qbar.main(base + ["--color-lock", "off", "--outdir", unlocked]), 0)
            self.assertEqual(qbar.main(base + ["--color-lock", "on", "--outdir", locked]), 0)
            self.assertEqual(qbar.main(base + [
                "--color-lock", "on", "--color", "C1=#123456", "--outdir", forced,
            ]), 0)
            u2 = self._perm_hexes(unlocked, 2)
            u3 = self._perm_hexes(unlocked, 3)
            self.assertNotEqual(u2[0], u3[0])
            self.assertNotEqual(u2[1], u3[1])
            h2 = self._perm_hexes(locked, 2)
            h3 = self._perm_hexes(locked, 3)
            self.assertEqual(h2[0], h3[0])
            self.assertEqual(h2[1], h3[1])
            self.assertEqual(h2, ["#aa0000", "#00aa00"])
            self.assertEqual(h3[2], "#0000aa")
            f2 = self._perm_hexes(forced, 2)
            f3 = self._perm_hexes(forced, 3)
            self.assertEqual(f2[0], "#123456")
            self.assertEqual(f3[0], "#123456")
            self.assertEqual(f2[1], "#00aa00")
            self.assertEqual(f3[1], "#00aa00")
        direct = qbar.assign_colors(
            3, [[], [], []], {}, {1: "#123456"},
            lock_from=["#aa0000", "#00aa00"], palette="classic",
        )
        self.assertEqual(direct[0], "#123456")
        self.assertEqual(direct[1], "#00aa00")

    def test_greyscale_preview_pixel_and_default_off(self):
        got = qbar.greyscale_rgb(np.array([[[255, 0, 0]]], dtype=np.uint8))
        value = int(round(0.2126 * 255))
        self.assertEqual(got[0, 0].tolist(), [value, value, value])
        with tempfile.TemporaryDirectory() as tmp:
            q2 = self._write_q(tmp, [[0.8, 0.2], [0.1, 0.9]])
            q3 = self._write_q(tmp, [[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]])
            ids = self._ids(tmp, 2)
            plain = os.path.join(tmp, "plain")
            grey = os.path.join(tmp, "grey")
            one = os.path.join(tmp, "one")
            base = ["--q", q2, q3, "--ids", ids, "--no-align"]
            self.assertEqual(qbar.main(base + ["--outdir", plain]), 0)
            self.assertFalse(os.path.exists(os.path.join(plain, "panel_grey.png")))
            self.assertEqual(qbar.main(base + ["--greyscale-preview", "--outdir", grey]), 0)
            grey_path = os.path.join(grey, "panel_grey.png")
            self.assertTrue(os.path.isfile(grey_path))
            with Image.open(os.path.join(grey, "panel.png")) as src, Image.open(grey_path) as img:
                raw = np.asarray(src.convert("RGB"))
                painted = np.asarray(img.convert("RGB"))
            self.assertTrue(np.array_equal(painted, qbar.greyscale_rgb(raw)))
            self.assertTrue(np.all(painted[..., 0] == painted[..., 1]))
            self.assertTrue(np.all(painted[..., 1] == painted[..., 2]))
            q_one = self._write_q(tmp, [[0.4, 0.6]])
            self.assertEqual(qbar.main([
                "--q", q_one, "--ids", self._ids(tmp, 1),
                "--greyscale-preview", "--no-align", "--outdir", one,
            ]), 0)
            self.assertTrue(os.path.isfile(os.path.join(one, "panel_grey.png")))
            self.assertFalse(os.path.exists(os.path.join(one, "panel.png")))
            self.assertTrue(os.path.isfile(os.path.join(one, "bar_K2.png")))


def _vector_pdf_contents(data):
    """Inflate the page content stream and return its bytes.

    The xref offset is the integer after ``startxref``. Font streams carry
    ``/Length1`` and are skipped. ``re`` is then a whitespace-separated token.
    """
    import re
    import zlib
    match = re.search(br"startxref\s+(\d+)", data)
    if match is None:
        raise AssertionError("PDF has no startxref")
    xref_at = int(match.group(1))
    section = data[xref_at:data.find(b"trailer", xref_at)]
    offsets = [int(item) for item in re.findall(br"(\d{10}) 00000 n ", section)]
    chunks = []
    for offset in offsets:
        endobj = data.find(b"\nendobj", offset)
        stream_at = data.find(b"\nstream\n", offset)
        if stream_at < 0 or (endobj >= 0 and endobj < stream_at):
            continue
        header = data[offset:stream_at]
        if b"/Length1" in header or b"/FlateDecode" not in header:
            continue
        length = int(re.search(br"/Length\s+(\d+)", header).group(1))
        begin = stream_at + len(b"\nstream\n")
        chunks.append(zlib.decompress(data[begin:begin + length]))
    return b"\n".join(chunks)


def _vector_media_box(data):
    import re
    match = re.search(br"/MediaBox\s*\[\s*([^\]]+)\]", data)
    if match is None:
        raise AssertionError("PDF has no MediaBox")
    return [float(item) for item in match.group(1).split()]


class VectorTests(unittest.TestCase):
    def _prepare(self, tmp, rows):
        ids = os.path.join(tmp, "ids.txt")
        with open(ids, "w", encoding="utf-8", newline="\n") as handle:
            for index in range(len(rows)):
                handle.write("s%d\n" % index)
        k = len(rows[0])
        qpath = os.path.join(tmp, "sim.%d.Q" % k)
        with open(qpath, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(" ".join("%.6f" % float(value) for value in row) + "\n")
        return ["--q", qpath, "--ids", ids, "--no-align"]

    def _draw_rows(self, out, written):
        with open(os.path.join(out, "order.tsv"), encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        self.assertEqual(lines[0], "rank\tiid\tgroup")
        return [written[line.split("\t")[1]] for line in lines[1:]]

    def _perm_hexes(self, out, k):
        with open(os.path.join(out, "perm_K%d.tsv" % k), encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        self.assertEqual(lines[0], "C\traw\thex\towners")
        return [line.split("\t")[2] for line in lines[1:]]

    def _bar_expectations(self, draw_rows, hexes, bar_w, bar_h):
        """Geometry from the overlap rule, not from ``_bar_commands``.

        A single K with no title puts the bar at y = 8 when the legend
        fits inside ``bar_h``. Each sample except the last is 0.5 px
        wider, to the right. Each segment except the one that reaches
        cumulative share 1 is 0.5 px taller, upward. A column is kept
        only where its cumulative span meets [0, 1].
        """
        import qbar.plot_static as plot_static
        left = float(plot_static.BAR_LEFT)
        n = len(draw_rows)
        pitch = max(int(bar_h), 4 + len(hexes) * 18)
        bar_y = 8 + (pitch - int(bar_h)) // 2
        slot = float(bar_w) / float(n)
        expected = []
        for index, row in enumerate(draw_rows):
            x = left + index * slot
            sample_w = slot if index == n - 1 else slot + 0.5
            total = 0.0
            for column, value in enumerate(row):
                frac = float(value)
                start = total
                total += frac
                if frac <= 0.0:
                    continue
                vis_lo = start
                vis_hi = total
                if vis_hi <= 0.0 or vis_lo >= 1.0:
                    continue
                if vis_lo < 0.0:
                    vis_lo = 0.0
                if vis_hi > 1.0:
                    vis_hi = 1.0
                if vis_hi <= vis_lo:
                    continue
                y = float(bar_y) + float(bar_h) - vis_hi * float(bar_h)
                height = (vis_hi - vis_lo) * float(bar_h)
                if vis_hi < 1.0:
                    y -= 0.5
                    height += 0.5
                expected.append((x, y, sample_w, height, hexes[column].lower()))
        return expected

    def test_flag_defaults_stay_ascii(self):
        parser = qbar.build_parser()
        flag = _cli_flag(parser, "--vector")
        self.assertEqual(flag.default, "off")
        self.assertEqual(list(flag.choices), ["off", "pdf", "svg", "both"])
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        help_s = flag.help or ""
        self.assertTrue(all(ord(ch) < 128 for ch in help_s))
        self.assertNotIn("\u2013", help_s)
        self.assertNotIn("\u2014", help_s)
        self.assertIn("200000", help_s)
        zh = _cli_flag(qbar.build_parser(language="zh"), "--vector").help or ""
        self.assertIn("矢量", zh)
        import qbar.plot_vector as plot_vector
        self.assertEqual(plot_vector.VECTOR_RECT_CAP, 200000)

    def test_svg_rect_x_matches_bar_formula_and_perm_hex(self):
        import re
        import qbar.plot_static as plot_static
        written = {"s0": [0.25, 0.75], "s1": [0.0, 1.0]}
        rows = [written["s0"], written["s1"]]
        nonzero = sum(1 for row in rows for value in row if float(value) > 0.0)
        self.assertEqual(nonzero, 3)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._prepare(tmp, rows)
            out = os.path.join(tmp, "out")
            self.assertEqual(qbar.main(cmd + ["--vector", "svg", "--outdir", out]), 0)
            svg_path = os.path.join(out, "bar_K2.svg")
            pdf_path = os.path.join(out, "bar_K2.pdf")
            png_path = os.path.join(out, "bar_K2.png")
            self.assertTrue(os.path.isfile(svg_path))
            self.assertTrue(os.path.isfile(pdf_path))
            self.assertTrue(os.path.isfile(png_path))
            with open(svg_path, encoding="utf-8") as handle:
                svg = handle.read()
            rects = re.findall(r"<rect\b([^>]*)/?>", svg)
            self.assertEqual(len(rects), nonzero)
            parsed = []
            for body in rects:
                attrs = dict(re.findall(r'([A-Za-z]+)="([^"]*)"', body))
                parsed.append(attrs)
            bar_w = _cli_flag(qbar.build_parser(), "--width").default
            bar_h = 220
            draw_rows = self._draw_rows(out, written)
            expected = self._bar_expectations(
                draw_rows, self._perm_hexes(out, 2), bar_w, bar_h,
            )
            self.assertEqual(len(parsed), len(expected))
            for attrs, (x, y, width, height, fill) in zip(parsed, expected):
                self.assertAlmostEqual(float(attrs["x"]), x, places=4)
                self.assertAlmostEqual(float(attrs["y"]), y, places=4)
                self.assertAlmostEqual(float(attrs["width"]), width, places=4)
                self.assertAlmostEqual(float(attrs["height"]), height, places=4)
                self.assertEqual(attrs["fill"].lower(), fill)
            left = plot_static.BAR_LEFT
            self.assertAlmostEqual(float(parsed[0]["x"]), float(left), places=4)
            self.assertAlmostEqual(float(parsed[0]["width"]), float(bar_w) / 2.0 + 0.5, places=4)
            self.assertAlmostEqual(float(parsed[-1]["width"]), float(bar_w) / 2.0, places=4)
            face = None
            for path in plot_static.FONT_CANDIDATES:
                if os.path.isfile(path):
                    from PIL import ImageFont
                    face = ImageFont.truetype(path, 32).getname()[0]
                    break
            self.assertIsNotNone(face)
            self.assertIn(face, svg)
            self.assertIn("sans-serif", svg)
            self.assertIn("does not embed", svg)
            self.assertNotIn("@font-face", svg)
            with open(pdf_path, "rb") as handle:
                raster = handle.read()
            self.assertIn(b"/DCTDecode", raster)
            self.assertNotIn(b"/FontFile2", raster)

    def test_row_sum_above_one_is_clipped_to_the_bar(self):
        import re
        written = {"s0": [0.5, 0.55]}
        rounded = [float("%.6f" % value) for value in written["s0"]]
        self.assertGreater(sum(rounded), 1.0)
        self.assertAlmostEqual(sum(rounded), 1.05, places=6)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._prepare(tmp, [written["s0"]])
            out = os.path.join(tmp, "out")
            self.assertEqual(qbar.main(cmd + ["--vector", "svg", "--outdir", out]), 0)
            with open(os.path.join(out, "bar_K2.svg"), encoding="utf-8") as handle:
                svg = handle.read()
            rects = re.findall(r"<rect\b([^>]*)/?>", svg)
            parsed = []
            for body in rects:
                attrs = dict(re.findall(r'([A-Za-z]+)="([^"]*)"', body))
                parsed.append(attrs)
            bar_w = _cli_flag(qbar.build_parser(), "--width").default
            bar_h = 220
            expected = self._bar_expectations(
                [rounded], self._perm_hexes(out, 2), bar_w, bar_h,
            )
            self.assertEqual(len(parsed), 2)
            self.assertEqual(len(expected), 2)
            upper = (1.0 - rounded[0]) * float(bar_h)
            self.assertLess(upper, rounded[1] * float(bar_h))
            self.assertAlmostEqual(expected[1][3], upper, places=4)
            self.assertAlmostEqual(expected[0][3], rounded[0] * float(bar_h) + 0.5, places=4)
            for attrs, (x, y, width, height, fill) in zip(parsed, expected):
                self.assertAlmostEqual(float(attrs["x"]), x, places=4)
                self.assertAlmostEqual(float(attrs["y"]), y, places=4)
                self.assertAlmostEqual(float(attrs["width"]), width, places=4)
                self.assertAlmostEqual(float(attrs["height"]), height, places=4)
                self.assertEqual(attrs["fill"].lower(), fill)
            self.assertAlmostEqual(float(parsed[-1]["y"]) + float(parsed[-1]["height"]), float(parsed[0]["y"]) + 0.5, places=4)

    def test_api_bad_vector_value_names_the_choice(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._prepare(tmp, [[1.0, 0.0]])
            out = os.path.join(tmp, "out")
            argv = cmd + ["--outdir", out]
            args = qbar.build_parser().parse_args(argv)
            args.vector = "sideways"
            with self.assertRaises(SystemExit) as ctx:
                qbar.api.run(args, argv)
            message = str(ctx.exception.code)
            self.assertEqual(
                message,
                "--vector must be off, pdf, svg, or both, got sideways",
            )
            self.assertFalse(os.path.exists(out))

    def test_vector_pdf_re_count_mediabox_font_and_repeat(self):
        import re
        written = {"s0": [0.25, 0.75], "s1": [0.0, 1.0]}
        rows = [written["s0"], written["s1"]]
        nonzero = sum(1 for row in rows for value in row if float(value) > 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._prepare(tmp, rows)
            first = os.path.join(tmp, "first")
            second = os.path.join(tmp, "second")
            raster_dir = os.path.join(tmp, "raster")
            both = os.path.join(tmp, "both")
            self.assertEqual(qbar.main(cmd + ["--vector", "pdf", "--outdir", first]), 0)
            self.assertEqual(qbar.main(cmd + ["--vector", "pdf", "--outdir", second]), 0)
            self.assertEqual(qbar.main(cmd + ["--outdir", raster_dir]), 0)
            self.assertEqual(qbar.main(cmd + ["--vector", "both", "--outdir", both]), 0)
            pdf_path = os.path.join(first, "bar_K2.pdf")
            with open(pdf_path, "rb") as handle:
                data = handle.read()
            with open(os.path.join(second, "bar_K2.pdf"), "rb") as handle:
                again = handle.read()
            self.assertEqual(data, again)
            self.assertNotIn(b"/CreationDate", data)
            self.assertNotIn(b"/ModDate", data)
            self.assertIn(b"/FontFile2", data)
            self.assertIn(b"/FirstChar 32", data)
            self.assertIn(b"/LastChar 126", data)
            self.assertIn(b"/WinAnsiEncoding", data)
            content = _vector_pdf_contents(data)
            self.assertEqual(content.split().count(b"re"), nonzero)
            self.assertFalse(os.path.exists(os.path.join(first, "bar_K2.svg")))
            with Image.open(os.path.join(first, "bar_K2.png")) as img:
                pixel_w, pixel_h = img.size
            box = _vector_media_box(data)
            with open(os.path.join(raster_dir, "bar_K2.pdf"), "rb") as handle:
                raster = handle.read()
            raster_box = _vector_media_box(raster)
            self.assertEqual(len(box), 4)
            self.assertEqual(len(raster_box), 4)
            self.assertAlmostEqual(box[2], raster_box[2], delta=0.01)
            self.assertAlmostEqual(box[3], raster_box[3], delta=0.01)
            self.assertAlmostEqual(box[2], pixel_w * 72.0 / 150.0, delta=0.01)
            self.assertAlmostEqual(box[3], pixel_h * 72.0 / 150.0, delta=0.01)
            with open(os.path.join(both, "bar_K2.pdf"), "rb") as handle:
                both_pdf = handle.read()
            with open(os.path.join(both, "bar_K2.svg"), encoding="utf-8") as handle:
                both_svg = handle.read()
            self.assertIn(b"/FontFile2", both_pdf)
            self.assertNotIn(b"/CreationDate", both_pdf)
            self.assertEqual(len(re.findall(r"<rect\b", both_svg)), nonzero)

    def test_xref_offsets_point_at_objects(self):
        import re
        rows = [[0.25, 0.75], [0.0, 1.0]]
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._prepare(tmp, rows)
            out = os.path.join(tmp, "out")
            self.assertEqual(qbar.main(cmd + ["--vector", "pdf", "--outdir", out]), 0)
            with open(os.path.join(out, "bar_K2.pdf"), "rb") as handle:
                data = handle.read()
            xref_at = int(re.search(br"startxref\s+(\d+)", data).group(1))
            self.assertTrue(data[xref_at:].startswith(b"xref\n"))
            section = data[xref_at:data.find(b"trailer", xref_at)]
            offsets = [int(item) for item in re.findall(br"(\d{10}) 00000 n ", section)]
            self.assertGreaterEqual(len(offsets), 7)
            for index, offset in enumerate(offsets, start=1):
                self.assertTrue(data[offset:].startswith(b"%d 0 obj\n" % index))

    def test_cap_refuses_before_any_output_file(self):
        from unittest.mock import patch
        import qbar.plot_vector as plot_vector
        rows = [[0.25, 0.75], [0.0, 1.0]]
        nonzero = sum(1 for row in rows for value in row if float(value) > 0.0)
        self.assertEqual(nonzero, 3)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._prepare(tmp, rows)
            out = os.path.join(tmp, "out")
            before = sorted(os.listdir(tmp))
            with patch.object(plot_vector, "VECTOR_RECT_CAP", nonzero - 1):
                with self.assertRaises(SystemExit) as ctx:
                    qbar.main(cmd + ["--vector", "both", "--outdir", out])
            message = str(ctx.exception.code)
            self.assertIn("bar_K2.pdf", message)
            self.assertIn("bar_K2.svg", message)
            self.assertIn(str(nonzero), message)
            self.assertIn(str(nonzero - 1), message)
            self.assertIn("No file was written", message)
            self.assertFalse(os.path.exists(out))
            self.assertEqual(sorted(os.listdir(tmp)), before)
            self.assertFalse(any(name.endswith((".svg", ".pdf", ".png")) for name in os.listdir(tmp)))
            argv = cmd + ["--vector", "svg", "--outdir", os.path.join(tmp, "private")]
            args = qbar.build_parser().parse_args(argv)
            args._vector_rect_cap = nonzero
            self.assertEqual(qbar.api.run(args, argv).paths[0].endswith("bar_K2.png"), True)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "private", "bar_K2.svg")))

    def test_default_writes_no_svg_and_vector_off_matches(self):
        import re
        rows = [[0.25, 0.75], [0.0, 1.0]]
        date = re.compile(br"/(?:CreationDate|ModDate)[ \t]+\([^)\r\n]*\)")
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._prepare(tmp, rows)
            plain = os.path.join(tmp, "plain")
            off = os.path.join(tmp, "off")
            self.assertEqual(qbar.main(cmd + ["--outdir", plain]), 0)
            self.assertEqual(qbar.main(cmd + ["--vector", "off", "--outdir", off]), 0)
            plain_names = sorted(os.listdir(plain))
            off_names = sorted(os.listdir(off))
            self.assertEqual(plain_names, off_names)
            self.assertFalse(any(name.endswith(".svg") for name in plain_names))
            for name in plain_names:
                with open(os.path.join(plain, name), "rb") as handle:
                    left = handle.read()
                with open(os.path.join(off, name), "rb") as handle:
                    right = handle.read()
                if name == "args.txt":
                    left_lines = left.decode("utf-8").splitlines()
                    right_lines = right.decode("utf-8").splitlines()
                    self.assertNotIn("--vector", left_lines[0])
                    self.assertIn("--vector off", right_lines[0])
                    self.assertEqual(left_lines[1:], right_lines[1:])
                elif name.endswith(".pdf"):
                    self.assertEqual(date.sub(b"", left), date.sub(b"", right))
                else:
                    self.assertEqual(left, right, name)

    def test_non_ascii_label_errors_for_vector_pdf(self):
        rows = [[0.25, 0.75], [0.0, 1.0]]
        label = "cafe\u00e9"
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._prepare(tmp, rows)
            pdf_out = os.path.join(tmp, "pdf")
            both_out = os.path.join(tmp, "both")
            svg_out = os.path.join(tmp, "svg")
            before = sorted(os.listdir(tmp))
            with self.assertRaises(SystemExit) as ctx:
                qbar.main(cmd + ["--vector", "pdf", "--title", label, "--outdir", pdf_out])
            self.assertIn(label, str(ctx.exception.code))
            self.assertIn("No file was written", str(ctx.exception.code))
            self.assertFalse(os.path.exists(pdf_out))
            with self.assertRaises(SystemExit) as both_ctx:
                qbar.main(cmd + ["--vector", "both", "--title", label, "--outdir", both_out])
            self.assertIn(label, str(both_ctx.exception.code))
            self.assertFalse(os.path.exists(both_out))
            self.assertEqual(sorted(os.listdir(tmp)), before)
            self.assertEqual(qbar.main(cmd + ["--vector", "svg", "--title", label, "--outdir", svg_out]), 0)
            with open(os.path.join(svg_out, "bar_K2.svg"), encoding="utf-8") as handle:
                svg = handle.read()
            self.assertIn(label, svg)

    def test_missing_font_errors(self):
        from unittest.mock import patch
        rows = [[1.0, 0.0]]
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._prepare(tmp, rows)
            out = os.path.join(tmp, "out")
            with patch("qbar.plot_static.FONT_CANDIDATES", ["/no/such/font.ttf"]):
                with self.assertRaises(SystemExit) as ctx:
                    qbar.main(cmd + ["--vector", "svg", "--outdir", out])
            self.assertIn("TrueType", str(ctx.exception.code))
            self.assertFalse(os.path.exists(out))

    def test_dendrogram_is_drawn_in_svg(self):
        rows = [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.1, 0.9],
        ]
        nonzero = sum(1 for row in rows for value in row if float(value) > 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._prepare(tmp, rows)
            out = os.path.join(tmp, "out")
            self.assertEqual(qbar.main(cmd + [
                "--order-mode", "global-hclust",
                "--hclust-dist", "euclidean",
                "--dendrogram", "top",
                "--vector", "svg",
                "--outdir", out,
            ]), 0)
            with open(os.path.join(out, "bar_K2.svg"), encoding="utf-8") as handle:
                svg = handle.read()
            import re
            self.assertEqual(len(re.findall(r"<rect\b", svg)), nonzero)
            self.assertIn("max distance", svg)
            self.assertIn("<line ", svg)

    def test_plot_vector_import_does_not_load_pil(self):
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
        if os.environ.get("QBAR_TEST_INSTALLED") == "1":
            code = (
                "import qbar.plot_vector\n"
                "import sys\n"
                "raise SystemExit(0 if 'PIL' not in sys.modules else 1)\n"
            )
        else:
            code = (
                "import sys\n"
                "sys.path.insert(0, %r)\n"
                "import qbar.plot_vector\n"
                "raise SystemExit(0 if 'PIL' not in sys.modules else 1)\n"
            ) % src
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        with tempfile.TemporaryDirectory() as cwd:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)


def _html_script(html, ident):
    needle = 'id="%s">' % ident
    start = html.index(needle) + len(needle)
    end = html.index("</script>", start)
    return html[start:end]


def _html_payload(html):
    import json
    return json.loads(_html_script(html, "qbar-data").strip())


def _assert_html_offline(case, html):
    import re
    tag = re.compile(
        r"(?is)<(?:script|link|img)\b[^>]*>.*?</(?:script|link|img)>"
        r"|<(?:script|link|img)\b[^>]*/>"
    )
    attr = re.compile(
        r"""(?is)\b(?:src|href)\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)"""
    )
    chunks = [match.group(0) for match in tag.finditer(html)]
    chunks.extend(match.group(0) for match in attr.finditer(html))
    case.assertTrue(chunks, "expected at least one script tag")
    for chunk in chunks:
        case.assertNotIn("http", chunk.lower())
        case.assertNotIn("//", chunk)
    case.assertNotIn("innerHTML", html)
    case.assertNotIn("<svg", html.lower())
    case.assertNotIn("<rect", html.lower())
    case.assertNotRegex(html, r"(?i)<\s*link\b")
    case.assertNotRegex(html, r"(?i)<\s*img\b")


class HtmlPanelTests(unittest.TestCase):
    def _ids(self, directory, names):
        path = os.path.join(directory, "ids.txt")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            for name in names:
                handle.write("%s\n" % name)
        return path

    def _groups(self, directory, names, labels):
        path = os.path.join(directory, "groups.tsv")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("analysis_IID\tDong_Grp\n")
            for name, label in zip(names, labels):
                handle.write("%s\t%s\n" % (name, label))
        return path

    def test_flag_defaults_and_help_stay_ascii(self):
        parser = qbar.build_parser()
        flag = _cli_flag(parser, "--html")
        self.assertFalse(flag.default)
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        self.assertEqual(_cli_flag(parser, "--palette").default, "science")
        help_s = flag.help or ""
        self.assertTrue(all(ord(ch) < 128 for ch in help_s), help_s)
        self.assertNotIn("\u2013", help_s)
        self.assertNotIn("\u2014", help_s)
        self.assertIn("panel.html", help_s)
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertFalse(args.html)
        self.assertTrue(parser.parse_args(["--q", "x.Q", "--html", "--outdir", "o"]).html)
        zh = _cli_flag(qbar.build_parser(language="zh"), "--html").help or ""
        self.assertIn("\u753b\u5e03", zh)
        self.assertNotEqual(help_s, zh)

    def test_json_matches_order_aligned_q_and_hex(self):
        from qbar.html_panel import round_q
        names = ["c", "a", "b"]
        third = 1.0 / 3.0
        rows2 = [
            [third, 1.0 - third],
            [0.2, 0.8],
            [0.0, 1.0],
        ]
        rows3 = [
            [0.1, 0.2, 0.7],
            [0.5, 0.25, 0.25],
            [0.0, 0.0, 1.0],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            q2 = os.path.join(tmp, "sim.2.Q")
            q3 = os.path.join(tmp, "sim.3.Q")
            _write_q_rows(q2, rows2)
            _write_q_rows(q3, rows3)
            ids = self._ids(tmp, names)
            groups = self._groups(tmp, names, ["B", "A", "A"])
            out = os.path.join(tmp, "out")
            cmd = ["--q", q2, q3, "--ids", ids, "--groups", groups, "--html", "--outdir", out]
            args = qbar.build_parser().parse_args(cmd)
            result = qbar.run(args, cmd)
            html_path = os.path.join(out, "panel.html")
            self.assertTrue(os.path.isfile(html_path))
            self.assertIn(html_path, result.paths)
            # --html alone does not write cluster_flow.html.
            self.assertFalse(os.path.exists(os.path.join(out, "cluster_flow.html")))
            with open(html_path, encoding="utf-8") as handle:
                html = handle.read()
            _assert_html_offline(self, html)
            payload = _html_payload(html)
            with open(os.path.join(out, "order.tsv"), encoding="utf-8") as handle:
                order_lines = handle.read().splitlines()
            self.assertEqual(order_lines[0], "rank\tiid\tgroup")
            order_iids = [line.split("\t")[1] for line in order_lines[1:]]
            order_groups = [line.split("\t")[2] for line in order_lines[1:]]
            self.assertEqual(payload["iid"], order_iids)
            self.assertEqual(payload["group"], order_groups)
            self.assertEqual(payload["k"], sorted(result.aligned))
            self.assertEqual(payload["run"], [""] * len(payload["k"]))
            self.assertEqual(
                [names[index] for index in result.order],
                order_iids,
            )
            for key_index, k in enumerate(payload["k"]):
                matrix = result.aligned[k]
                block = payload["q"][key_index]
                self.assertEqual(len(block), len(result.order))
                self.assertEqual(payload["column_names"][key_index], ["C%d" % (c + 1) for c in range(k)])
                with open(os.path.join(out, "perm_K%d.tsv" % k), encoding="utf-8") as handle:
                    perm_lines = handle.read().splitlines()
                self.assertEqual(perm_lines[0], "C\traw\thex\towners")
                perm_hex = [line.split("\t")[2] for line in perm_lines[1:]]
                self.assertEqual(payload["hex"][key_index], perm_hex)
                for pos, row_index in enumerate(result.order):
                    for col in range(k):
                        raw = float(matrix[row_index, col])
                        got = float(block[pos][col])
                        self.assertLessEqual(abs(got - raw), 1e-6)
                        self.assertLessEqual(abs(got - round_q(raw)), 1e-12)

    def test_script_breakout_iid_round_trips(self):
        from qbar.html_panel import write_panel_html
        nasty = '</script><b>"&'
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "panel.html")
            write_panel_html(
                path,
                {2: np.array([[0.4, 0.6]], dtype=float)},
                [0],
                ["NA"],
                {2: ["#112233", "#445566"]},
                iids=[nasty],
            )
            with open(path, encoding="utf-8") as handle:
                html = handle.read()
            self.assertNotIn("</script><b>", html)
            self.assertEqual(html.count("</script>"), 2)
            payload = _html_payload(html)
            self.assertEqual(payload["iid"], [nasty])
            self.assertEqual(payload["group"], ["NA"])
            self.assertEqual(payload["q"][0][0], [0.4, 0.6])
            _assert_html_offline(self, html)

    def test_no_network_tokens_in_tags(self):
        from qbar.html_panel import panel_script, write_panel_html
        script = panel_script()
        self.assertNotIn("http", script.lower())
        self.assertNotIn("//", script)
        self.assertNotIn("innerHTML", script)
        self.assertIn("textContent", script)
        self.assertIn("function sampleIndexAt", script)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "panel.html")
            write_panel_html(
                path,
                {2: np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)},
                [1, 0],
                ["A", "B"],
                {2: ["#4470b7", "#dc1f26"]},
                iids=["s0", "s1"],
            )
            with open(path, encoding="utf-8") as handle:
                html = handle.read()
            _assert_html_offline(self, html)
            payload = _html_payload(html)
            self.assertEqual(payload["iid"], ["s1", "s0"])
            self.assertEqual(payload["hex"][0], ["#4470b7", "#dc1f26"])

    def test_n1_and_missing_groups_use_rest_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            q2 = os.path.join(tmp, "sim.2.Q")
            q3 = os.path.join(tmp, "sim.3.Q")
            _write_q_rows(q2, [[0.25, 0.75]])
            _write_q_rows(q3, [[0.2, 0.3, 0.5]])
            ids = self._ids(tmp, ["only"])
            both = os.path.join(tmp, "both")
            one = os.path.join(tmp, "one")
            named = os.path.join(tmp, "named")
            self.assertEqual(qbar.main([
                "--q", q2, q3, "--ids", ids, "--html", "--no-align", "--outdir", both,
            ]), 0)
            self.assertEqual(qbar.main([
                "--q", q2, "--ids", ids, "--html", "--no-align", "--outdir", one,
            ]), 0)
            self.assertEqual(qbar.main([
                "--q", q2, q3, "--ids", ids, "--html", "--no-align",
                "--rest-name", "NONE", "--outdir", named,
            ]), 0)
            with open(os.path.join(both, "panel.html"), encoding="utf-8") as handle:
                both_payload = _html_payload(handle.read())
            self.assertEqual(both_payload["iid"], ["only"])
            self.assertEqual(both_payload["group"], ["NA",])
            self.assertEqual(len(both_payload["k"]), 2)
            self.assertEqual(len(both_payload["q"][0][0]), 2)
            self.assertEqual(len(both_payload["q"][1][0]), 3)
            self.assertFalse(os.path.exists(os.path.join(one, "panel.png")))
            self.assertTrue(os.path.isfile(os.path.join(one, "bar_K2.png")))
            with open(os.path.join(one, "panel.html"), encoding="utf-8") as handle:
                one_payload = _html_payload(handle.read())
            self.assertEqual(one_payload["iid"], ["only"])
            self.assertEqual(one_payload["k"], [2])
            self.assertEqual(one_payload["q"], [[[0.25, 0.75]]])
            with open(os.path.join(named, "panel.html"), encoding="utf-8") as handle:
                named_payload = _html_payload(handle.read())
            self.assertEqual(named_payload["group"], ["NONE",])

    def test_default_writes_no_panel_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            q2 = os.path.join(tmp, "sim.2.Q")
            q3 = os.path.join(tmp, "sim.3.Q")
            _write_q_rows(q2, [[0.8, 0.2], [0.1, 0.9]])
            _write_q_rows(q3, [[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]])
            ids = self._ids(tmp, ["s0", "s1"])
            out = os.path.join(tmp, "out")
            self.assertEqual(qbar.main([
                "--q", q2, q3, "--ids", ids, "--no-align", "--outdir", out,
            ]), 0)
            self.assertTrue(os.path.isfile(os.path.join(out, "panel.png")))
            self.assertFalse(os.path.exists(os.path.join(out, "panel.html")))
            # Neither flag is set, so cluster_flow.html is absent.
            self.assertFalse(os.path.exists(os.path.join(out, "cluster_flow.html")))

    def test_replicates_fill_run_otherwise_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            qdir = os.path.join(tmp, "batch")
            os.makedirs(qdir)
            first = os.path.join(qdir, "a.2.Q")
            second = os.path.join(qdir, "b.2.Q")
            third = os.path.join(qdir, "c.3.Q")
            self.assertIn(os.sep, first)
            self.assertIn(os.sep, third)
            rows2 = [[0.75, 0.25], [0.1, 0.9]]
            rows3 = [[0.2, 0.3, 0.5], [0.0, 0.2, 0.8]]
            _write_q_rows(first, rows2)
            _write_q_rows(second, rows2)
            _write_q_rows(third, rows3)
            ids = self._ids(tmp, ["s0", "s1"])
            plain = os.path.join(tmp, "plain")
            grouped = os.path.join(tmp, "grouped")
            self.assertEqual(qbar.main([
                "--q", first, third, "--ids", ids, "--html", "--no-align", "--outdir", plain,
            ]), 0)
            self.assertEqual(qbar.main([
                "--q", first, second, third, "--ids", ids, "--html",
                "--replicates", "--mode-sim-cut", "0.5", "--outdir", grouped,
            ]), 0)
            with open(os.path.join(plain, "panel.html"), encoding="utf-8") as handle:
                plain_payload = _html_payload(handle.read())
            self.assertEqual(plain_payload["run"], ["", ""])
            with open(os.path.join(grouped, "panel.html"), encoding="utf-8") as handle:
                grouped_html = handle.read()
            grouped_payload = _html_payload(grouped_html)
            with open(os.path.join(grouped, "replicates_K2.tsv"), encoding="utf-8") as handle:
                rep_lines = handle.read().splitlines()
            self.assertEqual(
                rep_lines[0].split("\t"),
                ["K", "replicate_file", "mode_id", "is_mode_rep", "sim_to_k_ref", "sim_to_mode_ref", "perm"],
            )
            reps = [
                line.split("\t") for line in rep_lines[1:]
                if line.split("\t")[2] == "1" and line.split("\t")[3] == "yes"
            ]
            self.assertEqual(len(reps), 1)
            by_k = {k: grouped_payload["run"][index] for index, k in enumerate(grouped_payload["k"])}
            self.assertEqual(by_k[2], os.path.basename(reps[0][1]))
            self.assertEqual(by_k[3], os.path.basename(third))
            self.assertNotIn(os.sep, by_k[2])
            self.assertNotIn(os.sep, by_k[3])
            self.assertNotIn(qdir, grouped_html)
            self.assertNotEqual(by_k[2], "")

    def test_node_check_and_sample_index(self):
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        from qbar.html_panel import write_panel_html
        harness = "\n".join([
            'var fs = require("fs");',
            'var assert = require("assert");',
            'var src = fs.readFileSync(process.argv[2], "utf8");',
            'var api = new Function(src + "\\nreturn {sampleIndexAt: sampleIndexAt, rowIndexAt: rowIndexAt, formatQ3: formatQ3};")();',
            "assert.strictEqual(api.sampleIndexAt(0, 100, 4), 0);",
            "assert.strictEqual(api.sampleIndexAt(25, 100, 4), 1);",
            "assert.strictEqual(api.sampleIndexAt(50, 100, 4), 2);",
            "assert.strictEqual(api.sampleIndexAt(75, 100, 4), 3);",
            "assert.strictEqual(api.sampleIndexAt(99.9, 100, 4), 3);",
            "assert.strictEqual(api.sampleIndexAt(100, 100, 4), -1);",
            "assert.strictEqual(api.sampleIndexAt(-0.01, 2200, 1), -1);",
            "assert.strictEqual(api.sampleIndexAt(0, 2200, 1), 0);",
            "assert.strictEqual(api.sampleIndexAt(2199.5, 2200, 1), 0);",
            "assert.strictEqual(api.sampleIndexAt(0, 0, 4), -1);",
            'assert.strictEqual(api.formatQ3(1 / 3), "0.333");',
            'assert.strictEqual(api.formatQ3(2 / 3), "0.667");',
            'assert.strictEqual(api.formatQ3(0.1234), "0.123");',
            "assert.strictEqual(api.rowIndexAt(10, [{y: 8, pitch: 120}, {y: 128, pitch: 120}]), 0);",
            "assert.strictEqual(api.rowIndexAt(128, [{y: 8, pitch: 120}, {y: 128, pitch: 120}]), 1);",
            "assert.strictEqual(api.rowIndexAt(0, [{y: 8, pitch: 120}]), -1);",
            "",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            html_path = os.path.join(tmp, "panel.html")
            write_panel_html(
                html_path,
                {2: np.array([[0.5, 0.5]], dtype=float)},
                [0],
                ["NA"],
                {2: ["#000000", "#ffffff"]},
                iids=["s0"],
            )
            with open(html_path, encoding="utf-8") as handle:
                script = _html_script(handle.read(), "qbar-draw")
            script_path = os.path.join(tmp, "draw.js")
            harness_path = os.path.join(tmp, "hit.js")
            with open(script_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(script)
            with open(harness_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(harness)
            checked = subprocess.run(
                [node, "--check", script_path],
                capture_output=True,
                text=True,
            )
            self.assertEqual(checked.returncode, 0, checked.stderr)
            ran = subprocess.run(
                [node, harness_path, script_path],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ran.returncode, 0, ran.stderr + ran.stdout)

    def test_html_panel_import_does_not_load_pil(self):
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
        if os.environ.get("QBAR_TEST_INSTALLED") == "1":
            code = (
                "import qbar.html_panel\n"
                "import sys\n"
                "raise SystemExit(0 if 'PIL' not in sys.modules else 1)\n"
            )
        else:
            code = (
                "import sys\n"
                "sys.path.insert(0, %r)\n"
                "import qbar.html_panel\n"
                "raise SystemExit(0 if 'PIL' not in sys.modules else 1)\n"
            ) % src
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        with tempfile.TemporaryDirectory() as cwd:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)


def _node_bin():
    import shutil
    found = shutil.which("node")
    if found:
        return found
    fallback = "/opt/homebrew/bin/node"
    if os.path.isfile(fallback) and os.access(fallback, os.X_OK):
        return fallback
    return None


def _swap_columns_in_state(state, k, i, j):
    """Swap display columns i and j at one K.

    The permutation entry and the cluster entry both move, and
    alignment_overridden becomes true. This is the editor swap, written
    here from the spec rather than copied out of the page script.
    """
    key = str(k)
    perm = list(state["swaps"][key])
    clusters = [dict(item) for item in state["clusters"][key]]
    perm[i], perm[j] = perm[j], perm[i]
    clusters[i], clusters[j] = clusters[j], clusters[i]
    state["swaps"][key] = perm
    state["clusters"][key] = clusters
    state["alignment_overridden"] = True
    return state


class StateEditorTests(unittest.TestCase):
    def _ids(self, directory, names):
        path = os.path.join(directory, "ids.txt")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            for name in names:
                handle.write("%s\n" % name)
        return path

    def _groups(self, directory, names, labels):
        path = os.path.join(directory, "groups.tsv")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("analysis_IID\tDong_Grp\n")
            for name, label in zip(names, labels):
                handle.write("%s\t%s\n" % (name, label))
        return path

    def _write_q(self, path, rows):
        np.savetxt(path, rows, fmt="%.6f")
        return path

    def _editor_state(self, directory, q_paths, ids, groups):
        out = os.path.join(directory, "editor-out")
        cmd = ["--q"] + list(q_paths) + ["--ids", ids, "--outdir", out, "--editor"]
        if groups:
            cmd.extend(["--groups", groups])
        qbar.main(cmd)
        with open(os.path.join(out, "state.json"), encoding="utf-8") as handle:
            state = json_load(handle)
        return out, state

    def test_flags_default_off(self):
        parser = qbar.build_parser()
        editor = _cli_flag(parser, "--editor")
        state = _cli_flag(parser, "--state")
        self.assertFalse(editor.default)
        self.assertIsNone(state.default)
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        self.assertEqual(_cli_flag(parser, "--palette").default, "science")
        for flag in (editor, state):
            help_s = flag.help or ""
            self.assertTrue(all(ord(ch) < 128 for ch in help_s), help_s)
            self.assertNotIn("\u2013", help_s)
            self.assertNotIn("\u2014", help_s)
        self.assertIn("editor.html", editor.help or "")
        self.assertIn("state.json", state.help or "")
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertFalse(args.editor)
        self.assertIsNone(args.state)
        self.assertTrue(parser.parse_args(["--q", "x.Q", "--editor", "--outdir", "o"]).editor)
        zh = _cli_flag(qbar.build_parser(language="zh"), "--editor").help or ""
        self.assertTrue(any(ord(ch) > 127 for ch in zh))
        self.assertNotEqual(editor.help, zh)

    def test_state_sets_order_and_two_colours(self):
        import json
        from qbar.io import parse_colors
        from qbar.state import colours_tsv, order_txt
        names = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            groups = self._groups(tmp, names, ["A", "A", "B", "B"])
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [
                [0.1, 0.9],
                [0.2, 0.8],
                [0.7, 0.3],
                [0.6, 0.4],
            ])
            _out, state = self._editor_state(tmp, [q2], ids, groups)
            state["sample_order"] = ["b", "a", "d", "c"]
            state["sample_groups"] = ["A", "A", "B", "B"]
            state["group_order"] = ["A", "B"]
            state["clusters"]["2"][0]["colour"] = "#112233"
            state["clusters"]["2"][1]["colour"] = "#445566"
            text = colours_tsv(state)
            items = []
            for line in text.splitlines():
                parts = line.split()
                self.assertGreaterEqual(len(parts), 2)
                items.append(parts[0] + "=" + parts[1])
            _group, col = parse_colors(items, None)
            self.assertEqual(col[1], "#112233")
            self.assertEqual(col[2], "#445566")
            self.assertEqual(order_txt(state), "b\na\nd\nc\n")
            state["clusters"]["2"][0]["name"] = "East"
            path = os.path.join(tmp, "state.json")
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(state, handle)
                handle.write("\n")
            replay = os.path.join(tmp, "replay")
            qbar.main([
                "--q", q2, "--ids", ids, "--groups", groups,
                "--state", path, "--html", "--outdir", replay,
            ])
            with open(os.path.join(replay, "order.tsv"), encoding="utf-8") as handle:
                got = [line.split("\t")[1] for line in handle.read().splitlines()[1:]]
            self.assertEqual(got, ["b", "a", "d", "c"])
            with open(os.path.join(replay, "perm_K2.tsv"), encoding="utf-8") as handle:
                hexes = [line.split("\t")[2] for line in handle.read().splitlines()[1:]]
            self.assertEqual(hexes, ["#112233", "#445566"])
            with open(os.path.join(replay, "panel.html"), encoding="utf-8") as handle:
                payload = _html_payload(handle.read())
            self.assertTrue(payload["legend"][0][0].startswith("East "))
            self.assertEqual(payload["column_names"][0][0], "East")
            named = colours_tsv(state)
            named_items = []
            for line in named.splitlines():
                parts = line.split()
                named_items.append(parts[0] + "=" + parts[1])
            named_group, named_col = parse_colors(named_items, None)
            self.assertEqual(named_group["East"], "#112233")
            self.assertEqual(named_col[2], "#445566")
            from qbar.io import order_from_file
            listed = os.path.join(tmp, "order.txt")
            with open(listed, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(order_txt(state))
            self.assertEqual(order_from_file(listed, names), [1, 0, 3, 2])

    def test_flipped_hash_names_the_path(self):
        import json
        names = ["a", "b"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [[0.2, 0.8], [0.7, 0.3]])
            _out, state = self._editor_state(tmp, [q2], ids, None)
            digest = state["inputs"][0]["sha256"]
            state["inputs"][0]["sha256"] = digest[:-1] + ("0" if digest[-1] != "0" else "1")
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(state, handle)
            with self.assertRaises(SystemExit) as caught:
                qbar.main(["--q", q2, "--ids", ids, "--state", path, "--outdir", os.path.join(tmp, "out")])
            self.assertIn(q2, str(caught.exception))

    def test_unknown_iid_names_the_id(self):
        import json
        names = ["a", "b"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [[0.2, 0.8], [0.7, 0.3]])
            _out, state = self._editor_state(tmp, [q2], ids, None)
            state["sample_order"] = list(state["sample_order"]) + ["not-in-the-file"]
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(state, handle)
            with self.assertRaises(SystemExit) as caught:
                qbar.main(["--q", q2, "--ids", ids, "--state", path, "--outdir", os.path.join(tmp, "out")])
            self.assertIn("not-in-the-file", str(caught.exception))

    def test_missing_iid_names_the_id(self):
        import json
        names = ["a", "b"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [[0.2, 0.8], [0.7, 0.3]])
            _out, state = self._editor_state(tmp, [q2], ids, None)
            state["sample_order"] = [state["sample_order"][0]]
            state["sample_groups"] = [state["sample_groups"][0]]
            missing = names[1] if state["sample_order"][0] == names[0] else names[0]
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(state, handle)
            with self.assertRaises(SystemExit) as caught:
                qbar.main(["--q", q2, "--ids", ids, "--state", path, "--outdir", os.path.join(tmp, "out")])
            self.assertIn(missing, str(caught.exception))

    def test_bad_schema_version(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a"])
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [[0.4, 0.6]])
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"schema": "qbar-state", "schema_version": 2}, handle)
            with self.assertRaises(SystemExit) as caught:
                qbar.main(["--q", q2, "--ids", ids, "--state", path, "--outdir", os.path.join(tmp, "out")])
            self.assertIn("schema_version must be 1, got 2", str(caught.exception))

    def test_k_and_align_method_name_both_values(self):
        import json
        names = ["a", "b"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [[0.2, 0.8], [0.7, 0.3]])
            _out, state = self._editor_state(tmp, [q2], ids, None)
            bad_k = json.loads(json.dumps(state))
            bad_k["k"] = [9]
            path = os.path.join(tmp, "k.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(bad_k, handle)
            with self.assertRaises(SystemExit) as caught:
                qbar.main(["--q", q2, "--ids", ids, "--state", path, "--outdir", os.path.join(tmp, "k-out")])
            text = str(caught.exception)
            self.assertIn("9", text)
            self.assertIn("2", text)
            bad_method = json.loads(json.dumps(state))
            bad_method["align_method"] = "hungarian"
            path = os.path.join(tmp, "method.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(bad_method, handle)
            with self.assertRaises(SystemExit) as caught:
                qbar.main(["--q", q2, "--ids", ids, "--state", path, "--outdir", os.path.join(tmp, "m-out")])
            text = str(caught.exception)
            self.assertIn("hungarian", text)
            self.assertIn("greedy", text)

    def test_swap_exchanges_perm_columns(self):
        import json
        names = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            groups = self._groups(tmp, names, ["A", "A", "B", "B"])
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [
                [0.9, 0.1],
                [0.8, 0.2],
                [0.2, 0.8],
                [0.1, 0.9],
            ])
            q3 = self._write_q(os.path.join(tmp, "t.3.Q"), [
                [0.8, 0.1, 0.1],
                [0.7, 0.2, 0.1],
                [0.1, 0.2, 0.7],
                [0.1, 0.1, 0.8],
            ])
            plain, state = self._editor_state(tmp, [q2, q3], ids, groups)
            _swap_columns_in_state(state, 2, 0, 1)
            path = os.path.join(tmp, "swapped.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(state, handle)
            replay = os.path.join(tmp, "replay")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--state", path, "--outdir", replay,
            ])
            with open(os.path.join(plain, "perm_K2.tsv"), encoding="utf-8") as handle:
                before = handle.read().splitlines()
            with open(os.path.join(replay, "perm_K2.tsv"), encoding="utf-8") as handle:
                after = handle.read().splitlines()
            self.assertEqual(before[0], after[0])
            body = before[1:]
            expected = []
            swapped = [body[1], body[0]]
            for index, row in enumerate(swapped, start=1):
                parts = row.split("\t")
                parts[0] = "C%d" % index
                expected.append("\t".join(parts))
            self.assertEqual(after[1:], expected)
            self.assertNotEqual(body, expected)
            with open(os.path.join(plain, "perm_K3.tsv"), encoding="utf-8") as handle:
                k3_before = handle.read()
            with open(os.path.join(replay, "perm_K3.tsv"), encoding="utf-8") as handle:
                k3_after = handle.read()
            self.assertEqual(k3_before, k3_after)
            with open(os.path.join(plain, "order.tsv"), encoding="utf-8") as handle:
                order_before = handle.read()
            with open(os.path.join(replay, "order.tsv"), encoding="utf-8") as handle:
                order_after = handle.read()
            self.assertEqual(order_before, order_after)

    def test_bad_colour_uses_the_colour_message(self):
        import json
        names = ["a", "b"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [[0.2, 0.8], [0.7, 0.3]])
            _out, state = self._editor_state(tmp, [q2], ids, None)
            state["clusters"]["2"][0]["colour"] = "#12gg33"
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(state, handle)
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", q2, "--ids", ids, "--state", path,
                    "--outdir", os.path.join(tmp, "out"),
                ])
            message = str(caught.exception)
            self.assertIn("#rrggbb", message)
            self.assertIn("#12gg33", message)

    def test_color_flag_rejects_non_hex(self):
        names = ["a", "b"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [[0.2, 0.8], [0.7, 0.3]])
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", q2, "--ids", ids, "--color", "C1=#12gg33",
                    "--outdir", os.path.join(tmp, "out"),
                ])
            message = str(caught.exception)
            self.assertIn("#rrggbb", message)
            self.assertIn("#12gg33", message)

    def test_k3_swap_scores_match_displayed_columns(self):
        import json
        from qbar.align import col_pearson
        names = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [
                [1, 0],
                [1, 0],
                [0, 1],
                [0, 1],
            ])
            q3 = self._write_q(os.path.join(tmp, "t.3.Q"), [
                [1, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 1, 0],
            ])
            plain = os.path.join(tmp, "plain")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--align-report", "--outdir", plain,
            ])
            _editor, state = self._editor_state(tmp, [q2, q3], ids, None)
            _swap_columns_in_state(state, 3, 0, 1)
            path = os.path.join(tmp, "swapped.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(state, handle)
            replay = os.path.join(tmp, "replay")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--state", path,
                "--align-report", "--outdir", replay,
            ])
            mats = {}
            for k, src in ((2, q2), (3, q3)):
                raw = np.loadtxt(src)
                with open(os.path.join(replay, "perm_K%d.tsv" % k), encoding="utf-8") as handle:
                    rows = handle.read().splitlines()[1:]
                order = [int(line.split("\t")[1]) - 1 for line in rows]
                mats[k] = raw[:, order]

            def report_rows(directory):
                found = []
                with open(os.path.join(directory, "align_report.tsv"), encoding="utf-8") as handle:
                    lines = handle.read().splitlines()
                header = lines[0].split("\t")
                for line in lines[1:]:
                    item = dict(zip(header, line.split("\t")))
                    if item["K_to"] == "3" and item["matched_from"] != "new":
                        found.append(item)
                return found

            plain_rows = report_rows(plain)
            swapped_rows = report_rows(replay)
            self.assertGreaterEqual(len(swapped_rows), 1)
            self.assertEqual(len(plain_rows), len(swapped_rows))
            for row in swapped_rows:
                column = int(row["column"][1:]) - 1
                expected = col_pearson(mats[2][:, column], mats[3][:, column])
                shown = "%.3f" % expected
                self.assertEqual(row["similarity"], shown)
                self.assertEqual(row["pearson"], shown)
                self.assertEqual(
                    (float(row["similarity"]) > 0) - (float(row["similarity"]) < 0),
                    (float(row["pearson"]) > 0) - (float(row["pearson"]) < 0),
                )
            self.assertNotEqual(
                [row["similarity"] for row in plain_rows],
                [row["similarity"] for row in swapped_rows],
            )

    def test_k3_swap_moves_unmatched_column_to_c1(self):
        import json
        names = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [
                [1, 0],
                [1, 0],
                [0, 1],
                [0, 1],
            ])
            q3 = self._write_q(os.path.join(tmp, "t.3.Q"), [
                [1, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 1, 0],
            ])
            _editor, state = self._editor_state(tmp, [q2, q3], ids, None)
            _swap_columns_in_state(state, 3, 0, 2)
            path = os.path.join(tmp, "swapped.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(state, handle)
            replay = os.path.join(tmp, "replay")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--state", path,
                "--align-report", "--outdir", replay,
            ])
            with open(os.path.join(replay, "align_report.tsv"), encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            header = lines[0].split("\t")
            rows = []
            for line in lines[1:]:
                item = dict(zip(header, line.split("\t")))
                if item["K_to"] == "3":
                    rows.append(item)
            by_column = {item["column"]: item for item in rows}
            self.assertEqual(by_column["C1"]["matched_from"], "new")
            self.assertEqual(by_column["C1"]["similarity"], "NA")
            self.assertEqual(by_column["C1"]["pearson"], "NA")
            self.assertEqual(by_column["C2"]["matched_from"], "C2")
            self.assertEqual(by_column["C2"]["similarity"], "1.000")
            self.assertEqual(by_column["C2"]["pearson"], "1.000")
            self.assertEqual(by_column["C3"]["matched_from"], "C1")
            self.assertEqual(by_column["C3"]["similarity"], "1.000")
            self.assertEqual(by_column["C3"]["pearson"], "1.000")
            with open(os.path.join(replay, "align.tsv"), encoding="utf-8") as handle:
                align_lines = handle.read().splitlines()
            k3 = [line for line in align_lines if line.startswith("3\t")]
            self.assertEqual(k3, ["3\t4\tNA 1.000 1.000"])

    def test_python_apply_swaps_one_k(self):
        from qbar.state import apply_state
        matrix = np.array([[0.2, 0.8], [0.9, 0.1]], dtype=float)
        state = {
            "schema": "qbar-state",
            "schema_version": 1,
            "k": [2],
            "align_method": "greedy",
            "sample_order": ["a", "b"],
            "group_order": ["A"],
            "sample_groups": ["A", "A"],
            "swaps": {"2": [0, 1]},
            "clusters": {"2": [
                {"name": "C1", "colour": "#111111"},
                {"name": "C2", "colour": "#222222"},
            ]},
            "alignment_overridden": False,
        }
        edited = _swap_columns_in_state(state, 2, 0, 1)
        self.assertEqual(edited["swaps"]["2"], [1, 0])
        self.assertEqual(edited["clusters"]["2"][0]["name"], "C2")
        self.assertTrue(edited["alignment_overridden"])
        out = apply_state({
            "iids": ["a", "b"],
            "groups": ["A", "A"],
            "aligned": {2: matrix.copy()},
            "perm": {2: [0, 1]},
            "hexes": {2: ["#aaaaaa", "#bbbbbb"]},
            "order": [0, 1],
            "align_method": "greedy",
            "language": "en",
        }, edited)
        self.assertTrue(np.allclose(out["aligned"][2][:, 0], matrix[:, 1]))
        self.assertTrue(np.allclose(out["aligned"][2][:, 1], matrix[:, 0]))
        self.assertEqual(out["perm"][2], [1, 0])
        self.assertEqual(out["hexes"][2], ["#222222", "#111111"])
        self.assertEqual(out["names"][2], ["C2", "C1"])
        self.assertEqual(out["order"], [0, 1])

    def test_state_with_color_or_order_file_errors(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a"])
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [[0.4, 0.6]])
            path = os.path.join(tmp, "state.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"schema": "qbar-state", "schema_version": 1}, handle)
            out = os.path.join(tmp, "out")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", q2, "--ids", ids, "--state", path,
                    "--color", "C1=#112233", "--outdir", out,
                ])
            self.assertIn("--color", str(caught.exception))
            color_file = os.path.join(tmp, "colours.tsv")
            with open(color_file, "w", encoding="utf-8") as handle:
                handle.write("C1\t#112233\n")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", q2, "--ids", ids, "--state", path,
                    "--color-file", color_file, "--outdir", out,
                ])
            self.assertIn("--color-file", str(caught.exception))
            order_file = os.path.join(tmp, "order.txt")
            with open(order_file, "w", encoding="utf-8") as handle:
                handle.write("a\n")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", q2, "--ids", ids, "--state", path,
                    "--order-file", order_file, "--outdir", out,
                ])
            self.assertIn("--order-file", str(caught.exception))

    def test_editor_round_trip_matches_except_args_and_editor_files(self):
        import json
        names = ["a", "b", "c"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            groups = self._groups(tmp, names, ["A", "A", "B"])
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [
                [0.2, 0.8],
                [0.3, 0.7],
                [0.9, 0.1],
            ])
            q3 = self._write_q(os.path.join(tmp, "t.3.Q"), [
                [0.2, 0.1, 0.7],
                [0.2, 0.2, 0.6],
                [0.8, 0.1, 0.1],
            ])
            first = os.path.join(tmp, "first")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--editor", "--outdir", first,
            ])
            html_path = os.path.join(first, "editor.html")
            with open(html_path, encoding="utf-8") as handle:
                html = handle.read()
            _assert_html_offline(self, html)
            embedded = _html_payload_id(html, "qbar-state")
            with open(os.path.join(first, "state.json"), encoding="utf-8") as handle:
                written = json.load(handle)
            self.assertEqual(embedded, written)
            replay_path = os.path.join(tmp, "replay.json")
            with open(replay_path, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(embedded, handle)
                handle.write("\n")
            second = os.path.join(tmp, "second")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--state", replay_path, "--outdir", second,
            ])
            self.assertFalse(os.path.exists(os.path.join(second, "editor.html")))
            self.assertFalse(os.path.exists(os.path.join(second, "state.json")))
            skip = {"args.txt", "editor.html", "state.json"}
            left = set(os.listdir(first)) - skip
            right = set(os.listdir(second)) - skip
            self.assertEqual(left, right)
            for name in sorted(left):
                with open(os.path.join(first, name), "rb") as handle:
                    before = handle.read()
                with open(os.path.join(second, name), "rb") as handle:
                    after = handle.read()
                if name.lower().endswith(".pdf"):
                    self.assertEqual(
                        _pdf_without_dates(os.path.join(first, name)),
                        _pdf_without_dates(os.path.join(second, name)),
                        name,
                    )
                else:
                    self.assertEqual(before, after, name)

    def test_state_records_base_names_only(self):
        import json
        names = ["a", "b"]
        with tempfile.TemporaryDirectory() as tmp:
            batch = os.path.join(tmp, "batch")
            os.makedirs(batch)
            ids = self._ids(batch, names)
            groups = self._groups(batch, names, ["A", "B"])
            q2 = self._write_q(os.path.join(batch, "t.2.Q"), [[0.2, 0.8], [0.6, 0.4]])
            out, state = self._editor_state(tmp, [q2], ids, groups)
            for item in state["inputs"]:
                self.assertNotIn(os.sep, item["name"])
                if os.altsep:
                    self.assertNotIn(os.altsep, item["name"])
            with open(os.path.join(out, "state.json"), encoding="utf-8") as handle:
                raw = handle.read()
            with open(os.path.join(out, "editor.html"), encoding="utf-8") as handle:
                html = handle.read()
            embedded = _html_payload_id(html, "qbar-state")
            for item in embedded["inputs"]:
                self.assertNotIn(os.sep, item["name"])
            self.assertNotIn(os.path.abspath(batch), raw)
            self.assertNotIn(os.path.abspath(batch), html)
            self.assertEqual(
                sorted(item["name"] for item in state["inputs"]),
                ["groups.tsv", "ids.txt", "t.2.Q"],
            )
            self.assertTrue(json.dumps(state))

    def test_default_writes_no_editor_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b"])
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [[0.2, 0.8], [0.7, 0.3]])
            out = os.path.join(tmp, "out")
            qbar.main(["--q", q2, "--ids", ids, "--outdir", out])
            self.assertFalse(os.path.exists(os.path.join(out, "editor.html")))
            self.assertFalse(os.path.exists(os.path.join(out, "state.json")))

    def test_node_apply_edit_or_skip(self):
        import json
        import subprocess
        node = _node_bin()
        if not node:
            self.skipTest("node is not installed")
        names = ["a", "b"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, names)
            q2 = self._write_q(os.path.join(tmp, "t.2.Q"), [[0.25, 0.75], [0.8, 0.2]])
            out, _state = self._editor_state(tmp, [q2], ids, None)
            with open(os.path.join(out, "editor.html"), encoding="utf-8") as handle:
                script = _html_script(handle.read(), "qbar-draw")
            self.assertNotIn("//", script)
            self.assertNotIn("http", script.lower())
            harness = "\n".join([
                'var fs = require("fs");',
                'var assert = require("assert");',
                'var src = fs.readFileSync(process.argv[2], "utf8");',
                'var api = new Function(src + "\\nreturn {applyEdit: applyEdit, orderTxt: orderTxt, coloursTsv: coloursTsv};")();',
                "var state = {",
                '  schema: "qbar-state",',
                "  schema_version: 1,",
                '  group_order: ["A", "B"],',
                '  sample_order: ["a1", "a2", "b1", "b2"],',
                '  sample_groups: ["A", "A", "B", "B"],',
                "  k: [2],",
                '  clusters: {"2": [',
                '    {name: "C1", colour: "#111111"},',
                '    {name: "C2", colour: "#222222"}',
                "  ]},",
                '  swaps: {"2": [0, 1]},',
                "  alignment_overridden: false",
                "};",
                'var moved = api.applyEdit(state, {op: "move", iid: "a2", index: 0});',
                'assert.deepStrictEqual(moved.sample_order, ["a2", "a1", "b1", "b2"]);',
                'assert.deepStrictEqual(moved.sample_groups, ["A", "A", "B", "B"]);',
                'assert.strictEqual(state.sample_order[0], "a1");',
                'var grouped = api.applyEdit(state, {op: "reorder_groups", groups: ["B", "A"]});',
                'assert.deepStrictEqual(grouped.group_order, ["B", "A"]);',
                'assert.deepStrictEqual(grouped.sample_order, ["b1", "b2", "a1", "a2"]);',
                'assert.deepStrictEqual(grouped.sample_groups, ["B", "B", "A", "A"]);',
                'var swapped = api.applyEdit(state, {op: "swap", k: 2, i: 0, j: 1});',
                'assert.deepStrictEqual(swapped.swaps["2"], [1, 0]);',
                'assert.strictEqual(swapped.clusters["2"][0].name, "C2");',
                'assert.strictEqual(swapped.clusters["2"][0].colour, "#222222");',
                'assert.strictEqual(swapped.clusters["2"][1].colour, "#111111");',
                "assert.strictEqual(swapped.alignment_overridden, true);",
                'assert.deepStrictEqual(state.swaps["2"], [0, 1]);',
                'var bare = api.applyEdit(state, {op: "swap", i: 0, j: 1});',
                'assert.deepStrictEqual(bare.swaps["2"], [1, 0]);',
                'var renamed = api.applyEdit(state, {op: "rename", k: 2, column: 0, name: "East"});',
                'assert.strictEqual(renamed.clusters["2"][0].name, "East");',
                'assert.strictEqual(renamed.clusters["2"][1].name, "C2");',
                'var coloured = api.applyEdit(state, {op: "colour", k: 2, column: 1, colour: "#abcdef"});',
                'assert.strictEqual(coloured.clusters["2"][1].colour, "#abcdef");',
                'assert.strictEqual(state.clusters["2"][1].colour, "#222222");',
                'assert.strictEqual(api.orderTxt(moved), "a2\\na1\\nb1\\nb2\\n");',
                'assert.strictEqual(api.coloursTsv(coloured), "C1\\t#111111\\nC2\\t#abcdef\\n");',
                "",
            ])
            script_path = os.path.join(tmp, "draw.js")
            harness_path = os.path.join(tmp, "edit.js")
            with open(script_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(script)
            with open(harness_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(harness)
            checked = subprocess.run([node, "--check", script_path], capture_output=True, text=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            ran = subprocess.run([node, harness_path, script_path], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stderr + ran.stdout)
            self.assertIn("v", subprocess.run([node, "--version"], capture_output=True, text=True).stdout)


def _html_payload_id(html, ident):
    import json
    return json.loads(_html_script(html, ident).strip())


def json_load(handle):
    import json
    return json.load(handle)


try:
    import yaml as _yaml_mod
except ImportError:
    _yaml_mod = None


def _column_r(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    left = left - left.mean()
    right = right - right.mean()
    left_norm = np.sqrt(np.dot(left, left))
    right_norm = np.sqrt(np.dot(right, right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def _score_matrix(q_prev, q_new):
    scores = np.zeros((q_prev.shape[1], q_new.shape[1]))
    for old in range(q_prev.shape[1]):
        for new in range(q_new.shape[1]):
            scores[old, new] = _column_r(q_prev[:, old], q_new[:, new])
    return scores


def _greedy_perm(scores):
    used = set()
    perm = []
    for old in range(scores.shape[0]):
        best_j = None
        best_v = None
        for new in range(scores.shape[1]):
            if new in used:
                continue
            if best_v is None or scores[old, new] > best_v:
                best_v = scores[old, new]
                best_j = new
        used.add(best_j)
        perm.append(best_j)
    rest = [new for new in range(scores.shape[1]) if new not in used]
    return perm + rest


def _hungarian_perm(scores):
    import itertools
    n_old, n_new = scores.shape
    best = None
    best_score = None
    second = None
    for choice in itertools.permutations(range(n_new), n_old):
        score = sum(scores[old, choice[old]] for old in range(n_old))
        if best_score is None or score > best_score:
            second = best_score
            best_score = score
            used = set(choice)
            rest = [new for new in range(n_new) if new not in used]
            best = list(choice) + rest
        elif second is None or score > second:
            second = score
    return best, best_score, second


class ConfigTests(unittest.TestCase):
    def _matrices(self):
        q2, q3, _mask = AlignTests()._greedy_vs_hungarian_case()
        scores = _score_matrix(q2, q3)
        greedy = _greedy_perm(scores)
        hungarian, best, second = _hungarian_perm(scores)
        self.assertNotEqual(greedy, hungarian)
        self.assertIsNotNone(second)
        self.assertGreater(best - second, 0.05)
        return q2, q3, greedy, hungarian

    def _write_q(self, folder, q2, q3):
        os.makedirs(folder, exist_ok=True)
        paths = []
        for k, matrix in ((2, q2), (3, q3)):
            path = os.path.join(folder, "t.%d.Q" % k)
            np.savetxt(path, matrix + 1e-6, fmt="%.6f")
            paths.append(path)
        ids = os.path.join(folder, "ids.txt")
        with open(ids, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("".join("s%d\n" % i for i in range(q2.shape[0])))
        return paths, ids

    def _yaml(self, path, text):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            if not text.endswith("\n"):
                handle.write("\n")

    def _perm_raw(self, out, k=3):
        with open(os.path.join(out, "perm_K%d.tsv" % k), encoding="utf-8") as handle:
            rows = handle.read().splitlines()[1:]
        return [line.split("\t")[1] for line in rows]

    def _raw_labels(self, perm):
        return [str(index + 1) for index in perm]

    def _read_resolved(self, out):
        import json
        path = os.path.join(out, "config_resolved.json")
        with open(path, encoding="utf-8") as handle:
            raw = handle.read()
        self.assertTrue(raw.endswith("\n"))
        data = json.loads(raw)
        again = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True)
        if not again.endswith("\n"):
            again += "\n"
        self.assertEqual(raw, again)
        return data, raw

    def _assert_file_values_have_no_slash(self, data, forbidden):
        from qbar.config import FILE_DESTS
        for dest in FILE_DESTS:
            value = data[dest]
            if value is None:
                continue
            if isinstance(value, list):
                for item in value:
                    self.assertNotIn("/", str(item))
            else:
                self.assertNotIn("/", str(value))
        self.assertNotIn("/", data["config_file"])
        self.assertNotIn("/", data["config_sha256"])
        blob = json_dumps(data)
        self.assertNotIn(forbidden, blob)
        for value in data["sources"].values():
            self.assertIn(value, ("cli", "config", "default"))

    def test_yaml_import_is_inside_load_config(self):
        import inspect
        import qbar.config as config_mod
        src = inspect.getsource(config_mod)
        before = src.split("def load_config", 1)[0]
        self.assertNotIn("import yaml", before)
        body = inspect.getsource(config_mod.load_config)
        self.assertIn("import yaml", body)
        self.assertIn("safe_load", body)
        self.assertNotIn("unsafe_load", body)
        self.assertNotIn("PIL", src)
        self.assertNotIn("import yaml", inspect.getsource(qbar.cli))

    def test_config_install_message_has_chinese(self):
        from qbar.messages import text
        en = text("config_needs_yaml", "en")
        zh = text("config_needs_yaml", "zh")
        self.assertIn('pip install "qbar[config]"', en)
        self.assertIn('pip install "qbar[config]"', zh)
        self.assertNotIn("qbar[yaml]", en)
        self.assertNotIn("qbar[yaml]", zh)
        self.assertNotEqual(en, zh)

    def test_missing_pyyaml_names_install(self):
        import builtins
        from unittest import mock
        real = builtins.__import__

        def fake(name, *args, **kwargs):
            if name == "yaml" or (isinstance(name, str) and name.startswith("yaml.")):
                raise ImportError("no yaml")
            return real(name, *args, **kwargs)

        removed = {}
        for key in list(sys.modules):
            if key == "yaml" or key.startswith("yaml."):
                removed[key] = sys.modules.pop(key)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = os.path.join(tmp, "run.yaml")
                with open(cfg, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write('title: ""\n')
                with mock.patch("builtins.__import__", side_effect=fake):
                    with self.assertRaises(SystemExit) as caught:
                        qbar.main([
                            "--q", "missing.Q",
                            "--outdir", os.path.join(tmp, "out"),
                            "--config", cfg,
                        ])
                text = str(caught.exception)
                self.assertIn('pip install "qbar[config]"', text)
                self.assertNotIn("qbar[yaml]", text)
                with mock.patch("builtins.__import__", side_effect=fake):
                    with self.assertRaises(SystemExit) as caught_zh:
                        qbar.main([
                            "--q", "missing.Q",
                            "--outdir", os.path.join(tmp, "out"),
                            "--config", cfg,
                            "--language", "zh",
                        ])
                zh = str(caught_zh.exception)
                self.assertIn('pip install "qbar[config]"', zh)
                self.assertNotEqual(zh, text)
        finally:
            sys.modules.update(removed)

    def test_default_run_writes_no_config_resolved(self):
        parser = qbar.build_parser()
        defaults = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertIsNone(defaults.config)
        self.assertEqual(defaults.id_col, "analysis_IID")
        self.assertEqual(defaults.group_col, "Dong_Grp")
        self.assertEqual(defaults.palette, "science")
        self.assertEqual(defaults.align_method, "greedy")
        with tempfile.TemporaryDirectory() as tmp:
            qpath = os.path.join(tmp, "t.2.Q")
            np.savetxt(qpath, [[0.2, 0.8], [0.7, 0.3]], fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("a\nb\n")
            out = os.path.join(tmp, "out")
            qbar.main(["--q", qpath, "--ids", ids, "--outdir", out])
            self.assertTrue(os.path.isfile(os.path.join(out, "order.tsv")))
            self.assertFalse(os.path.exists(os.path.join(out, "config_resolved.json")))
            with open(os.path.join(out, "args.txt"), encoding="utf-8") as handle:
                self.assertNotIn("--config", handle.readline())

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_config_hungarian_without_cli_flag(self):
        import hashlib
        import json
        q2, q3, greedy, hungarian = self._matrices()
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "nested")
            paths, ids = self._write_q(nested, q2, q3)
            cfg = os.path.join(nested, "run.yaml")
            self._yaml(cfg, "align_method: hungarian\n")
            self.assertEqual(qbar.config.load_config(cfg)["align_method"], "hungarian")
            out = os.path.join(nested, "out")
            qbar.main([
                "--q", paths[0], paths[1],
                "--ids", ids,
                "--config", cfg,
                "--outdir", out,
            ])
            self.assertEqual(self._perm_raw(out), self._raw_labels(hungarian))
            self.assertNotEqual(self._perm_raw(out), self._raw_labels(greedy))
            data, raw = self._read_resolved(out)
            self.assertNotIn(tmp, raw)
            self._assert_file_values_have_no_slash(data, tmp)
            self.assertEqual(data["align_method"], "hungarian")
            self.assertEqual(data["sources"]["align_method"], "config")
            self.assertEqual(data["sources"]["q"], "cli")
            self.assertEqual(data["sources"]["palette"], "default")
            self.assertEqual(data["sources"]["config"], "cli")
            self.assertEqual(data["q"], ["t.2.Q", "t.3.Q"])
            self.assertEqual(data["ids"], "ids.txt")
            self.assertEqual(data["outdir"], "out")
            self.assertEqual(data["config"], "run.yaml")
            self.assertEqual(data["config_file"], "run.yaml")
            with open(cfg, "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
            self.assertEqual(data["config_sha256"], digest)
            self.assertNotIn("state_override", data)
            meta = {"sources", "config_file", "config_sha256"}
            self.assertEqual(set(data["sources"]), set(data) - meta)
            with open(os.path.join(out, "args.txt"), encoding="utf-8") as handle:
                self.assertIn("--config", handle.readline())
            self.assertEqual(list(data), sorted(data))
            self.assertIsNone(data["state"])

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_explicit_default_beats_config(self):
        q2, q3, greedy, hungarian = self._matrices()
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "nested")
            paths, ids = self._write_q(nested, q2, q3)
            cfg = os.path.join(nested, "run.yaml")
            self._yaml(cfg, "\n".join([
                "align_method: hungarian",
                "palette: classic",
                "width: 11",
                "",
            ]))
            out = os.path.join(nested, "out")
            qbar.main([
                "--q", paths[0], paths[1],
                "--ids", ids,
                "--config", cfg,
                "--align-method", "greedy",
                "--palette", "science",
                "--width", "2200",
                "--outdir", out,
            ])
            self.assertEqual(self._perm_raw(out), self._raw_labels(greedy))
            self.assertNotEqual(self._perm_raw(out), self._raw_labels(hungarian))
            data, raw = self._read_resolved(out)
            self.assertNotIn(tmp, raw)
            self._assert_file_values_have_no_slash(data, tmp)
            self.assertEqual(data["align_method"], "greedy")
            self.assertEqual(data["sources"]["align_method"], "cli")
            self.assertEqual(data["palette"], "science")
            self.assertEqual(data["sources"]["palette"], "cli")
            self.assertEqual(data["width"], 2200)
            self.assertEqual(data["sources"]["width"], "cli")

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_unknown_config_key_names_the_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, "not_a_real_option: 1\n")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", "missing.Q",
                    "--outdir", os.path.join(tmp, "out"),
                    "--config", cfg,
                ])
            self.assertIn("not_a_real_option", str(caught.exception))
            self.assertFalse(os.path.exists(os.path.join(tmp, "out", "config_resolved.json")))

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_bad_config_type_names_the_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, "width: wide\n")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", "missing.Q",
                    "--outdir", os.path.join(tmp, "out"),
                    "--config", cfg,
                ])
            text = str(caught.exception)
            self.assertIn("width", text)
            self.assertIn("int", text)
            self.assertIn("str", text)

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_unquoted_off_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, "color_lock: off\n")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", "missing.Q",
                    "--outdir", os.path.join(tmp, "out"),
                    "--config", cfg,
                ])
            text = str(caught.exception)
            self.assertIn("color_lock", text)
            self.assertIn("bool", text)

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_config_top_level_must_be_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, "- a\n- b\n")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", "missing.Q",
                    "--outdir", os.path.join(tmp, "out"),
                    "--config", cfg,
                ])
            self.assertIn("mapping", str(caught.exception))

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_config_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, "config: other.yaml\n")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", "missing.Q",
                    "--outdir", os.path.join(tmp, "out"),
                    "--config", cfg,
                ])
            self.assertIn("config", str(caught.exception).lower())
            self.assertIn("cannot set", str(caught.exception))

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_duplicate_dest_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, "align_method: greedy\nalign-method: hungarian\n")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", "missing.Q",
                    "--outdir", os.path.join(tmp, "out"),
                    "--config", cfg,
                ])
            self.assertIn("align_method", str(caught.exception))

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_hyphenated_key_maps_to_dest(self):
        q2, q3, _greedy, hungarian = self._matrices()
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "nested")
            paths, ids = self._write_q(nested, q2, q3)
            cfg = os.path.join(nested, "run.yaml")
            self._yaml(cfg, "align-method: hungarian\n")
            out = os.path.join(nested, "out")
            qbar.main([
                "--q", paths[0], paths[1],
                "--ids", ids,
                "--config", cfg,
                "--outdir", out,
            ])
            self.assertEqual(self._perm_raw(out), self._raw_labels(hungarian))
            data, _raw = self._read_resolved(out)
            self.assertEqual(data["sources"]["align_method"], "config")

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_q_and_outdir_may_come_from_config(self):
        import json
        q2, q3, _greedy, hungarian = self._matrices()
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "nested")
            paths, ids = self._write_q(nested, q2, q3)
            out = os.path.join(nested, "out")
            cfg = os.path.join(nested, "run.yaml")
            self._yaml(cfg, "\n".join([
                "q:",
                "  - %s" % json.dumps(paths[0]),
                "  - %s" % json.dumps(paths[1]),
                "ids: %s" % json.dumps(ids),
                "outdir: %s" % json.dumps(out),
                "align_method: hungarian",
                "",
            ]))
            qbar.main(["--config", cfg])
            self.assertEqual(self._perm_raw(out), self._raw_labels(hungarian))
            data, raw = self._read_resolved(out)
            self.assertNotIn(tmp, raw)
            self._assert_file_values_have_no_slash(data, tmp)
            self.assertEqual(data["sources"]["q"], "config")
            self.assertEqual(data["sources"]["outdir"], "config")
            self.assertEqual(data["sources"]["ids"], "config")
            self.assertEqual(data["q"], ["t.2.Q", "t.3.Q"])
            self.assertEqual(data["outdir"], "out")

    def _editor_state(self, tmp, q2, q3):
        nested = os.path.join(tmp, "nested")
        paths, ids = self._write_q(nested, q2, q3)
        editor = os.path.join(nested, "editor")
        qbar.main([
            "--q", paths[0], paths[1],
            "--ids", ids,
            "--editor",
            "--outdir", editor,
        ])
        return paths, ids, os.path.join(editor, "state.json")

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_state_align_override_is_recorded(self):
        import json
        q2, q3, greedy, hungarian = self._matrices()
        with tempfile.TemporaryDirectory() as tmp:
            paths, ids, state = self._editor_state(tmp, q2, q3)
            with open(state, encoding="utf-8") as handle:
                saved = json.load(handle)
            self.assertEqual(saved["align_method"], "greedy")
            cfg = os.path.join(tmp, "nested", "run.yaml")
            self._yaml(cfg, "align_method: hungarian\n")
            out = os.path.join(tmp, "nested", "replay")
            qbar.main([
                "--q", paths[0], paths[1],
                "--ids", ids,
                "--config", cfg,
                "--state", state,
                "--outdir", out,
            ])
            self.assertEqual(self._perm_raw(out), self._raw_labels(greedy))
            self.assertNotEqual(self._perm_raw(out), self._raw_labels(hungarian))
            data, raw = self._read_resolved(out)
            self.assertNotIn(tmp, raw)
            self._assert_file_values_have_no_slash(data, tmp)
            self.assertEqual(data["align_method"], "greedy")
            self.assertEqual(data["sources"]["align_method"], "config")
            self.assertEqual(data["state"], "state.json")
            self.assertEqual(data["sources"]["state"], "cli")
            recorded = data["state_override"]["align_method"]
            self.assertEqual(recorded["config"], "hungarian")
            self.assertEqual(recorded["state"], "greedy")
            self.assertEqual(data["state_override"]["order"], "state")
            self.assertEqual(data["state_override"]["colours"], "state")

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_explicit_align_method_must_match_state(self):
        q2, q3, _greedy, _hungarian = self._matrices()
        with tempfile.TemporaryDirectory() as tmp:
            paths, ids, state = self._editor_state(tmp, q2, q3)
            cfg = os.path.join(tmp, "nested", "run.yaml")
            self._yaml(cfg, "align_method: hungarian\n")
            out = os.path.join(tmp, "nested", "clash")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", paths[0], paths[1],
                    "--ids", ids,
                    "--config", cfg,
                    "--align-method", "hungarian",
                    "--state", state,
                    "--outdir", out,
                ])
            text = str(caught.exception)
            self.assertIn("greedy", text)
            self.assertIn("hungarian", text)
            self.assertFalse(os.path.exists(os.path.join(out, "config_resolved.json")))

    def test_config_help_names_an_explicit_flag(self):
        from qbar.messages import text
        en = text("help_config", "en")
        zh = text("help_config", "zh")
        self.assertIn("wins even when it repeats the default", en)
        self.assertIn("命令行上写了的参数优先，即使它和默认值相同。", zh)
        self.assertNotEqual(en, zh)
        finite_en = text("config_nonfinite", "en", option="jaccard_cut")
        finite_zh = text("config_nonfinite", "zh", option="jaccard_cut")
        self.assertIn("jaccard_cut", finite_en)
        self.assertIn("jaccard_cut", finite_zh)
        self.assertNotEqual(finite_en, finite_zh)
        replaced_en = text("config_replaced_by_state", "en", option="color")
        replaced_zh = text("config_replaced_by_state", "zh", option="color")
        self.assertIn("color", replaced_en)
        self.assertIn("state", replaced_en)
        self.assertIn("color", replaced_zh)
        self.assertNotEqual(replaced_en, replaced_zh)

    def _exit_text(self, argv):
        import io
        from contextlib import redirect_stderr
        buf = io.StringIO()
        with redirect_stderr(buf):
            with self.assertRaises(SystemExit) as caught:
                qbar.main(argv)
        return str(caught.exception), buf.getvalue()

    def test_non_utf8_config_names_the_base_name(self):
        import builtins
        from unittest import mock
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "broken.yaml")
            with open(cfg, "wb") as handle:
                handle.write(b"\xff")
            message, err = self._exit_text([
                "--q", "missing.Q",
                "--outdir", os.path.join(tmp, "out"),
                "--config", cfg,
            ])
            expected = text("config_yaml", "en", name="broken.yaml")
            self.assertEqual(message, expected)
            self.assertNotIn("Traceback", message)
            self.assertNotIn("Traceback", err)
            self.assertNotIn('pip install "qbar[config]"', message)
            real = builtins.__import__

            def fake(name, *args, **kwargs):
                if name == "yaml" or (isinstance(name, str) and name.startswith("yaml.")):
                    raise ImportError("no yaml")
                return real(name, *args, **kwargs)

            removed = {}
            for key in list(sys.modules):
                if key == "yaml" or key.startswith("yaml."):
                    removed[key] = sys.modules.pop(key)
            try:
                with mock.patch("builtins.__import__", side_effect=fake):
                    patched, _err = self._exit_text([
                        "--q", "missing.Q",
                        "--outdir", os.path.join(tmp, "out"),
                        "--config", cfg,
                    ])
                self.assertEqual(patched, expected)
            finally:
                sys.modules.update(removed)

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_invalid_yaml_names_the_base_name(self):
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            for name, body in (("flow.yaml", "a: [\n"), ("bare.yaml", "[\n")):
                cfg = os.path.join(tmp, name)
                with open(cfg, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(body)
                message, err = self._exit_text([
                    "--q", "missing.Q",
                    "--outdir", os.path.join(tmp, "out"),
                    "--config", cfg,
                ])
                self.assertEqual(message, text("config_yaml", "en", name=name))
                self.assertNotIn("Traceback", message)
                self.assertNotIn("Traceback", err)
                self.assertFalse(os.path.exists(os.path.join(tmp, "out", "config_resolved.json")))

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_nonfinite_config_float_names_the_key(self):
        from qbar.messages import text
        bodies = (
            "jaccard_cut: .nan\n",
            "jaccard_cut: .inf\n",
            "jaccard_cut: -.inf\n",
            'jaccard_cut: "NaN"\n',
        )
        expected = text("config_nonfinite", "en", option="jaccard_cut")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "run.yaml")
            for body in bodies:
                self._yaml(cfg, body)
                message, err = self._exit_text([
                    "--q", "missing.Q",
                    "--outdir", os.path.join(tmp, "out"),
                    "--config", cfg,
                ])
                self.assertEqual(message, expected)
                self.assertNotIn("Traceback", message)
                self.assertNotIn("Traceback", err)

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_cli_nan_with_config_names_the_key(self):
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, 'title: ""\n')
            out = os.path.join(tmp, "out")
            message, err = self._exit_text([
                "--q", "missing.Q",
                "--ids", "ids.txt",
                "--config", cfg,
                "--jaccard-cut", "nan",
                "--outdir", out,
            ])
            self.assertEqual(message, text("config_nonfinite", "en", option="jaccard_cut"))
            self.assertNotIn("Traceback", message)
            self.assertNotIn("Traceback", err)
            self.assertFalse(os.path.exists(os.path.join(out, "config_resolved.json")))

    def _tiny_state(self, tmp):
        folder = os.path.join(tmp, "src")
        os.makedirs(folder)
        qpath = os.path.join(folder, "t.2.Q")
        np.savetxt(qpath, [[0.2, 0.8], [0.7, 0.3]], fmt="%.6f")
        ids = os.path.join(folder, "ids.txt")
        with open(ids, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("a\nb\n")
        editor = os.path.join(tmp, "editor")
        qbar.main(["--q", qpath, "--ids", ids, "--editor", "--outdir", editor])
        return qpath, ids, os.path.join(editor, "state.json")

    def _stderr_main(self, argv):
        import io
        from contextlib import redirect_stderr
        buf = io.StringIO()
        with redirect_stderr(buf):
            qbar.main(argv)
        return buf.getvalue()

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_config_color_is_replaced_by_state(self):
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            qpath, ids, state = self._tiny_state(tmp)
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, 'color:\n  - "C1=#112233"\n')
            out = os.path.join(tmp, "out")
            err = self._stderr_main([
                "--q", qpath, "--ids", ids, "--config", cfg, "--state", state, "--outdir", out,
            ])
            self.assertEqual(err.strip(), text("config_replaced_by_state", "en", option="color"))
            data, raw = self._read_resolved(out)
            self.assertNotIn(tmp, raw)
            self._assert_file_values_have_no_slash(data, tmp)
            self.assertEqual(data["color"], [])
            self.assertEqual(data["sources"]["color"], "config")
            self.assertEqual(data["state_override"]["color"], {
                "config": ["C1=#112233"],
                "used": "state",
            })
            self.assertEqual(data["state_override"]["order"], "state")
            self.assertEqual(data["state_override"]["colours"], "state")
            with open(os.path.join(out, "perm_K2.tsv"), encoding="utf-8") as handle:
                self.assertNotIn("112233", handle.read().lower())

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_config_color_file_is_replaced_by_state(self):
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            qpath, ids, state = self._tiny_state(tmp)
            nested = os.path.join(tmp, "nested")
            os.makedirs(nested)
            color_file = os.path.join(nested, "colours.tsv")
            with open(color_file, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("C1 #112233\n")
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, "color_file: %s\n" % json_dumps(color_file))
            out = os.path.join(tmp, "out")
            err = self._stderr_main([
                "--q", qpath, "--ids", ids, "--config", cfg, "--state", state, "--outdir", out,
            ])
            self.assertEqual(err.strip(), text("config_replaced_by_state", "en", option="color_file"))
            data, raw = self._read_resolved(out)
            self.assertNotIn(tmp, raw)
            self._assert_file_values_have_no_slash(data, tmp)
            self.assertIsNone(data["color_file"])
            self.assertEqual(data["sources"]["color_file"], "config")
            recorded = data["state_override"]["color_file"]
            self.assertEqual(recorded, {"config": "colours.tsv", "used": "state"})
            self.assertNotIn("/", recorded["config"])
            with open(os.path.join(out, "perm_K2.tsv"), encoding="utf-8") as handle:
                self.assertNotIn("112233", handle.read().lower())

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_config_order_file_is_replaced_by_state(self):
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            qpath, ids, state = self._tiny_state(tmp)
            nested = os.path.join(tmp, "nested")
            os.makedirs(nested)
            order_file = os.path.join(nested, "order.txt")
            with open(order_file, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("b\na\n")
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, "order_file: %s\n" % json_dumps(order_file))
            out = os.path.join(tmp, "out")
            err = self._stderr_main([
                "--q", qpath, "--ids", ids, "--config", cfg, "--state", state, "--outdir", out,
            ])
            self.assertEqual(err.strip(), text("config_replaced_by_state", "en", option="order_file"))
            data, raw = self._read_resolved(out)
            self.assertNotIn(tmp, raw)
            self._assert_file_values_have_no_slash(data, tmp)
            self.assertIsNone(data["order_file"])
            self.assertEqual(data["sources"]["order_file"], "config")
            self.assertEqual(data["state_override"]["order_file"], {
                "config": "order.txt",
                "used": "state",
            })
            with open(os.path.join(out, "order.tsv"), encoding="utf-8") as handle:
                rows = handle.read().splitlines()
            self.assertEqual([line.split("\t")[1] for line in rows[1:]], ["a", "b"])

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_cli_color_and_order_with_state_still_error(self):
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            qpath, ids, state = self._tiny_state(tmp)
            cfg = os.path.join(tmp, "run.yaml")
            self._yaml(cfg, 'title: ""\n')
            out = os.path.join(tmp, "out")
            base = ["--q", qpath, "--ids", ids, "--config", cfg, "--state", state, "--outdir", out]
            color_message, color_err = self._exit_text(base + ["--color", "C1=#abcdef"])
            self.assertEqual(color_message, text("state_conflict_color", "en"))
            self.assertNotIn("replaced", color_err)
            file_message, file_err = self._exit_text(base + ["--color-file", "colours.tsv"])
            self.assertEqual(file_message, text("state_conflict_color", "en"))
            self.assertNotIn("replaced", file_err)
            order_message, order_err = self._exit_text(base + ["--order-file", "order.txt"])
            self.assertEqual(order_message, text("state_conflict_order", "en"))
            self.assertNotIn("replaced", order_err)
            self._yaml(cfg, 'color:\n  - "C1=#112233"\n')
            both_message, both_err = self._exit_text(base + ["--color", "C1=#abcdef"])
            self.assertEqual(both_message, text("state_conflict_color", "en"))
            self.assertNotIn("replaced", both_err)
            self.assertFalse(os.path.exists(os.path.join(out, "config_resolved.json")))

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_relative_config_paths_use_the_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = os.path.join(tmp, "work")
            cfg_dir = os.path.join(tmp, "cfg")
            os.makedirs(work)
            os.makedirs(cfg_dir)
            qpath = os.path.join(work, "t.2.Q")
            np.savetxt(qpath, [[0.2, 0.8], [0.7, 0.3]], fmt="%.6f")
            with open(os.path.join(work, "ids.txt"), "w", encoding="utf-8", newline="\n") as handle:
                handle.write("a\nb\n")
            cfg = os.path.join(cfg_dir, "run.yaml")
            self._yaml(cfg, "q:\n  - t.2.Q\nids: ids.txt\noutdir: out\n")
            previous = os.getcwd()
            try:
                os.chdir(work)
                qbar.main(["--config", cfg])
            finally:
                os.chdir(previous)
            out = os.path.join(work, "out")
            self.assertTrue(os.path.isfile(os.path.join(out, "order.tsv")))
            self.assertFalse(os.path.isfile(os.path.join(cfg_dir, "t.2.Q")))
            data, raw = self._read_resolved(out)
            self.assertNotIn(tmp, raw)
            self.assertEqual(data["q"], ["t.2.Q"])
            self.assertEqual(data["ids"], "ids.txt")
            self.assertEqual(data["outdir"], "out")
            self.assertEqual(data["sources"]["q"], "config")


def json_dumps(data):
    import json
    return json.dumps(data)


class MapPiesTests(unittest.TestCase):
    def _ids(self, folder, names):
        path = os.path.join(folder, "ids.txt")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("".join("%s\n" % name for name in names))
        return path

    def _groups(self, folder, names, labels):
        path = os.path.join(folder, "groups.tsv")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("analysis_IID\tDong_Grp\n")
            for name, label in zip(names, labels):
                handle.write("%s\t%s\n" % (name, label))
        return path

    def _q(self, path, rows):
        np.savetxt(path, rows, fmt="%.6f")
        return path

    def _sites(self, path, rows):
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("site\tlatitude\tlongitude\tgroup\n")
            for site, lat, lon, group in rows:
                handle.write("%s\t%s\t%s\t%s\n" % (site, lat, lon, group))
        return path

    def _png_bytes(self, image):
        import io
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()

    def test_defaults_and_help(self):
        parser = qbar.build_parser()
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        self.assertEqual(_cli_flag(parser, "--palette").default, "science")
        self.assertIsNone(_cli_flag(parser, "--sites").default)
        self.assertIsNone(_cli_flag(parser, "--basemap-image").default)
        self.assertIsNone(_cli_flag(parser, "--basemap-bbox").default)
        for name in ("--sites", "--basemap-image", "--basemap-bbox"):
            help_s = _cli_flag(parser, name).help or ""
            self.assertTrue(all(ord(ch) < 128 for ch in help_s), help_s)
            self.assertNotIn("\u2013", help_s)
            self.assertNotIn("\u2014", help_s)
        self.assertIn("world file", _cli_flag(parser, "--sites").help or "")
        self.assertIn("map_pies.png", _cli_flag(parser, "--sites").help or "")
        zh = _cli_flag(qbar.build_parser(language="zh"), "--sites").help or ""
        self.assertTrue(any(ord(ch) > 127 for ch in zh))
        self.assertIn("map_pies.png", zh)
        from qbar.config import FILE_DESTS
        self.assertIn("sites", FILE_DESTS)
        self.assertIn("basemap_image", FILE_DESTS)

    def test_two_sites_mean_q_and_wedge_angles(self):
        from qbar.mappies import pies
        sites = [
            {"site": "north", "latitude": 45.0, "longitude": 10.0, "group": "A"},
            {"site": "south", "latitude": 46.0, "longitude": 11.0, "group": "B"},
        ]
        q = np.array([[0.75, 0.25], [0.25, 0.75], [0.0, 1.0]], dtype=float)
        groups = ["A", "A", "B"]
        colours = ["#112233", "#445566"]
        _image, geom = pies(sites, q, groups, colours, ["C1 A", "C2 B"])
        self.assertEqual(geom["width"], 1600)
        self.assertEqual(geom["note"], "longitude, latitude, as given, no projection")
        self.assertEqual(geom["colours"], ["#112233", "#445566"])
        by_site = {pie["site"]: pie for pie in geom["pies"]}
        north = by_site["north"]
        south = by_site["south"]
        self.assertEqual(north["n"], 2)
        self.assertEqual(south["n"], 1)
        self.assertTrue(np.allclose(north["mean_q"], [0.5, 0.5]))
        self.assertTrue(np.allclose(south["mean_q"], [0.0, 1.0]))
        for pie, expected in ((north, [0.5, 0.5]), (south, [0.0, 1.0])):
            self.assertEqual(pie["wedges"][0]["start"], -90.0)
            spans = [wedge["end"] - wedge["start"] for wedge in pie["wedges"]]
            total = sum(pie["mean_q"])
            self.assertAlmostEqual(sum(spans), 360.0)
            for span, value in zip(spans, expected):
                self.assertAlmostEqual(span, 360.0 * value)
                self.assertAlmostEqual(span, 360.0 * value / total)
            self.assertEqual(
                [wedge["colour"] for wedge in pie["wedges"]],
                colours,
            )
        off = np.array([[0.50, 0.52]], dtype=float)
        _image, off_geom = pies(
            [{"site": "only", "latitude": 1.0, "longitude": 2.0, "group": "A"}],
            off, ["A"], colours, ["C1", "C2"],
        )
        spans = [wedge["end"] - wedge["start"] for wedge in off_geom["pies"][0]["wedges"]]
        self.assertAlmostEqual(sum(spans), 360.0)
        self.assertAlmostEqual(spans[0], 360.0 * 0.50 / 1.02)
        self.assertAlmostEqual(spans[1], 360.0 * 0.52 / 1.02)
        self.assertTrue(np.allclose(off_geom["pies"][0]["mean_q"], [0.50, 0.52]))

    def test_clockwise_wedge_uses_the_first_colour_at_three_oclock(self):
        from qbar.mappies import pies
        _image, geom = pies(
            [{"site": "only", "latitude": 0.0, "longitude": 0.0, "group": "A"}],
            np.array([[0.5, 0.5]], dtype=float),
            ["A"],
            ["#ff0000", "#0000ff"],
            ["C1", "C2"],
        )
        pie = geom["pies"][0]
        self.assertAlmostEqual(pie["radius"], 40.0)
        image_px = _image.load()
        right = (
            int(round(pie["x"] + pie["radius"] * 0.45)),
            int(round(pie["y"])),
        )
        left = (
            int(round(pie["x"] - pie["radius"] * 0.45)),
            int(round(pie["y"])),
        )
        right_px = image_px[right]
        left_px = image_px[left]
        self.assertLess(abs(right_px[0] - 255) + right_px[1] + right_px[2], 40)
        self.assertLess(left_px[0] + left_px[1] + abs(left_px[2] - 255), 40)

    def test_radius_sqrt_rule(self):
        from qbar.mappies import pies
        sites = [
            {"site": "small", "latitude": 0.0, "longitude": 0.0, "group": "A"},
            {"site": "large", "latitude": 5.0, "longitude": 5.0, "group": "B"},
        ]
        q = np.vstack([
            np.array([[1.0, 0.0]]),
            np.tile(np.array([[0.0, 1.0]]), (4, 1)),
        ])
        groups = ["A"] + ["B"] * 4
        _image, geom = pies(sites, q, groups, ["#111111", "#222222"])
        radii = {pie["site"]: pie["radius"] for pie in geom["pies"]}
        self.assertAlmostEqual(radii["large"], 40.0)
        self.assertAlmostEqual(radii["small"], 20.0)
        q_big = np.vstack([
            np.array([[1.0, 0.0]]),
            np.tile(np.array([[0.0, 1.0]]), (100, 1)),
        ])
        groups_big = ["A"] + ["B"] * 100
        _image, geom_big = pies(sites, q_big, groups_big, ["#111111", "#222222"])
        radii_big = {pie["site"]: pie["radius"] for pie in geom_big["pies"]}
        self.assertAlmostEqual(radii_big["large"], 40.0)
        self.assertAlmostEqual(40.0 * (1.0 / 100.0) ** 0.5, 4.0)
        self.assertAlmostEqual(radii_big["small"], 6.0)

    def test_same_coordinate_offset_and_warning(self):
        import io
        from contextlib import redirect_stderr
        from qbar.mappies import pies
        sites = [
            {"site": "north", "latitude": 12.0, "longitude": 3.0, "group": "A"},
            {"site": "south", "latitude": 12.0, "longitude": 3.0, "group": "B"},
            {"site": "east", "latitude": 20.0, "longitude": 4.0, "group": "C"},
        ]
        q = np.eye(3)
        buf = io.StringIO()
        with redirect_stderr(buf):
            _image, geom = pies(sites, q, ["A", "B", "C"], ["#111111", "#222222", "#333333"])
        warning = buf.getvalue()
        self.assertIn("north", warning)
        self.assertIn("south", warning)
        self.assertNotIn("east", warning)
        by_site = {pie["site"]: pie for pie in geom["pies"]}
        self.assertAlmostEqual(by_site["south"]["x"] - by_site["north"]["x"], 4.0)
        self.assertAlmostEqual(by_site["south"]["y"], by_site["north"]["y"])
        self.assertAlmostEqual(by_site["north"]["shift_px"], 0.0)
        self.assertAlmostEqual(by_site["south"]["shift_px"], 4.0)
        self.assertAlmostEqual(by_site["east"]["shift_px"], 0.0)

    def test_empty_group_skip_and_all_skipped(self):
        import io
        from contextlib import redirect_stderr
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b", "c"])
            groups = self._groups(tmp, ["a", "b", "c"], ["A", "A", "B"])
            qpath = self._q(os.path.join(tmp, "t.2.Q"), [[0.75, 0.25], [0.25, 0.75], [0.0, 1.0]])
            sites = self._sites(os.path.join(tmp, "sites.tsv"), [
                ("north", "45", "10", "A"),
                ("ghost", "40", "12", "Z"),
            ])
            out = os.path.join(tmp, "out")
            buf = io.StringIO()
            with redirect_stderr(buf):
                qbar.main([
                    "--q", qpath, "--ids", ids, "--groups", groups,
                    "--sites", sites, "--outdir", out,
                ])
            warning = buf.getvalue()
            self.assertIn("ghost", warning)
            self.assertIn("Z", warning)
            with open(os.path.join(out, "map_pies.tsv"), encoding="utf-8") as handle:
                body = handle.read().splitlines()
            self.assertEqual(len(body), 2)
            self.assertNotIn("ghost", body[1])
            self.assertIn("north", body[1])
            skipped = self._sites(os.path.join(tmp, "none.tsv"), [
                ("ghost", "40", "12", "Z"),
            ])
            bad = os.path.join(tmp, "bad")
            err = io.StringIO()
            with self.assertRaises(SystemExit) as caught:
                with redirect_stderr(err):
                    qbar.main([
                        "--q", qpath, "--ids", ids, "--groups", groups,
                        "--sites", skipped, "--outdir", bad,
                    ])
            self.assertEqual(caught.exception.code, text("sites_all_skipped", "en"))
            self.assertIn("ghost", err.getvalue())
            self.assertFalse(os.path.isdir(bad))
            err_zh = io.StringIO()
            with self.assertRaises(SystemExit) as caught_zh:
                with redirect_stderr(err_zh):
                    qbar.main([
                        "--q", qpath, "--ids", ids, "--groups", groups,
                        "--sites", skipped, "--language", "zh",
                        "--outdir", os.path.join(tmp, "badzh"),
                    ])
            self.assertEqual(caught_zh.exception.code, text("sites_all_skipped", "zh"))
            self.assertIn("ghost", err_zh.getvalue())
            self.assertIn("没有样本", err_zh.getvalue())

    def test_duplicate_group_and_site_and_bad_latitude(self):
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a"])
            qpath = self._q(os.path.join(tmp, "t.2.Q"), [[0.4, 0.6]])
            dup = self._sites(os.path.join(tmp, "dup.tsv"), [
                ("north", "10", "20", "A"),
                ("south", "11", "21", "A"),
            ])
            out = os.path.join(tmp, "out")
            with self.assertRaises(SystemExit) as caught:
                qbar.main(["--q", qpath, "--ids", ids, "--sites", dup, "--outdir", out])
            message = str(caught.exception.code)
            self.assertIn("north", message)
            self.assertIn("south", message)
            self.assertIn("A", message)
            self.assertFalse(os.path.isdir(out))
            same = self._sites(os.path.join(tmp, "same.tsv"), [
                ("north", "10", "20", "A"),
                ("north", "11", "21", "B"),
            ])
            with self.assertRaises(SystemExit) as caught_name:
                qbar.main(["--q", qpath, "--ids", ids, "--sites", same, "--outdir", os.path.join(tmp, "out2")])
            self.assertIn("north", str(caught_name.exception.code))
            self.assertIn(text("sites_duplicate_name", "en", site="north"), str(caught_name.exception.code))
            bad = self._sites(os.path.join(tmp, "bad.tsv"), [
                ("north", "95", "20", "A"),
            ])
            with self.assertRaises(SystemExit) as caught_lat:
                qbar.main(["--q", qpath, "--ids", ids, "--sites", bad, "--outdir", os.path.join(tmp, "out3")])
            lat_message = str(caught_lat.exception.code)
            self.assertIn("north", lat_message)
            self.assertIn("95", lat_message)
            odd = self._sites(os.path.join(tmp, "nan.tsv"), [
                ("south", "nan", "10", "A"),
            ])
            with self.assertRaises(SystemExit) as caught_nan:
                qbar.main(["--q", qpath, "--ids", ids, "--sites", odd, "--outdir", os.path.join(tmp, "out4")])
            self.assertIn("south", str(caught_nan.exception.code))
            self.assertIn("nan", str(caught_nan.exception.code))
            far = self._sites(os.path.join(tmp, "lon.tsv"), [
                ("east", "10", "181", "A"),
            ])
            with self.assertRaises(SystemExit) as caught_lon:
                qbar.main(["--q", qpath, "--ids", ids, "--sites", far, "--outdir", os.path.join(tmp, "out5")])
            self.assertIn("east", str(caught_lon.exception.code))
            self.assertIn("181", str(caught_lon.exception.code))
            self.assertFalse(os.path.isdir(os.path.join(tmp, "out5")))

    def test_basemap_pair_missing_and_outside(self):
        import io
        from contextlib import redirect_stderr
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b"])
            groups = self._groups(tmp, ["a", "b"], ["A", "B"])
            qpath = self._q(os.path.join(tmp, "t.2.Q"), [[0.8, 0.2], [0.2, 0.8]])
            sites = self._sites(os.path.join(tmp, "sites.tsv"), [
                ("north", "0", "0", "A"),
                ("away", "40", "50", "B"),
            ])
            image = os.path.join(tmp, "base.png")
            Image.new("RGB", (12, 8), (20, 40, 60)).save(image)
            missing = os.path.join(tmp, "missing.png")
            bogus = ["--q", qpath, "--ids", ids, "--outdir", os.path.join(tmp, "nope")]
            with self.assertRaises(SystemExit) as image_only:
                qbar.main(bogus + ["--basemap-image", image])
            self.assertEqual(image_only.exception.code, text("basemap_pair", "en"))
            with self.assertRaises(SystemExit) as box_only:
                qbar.main(bogus + ["--basemap-bbox", "0,0,1,1"])
            self.assertEqual(box_only.exception.code, text("basemap_pair", "en"))
            with self.assertRaises(SystemExit) as needs:
                qbar.main(bogus + ["--basemap-image", image, "--basemap-bbox", "0,0,1,1"])
            self.assertEqual(needs.exception.code, text("basemap_needs_sites", "en"))
            self.assertFalse(os.path.isdir(os.path.join(tmp, "nope")))
            with self.assertRaises(SystemExit) as gone:
                qbar.main([
                    "--q", qpath, "--ids", ids, "--groups", groups, "--sites", sites,
                    "--basemap-image", missing, "--basemap-bbox", "-10,-10,10,10",
                    "--outdir", os.path.join(tmp, "miss"),
                ])
            self.assertIn(missing, str(gone.exception.code))
            self.assertFalse(os.path.isdir(os.path.join(tmp, "miss")))
            junk = os.path.join(tmp, "junk.png")
            with open(junk, "w", encoding="utf-8") as handle:
                handle.write("not a png")
            with self.assertRaises(SystemExit) as unread:
                qbar.main([
                    "--q", qpath, "--ids", ids, "--groups", groups, "--sites", sites,
                    "--basemap-image", junk, "--basemap-bbox", "-10,-10,10,10",
                    "--outdir", os.path.join(tmp, "junk"),
                ])
            self.assertIn("could not be read", str(unread.exception.code))
            self.assertFalse(os.path.isdir(os.path.join(tmp, "junk")))
            out = os.path.join(tmp, "out")
            buf = io.StringIO()
            with redirect_stderr(buf):
                qbar.main([
                    "--q", qpath, "--ids", ids, "--groups", groups, "--sites", sites,
                    "--basemap-image", image, "--basemap-bbox", "-10,-10,10,10",
                    "--outdir", out,
                ])
            warning = buf.getvalue()
            self.assertIn("away", warning)
            self.assertNotIn("north", warning)
            self.assertTrue(os.path.isfile(os.path.join(out, "map_pies.png")))
            with Image.open(os.path.join(out, "map_pies.png")) as drawn:
                self.assertEqual(drawn.size[0], 1600)

    def test_tsv_sort_k_and_default_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b", "c"])
            groups = self._groups(tmp, ["a", "b", "c"], ["A", "A", "B"])
            q2 = self._q(os.path.join(tmp, "t.2.Q"), [[0.75, 0.25], [0.25, 0.75], [0.0, 1.0]])
            q3 = self._q(os.path.join(tmp, "t.3.Q"), [
                [0.2, 0.3, 0.5],
                [0.2, 0.3, 0.5],
                [0.5, 0.5, 0.0],
            ])
            sites = self._sites(os.path.join(tmp, "sites.tsv"), [
                ("north", "45", "10", "A"),
                ("south", "46", "11", "B"),
            ])
            plain = os.path.join(tmp, "plain")
            qbar.main(["--q", q2, "--ids", ids, "--groups", groups, "--outdir", plain])
            self.assertFalse(os.path.isfile(os.path.join(plain, "map_pies.png")))
            self.assertFalse(os.path.isfile(os.path.join(plain, "map_pies.tsv")))
            out = os.path.join(tmp, "out")
            result = qbar.api.run(qbar.build_parser().parse_args([
                "--q", q2, "--ids", ids, "--groups", groups, "--sites", sites, "--outdir", out,
            ]), [
                "--q", q2, "--ids", ids, "--groups", groups, "--sites", sites, "--outdir", out,
            ])
            names = [os.path.basename(path) for path in result.paths]
            self.assertIn("map_pies.png", names)
            self.assertIn("map_pies.tsv", names)
            with open(os.path.join(out, "map_pies.tsv"), encoding="utf-8") as handle:
                text = handle.read()
            self.assertTrue(text.endswith("\n"))
            lines = text.splitlines()
            self.assertEqual(lines[0], "site\tlatitude\tlongitude\tgroup\tn\tK\tC1\tC2")
            self.assertEqual(lines[1], "north\t45.000000\t10.000000\tA\t2\t2\t0.500000\t0.500000")
            self.assertEqual(lines[2], "south\t46.000000\t11.000000\tB\t1\t2\t0.000000\t1.000000")
            bom = os.path.join(tmp, "bom.tsv")
            with open(bom, "w", encoding="utf-8-sig", newline="\n") as handle:
                handle.write("site\tlatitude\tlongitude\tgroup\n")
                handle.write("north\t45\t10\tA\n")
                handle.write("south\t46\t11\tB\n")
            bom_out = os.path.join(tmp, "bom-out")
            qbar.main([
                "--q", q2, "--ids", ids, "--groups", groups, "--sites", bom, "--outdir", bom_out,
            ])
            with open(os.path.join(bom_out, "map_pies.tsv"), encoding="utf-8") as handle:
                self.assertEqual(handle.readline().startswith("site\t"), True)
            k2 = os.path.join(tmp, "k2")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--sites", sites, "--sort-k", "2", "--outdir", k2,
            ])
            with open(os.path.join(k2, "map_pies.tsv"), encoding="utf-8") as handle:
                k2_lines = handle.read().splitlines()
            self.assertIn("\t2\t", k2_lines[1])
            self.assertTrue(k2_lines[1].endswith("0.500000\t0.500000"))
            largest = os.path.join(tmp, "k3")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--sites", sites, "--outdir", largest,
            ])
            with open(os.path.join(largest, "map_pies.tsv"), encoding="utf-8") as handle:
                header = handle.readline().rstrip("\n")
            self.assertEqual(header, "site\tlatitude\tlongitude\tgroup\tn\tK\tC1\tC2\tC3")
            vector = os.path.join(tmp, "vector")
            qbar.main([
                "--q", q2, "--ids", ids, "--groups", groups,
                "--sites", sites, "--vector", "both", "--outdir", vector,
            ])
            self.assertTrue(os.path.isfile(os.path.join(vector, "map_pies.png")))
            self.assertFalse(os.path.isfile(os.path.join(vector, "map_pies.pdf")))
            self.assertFalse(os.path.isfile(os.path.join(vector, "map_pies.svg")))
            self.assertTrue(os.path.isfile(os.path.join(vector, "bar_K2.svg")))

    def test_colours_match_bar_after_permutation(self):
        from qbar.api import column_owners, legend_lines
        from qbar.mappies import pies
        from qbar.plot_static import TAB10_PALETTE
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b", "c"])
            groups = self._groups(tmp, ["a", "b", "c"], ["A", "A", "B"])
            q2 = self._q(os.path.join(tmp, "t.2.Q"), [[0.80, 0.20], [0.70, 0.30], [0.20, 0.80]])
            q3_rows = [[0.10, 0.70, 0.20], [0.15, 0.65, 0.20], [0.70, 0.10, 0.20]]
            q3 = self._q(os.path.join(tmp, "t.3.Q"), q3_rows)
            sites = self._sites(os.path.join(tmp, "sites.tsv"), [
                ("north", "45", "10", "A"),
                ("south", "46", "11", "B"),
            ])
            argv = [
                "--q", q2, q3, "--ids", ids, "--groups", groups, "--sites", sites,
                "--palette", "tab10", "--outdir", os.path.join(tmp, "out"),
            ]
            result = qbar.api.run(qbar.build_parser().parse_args(argv), argv)
            self.assertNotEqual(list(result.permutations[3]), [0, 1, 2])
            self.assertEqual(list(result.colours[3]), list(TAB10_PALETTE[:3]))
            with open(os.path.join(tmp, "out", "perm_K3.tsv"), encoding="utf-8") as handle:
                hexes = [line.split("\t")[2] for line in handle.read().splitlines()[1:]]
            self.assertEqual(hexes, list(result.colours[3]))
            raw_mean = np.asarray(q3_rows, dtype=float)[:2].mean(axis=0)
            aligned_mean = result.aligned[3][:2].mean(axis=0)
            self.assertFalse(np.allclose(raw_mean, aligned_mean))
            owners = column_owners(result.aligned[3], ["a", "b", "c"], ["A", "A", "B"], {})
            legend = legend_lines(result.aligned[3], ["A", "A", "B"], owners, result.colours[3])
            image, geom = pies(
                [
                    {"site": "north", "latitude": 45.0, "longitude": 10.0, "group": "A"},
                    {"site": "south", "latitude": 46.0, "longitude": 11.0, "group": "B"},
                ],
                result.aligned[3],
                ["A", "A", "B"],
                result.colours[3],
                legend,
                k=3,
            )
            self.assertEqual(geom["colours"], list(result.colours[3]))
            self.assertTrue(np.allclose(geom["pies"][0]["mean_q"], aligned_mean))
            with open(os.path.join(tmp, "out", "map_pies.png"), "rb") as handle:
                self.assertEqual(handle.read(), self._png_bytes(image))
            painted = [
                "--q", q2, q3, "--ids", ids, "--groups", groups, "--sites", sites,
                "--palette", "tab10", "--color", "C1=#112233",
                "--outdir", os.path.join(tmp, "painted"),
            ]
            painted_result = qbar.api.run(qbar.build_parser().parse_args(painted), painted)
            self.assertEqual(painted_result.colours[3][0], "#112233")
            self.assertNotEqual(painted_result.colours[3][0], TAB10_PALETTE[0])
            with open(os.path.join(tmp, "painted", "map_pies.tsv"), encoding="utf-8") as handle:
                row = handle.read().splitlines()[1].split("\t")
            self.assertEqual(row[6], "%.6f" % aligned_mean[0])

    def test_state_colours_match_the_bar(self):
        import json
        from qbar.api import column_owners, legend_lines
        from qbar.mappies import pies
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b"])
            groups = self._groups(tmp, ["a", "b"], ["A", "B"])
            q2 = self._q(os.path.join(tmp, "t.2.Q"), [[0.8, 0.2], [0.25, 0.75]])
            sites = self._sites(os.path.join(tmp, "sites.tsv"), [
                ("north", "10", "20", "A"),
                ("south", "12", "22", "B"),
            ])
            editor = os.path.join(tmp, "editor")
            qbar.main(["--q", q2, "--ids", ids, "--groups", groups, "--editor", "--outdir", editor])
            with open(os.path.join(editor, "state.json"), encoding="utf-8") as handle:
                state = json.load(handle)
            state["clusters"]["2"][0]["colour"] = "#112233"
            state["clusters"]["2"][1]["colour"] = "#445566"
            state["clusters"]["2"][0]["name"] = "Alpha"
            state["clusters"]["2"][1]["name"] = "Beta"
            path = os.path.join(tmp, "state.json")
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(state, handle)
                handle.write("\n")
            argv = [
                "--q", q2, "--ids", ids, "--groups", groups, "--sites", sites,
                "--state", path, "--outdir", os.path.join(tmp, "replay"),
            ]
            result = qbar.api.run(qbar.build_parser().parse_args(argv), argv)
            self.assertEqual(list(result.colours[2]), ["#112233", "#445566"])
            owners = column_owners(result.aligned[2], ["a", "b"], ["A", "B"], {})
            legend = legend_lines(
                result.aligned[2], ["A", "B"], owners, result.colours[2], ["Alpha", "Beta"],
            )
            image, geom = pies(
                [
                    {"site": "north", "latitude": 10.0, "longitude": 20.0, "group": "A"},
                    {"site": "south", "latitude": 12.0, "longitude": 22.0, "group": "B"},
                ],
                result.aligned[2],
                ["A", "B"],
                result.colours[2],
                legend,
                k=2,
            )
            self.assertTrue(geom["legend"][0].startswith("Alpha"))
            self.assertEqual([wedge["colour"] for wedge in geom["pies"][0]["wedges"]], ["#112233", "#445566"])
            with open(os.path.join(tmp, "replay", "map_pies.png"), "rb") as handle:
                self.assertEqual(handle.read(), self._png_bytes(image))

    def test_core_mask_does_not_drop_samples_from_the_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b"])
            groups = self._groups(tmp, ["a", "b"], ["A", "A"])
            q2 = self._q(os.path.join(tmp, "t.2.Q"), [[0.90, 0.10], [0.60, 0.40]])
            q3 = self._q(os.path.join(tmp, "t.3.Q"), [[0.85, 0.10, 0.05], [0.55, 0.25, 0.20]])
            sites = self._sites(os.path.join(tmp, "sites.tsv"), [("north", "10", "20", "A")])
            out = os.path.join(tmp, "out")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--groups", groups, "--sites", sites,
                "--align-mode", "core", "--align-groups", "A", "--qmax", "0.75",
                "--sort-k", "2", "--outdir", out,
            ])
            with open(os.path.join(out, "map_pies.tsv"), encoding="utf-8") as handle:
                row = handle.read().splitlines()[1].split("\t")
            self.assertEqual(row[4], "2")
            self.assertEqual(row[6], "0.750000")
            self.assertEqual(row[7], "0.250000")

    def test_deterministic_bytes(self):
        from qbar.mappies import pies
        sites = [
            {"site": "north", "latitude": 45.0, "longitude": 10.0, "group": "A"},
            {"site": "south", "latitude": 46.0, "longitude": 11.0, "group": "B"},
        ]
        q = np.array([[0.75, 0.25], [0.25, 0.75], [0.0, 1.0]], dtype=float)
        groups = ["A", "A", "B"]
        colours = ["#112233", "#445566"]
        first, _geom = pies(sites, q, groups, colours, ["C1 A", "C2 B"])
        second, _geom2 = pies(sites, q, groups, colours, ["C1 A", "C2 B"])
        self.assertEqual(self._png_bytes(first), self._png_bytes(second))
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b", "c"])
            groups_path = self._groups(tmp, ["a", "b", "c"], ["A", "A", "B"])
            qpath = self._q(os.path.join(tmp, "t.2.Q"), q)
            sites_path = self._sites(os.path.join(tmp, "sites.tsv"), [
                ("north", "45", "10", "A"),
                ("south", "46", "11", "B"),
            ])
            left = os.path.join(tmp, "left")
            right = os.path.join(tmp, "right")
            argv_left = ["--q", qpath, "--ids", ids, "--groups", groups_path, "--sites", sites_path, "--outdir", left]
            argv_right = ["--q", qpath, "--ids", ids, "--groups", groups_path, "--sites", sites_path, "--outdir", right]
            qbar.main(argv_left)
            qbar.main(argv_right)
            with open(os.path.join(left, "map_pies.png"), "rb") as handle:
                left_bytes = handle.read()
            with open(os.path.join(right, "map_pies.png"), "rb") as handle:
                right_bytes = handle.read()
            self.assertEqual(left_bytes, right_bytes)
            with open(os.path.join(left, "map_pies.tsv"), "rb") as handle:
                left_tsv = handle.read()
            with open(os.path.join(right, "map_pies.tsv"), "rb") as handle:
                right_tsv = handle.read()
            self.assertEqual(left_tsv, right_tsv)

    def test_mappies_import_does_not_load_pil(self):
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
        with open(os.path.join(src, "qbar", "mappies.py"), encoding="utf-8") as handle:
            for line in handle:
                self.assertFalse(line.startswith("import PIL"))
                self.assertFalse(line.startswith("from PIL"))
        if os.environ.get("QBAR_TEST_INSTALLED") == "1":
            code = (
                "import qbar.mappies\n"
                "import sys\n"
                "raise SystemExit(0 if 'PIL' not in sys.modules else 1)\n"
            )
        else:
            code = (
                "import sys\n"
                "sys.path.insert(0, %r)\n"
                "import qbar.mappies\n"
                "raise SystemExit(0 if 'PIL' not in sys.modules else 1)\n"
            ) % src
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tempfile.mkdtemp(),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)


class SpeedTests(unittest.TestCase):
    """Old pure-Python bodies stay next to the faster ones.

    Equality is ``==`` on the floats and ``array_equal`` on the bar image.
    """

    def _pong_ref(self, a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        keep = (a + b) > 0
        n = int(keep.sum())
        if n == 0:
            return 0.0
        d = a[keep] - b[keep]
        return float(1.0 - np.sqrt(np.dot(d, d) / (2.0 * n)))

    def _match_pong_ref(self, q_prev, q_new, mask, *, language="en"):
        from qbar.messages import text as _msg

        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError as exc:
            raise SystemExit(_msg("align_needs_scipy", language, method="pong")) from exc
        k_old = q_prev.shape[1]
        k_new = q_new.shape[1]
        if k_new != k_old + 1:
            raise SystemExit(_msg("k_columns_differ", language))
        old = q_prev[mask]
        new = q_new[mask]
        pong_sim = self._pong_ref
        best = None
        for a in range(k_new):
            for b in range(a + 1, k_new):
                cols = [j for j in range(k_new) if j not in (a, b)] + [(a, b)]
                merged = [new[:, j] if not isinstance(j, tuple) else new[:, a] + new[:, b] for j in cols]
                sim = np.array([[pong_sim(old[:, c], m) for m in merged] for c in range(k_old)])
                rows, cidx = linear_sum_assignment(sim, maximize=True)
                score = float(sim[rows, cidx].mean())
                if best is None or score > best[0]:
                    best = (score, cols, dict(zip(rows.tolist(), cidx.tolist())), sim)
        _score, cols, by_row, sim = best
        perm, sims, split = [], [], None
        for c in range(k_old):
            j = cols[by_row[c]]
            if isinstance(j, tuple):
                a, b = j
                sa, sb = pong_sim(old[:, c], new[:, a]), pong_sim(old[:, c], new[:, b])
                keep, rest = (a, b) if sa >= sb else (b, a)
                perm.append(int(keep))
                split = {"parent": c, "pair": (int(keep), int(rest))}
            else:
                perm.append(int(j))
            sims.append(float(sim[c, by_row[c]]))
        perm.append(int(split["pair"][1]))
        sims.append(None)
        return perm, sims, split

    def _ancestry_ref(self, q, hexes, height):
        n, k = q.shape
        rgb = np.full((height, n, 3), 255, dtype=np.uint8)
        cols = [qbar.hex_rgb(h) for h in hexes]
        for i in range(n):
            bounds = np.cumsum(q[i])
            for y in range(height):
                t = (height - 1 - y) / float(height)
                c = int(np.searchsorted(bounds, t + 1e-12, side="right"))
                if c >= k:
                    continue
                rgb[y, i] = cols[c]
        return rgb

    def _assert_pong_match(self, prev, nxt, mask, merge_buf=None):
        old = self._match_pong_ref(prev, nxt, mask)
        new = qbar.match_next_pong(prev, nxt, mask, merge_buf=merge_buf)
        self.assertEqual(old[0], new[0])
        self.assertEqual(old[2], new[2])
        self.assertEqual(len(old[1]), len(new[1]))
        for left, right in zip(old[1], new[1]):
            if left is None or right is None:
                self.assertIsNone(left)
                self.assertIsNone(right)
            else:
                self.assertEqual(left, right)

    def test_pong_and_bars_match_the_previous_bodies(self):
        rng = np.random.default_rng(20261022)
        n_pong = 0
        for n in (1, 2, 4, 9, 15):
            for _rep in range(10):
                a = rng.normal(size=n)
                b = rng.normal(size=n)
                self.assertEqual(qbar.pong_sim(a, b), self._pong_ref(a, b))
                n_pong += 1
        self.assertGreaterEqual(n_pong, 50)
        for n in (1, 2, 6):
            zeros = np.zeros(n)
            constant_a = np.full(n, 0.2)
            constant_b = np.full(n, 0.8)
            self.assertEqual(qbar.pong_sim(zeros, zeros), 0.0)
            self.assertEqual(qbar.pong_sim(zeros, zeros), self._pong_ref(zeros, zeros))
            self.assertEqual(qbar.pong_sim(constant_a, constant_b), self._pong_ref(constant_a, constant_b))
            self.assertEqual(qbar.pong_sim(constant_a, zeros), self._pong_ref(constant_a, zeros))
            self.assertEqual(qbar.col_pearson(constant_a, constant_b), 0.0)
        for n in (1, 2, 8):
            wide = rng.normal(size=(n, 5))
            wide[::2, 0] = 0.0
            if n > 1:
                wide[1::2, 1] = 0.0
            self.assertEqual(qbar.pong_sim(wide[:, 0], wide[:, 2]), self._pong_ref(wide[:, 0], wide[:, 2]))
            merged = wide[:, 3] + wide[:, 4]
            self.assertEqual(qbar.pong_sim(wide[:, 1], merged), self._pong_ref(wide[:, 1], merged))

        hexes = ["#ff0000", "#00ff00", "#0000ff", "#112233", "#abcdef", "#010203"]
        n_img = 0
        for _rep in range(50):
            n = int(rng.integers(1, 12))
            k = int(rng.integers(1, 5))
            height = int(rng.integers(1, 9))
            q = rng.random((n, k))
            got = qbar.ancestry_image(q, hexes[:k], height)
            ref = self._ancestry_ref(q, hexes[:k], height)
            self.assertTrue(np.array_equal(got, ref))
            n_img += 1
        self.assertGreaterEqual(n_img, 50)
        for n, k, height in ((1, 1, 1), (1, 2, 3), (2, 1, 1), (2, 3, 4)):
            q = np.zeros((n, k))
            self.assertTrue(np.array_equal(
                qbar.ancestry_image(q, hexes[:k], height),
                self._ancestry_ref(q, hexes[:k], height),
            ))
            q = np.full((n, k), 1.0 / k)
            self.assertTrue(np.array_equal(
                qbar.ancestry_image(q, hexes[:k], height),
                self._ancestry_ref(q, hexes[:k], height),
            ))
        negative = np.array([[0.2, -0.1, 0.9], [1.2, -0.2, 0.0], [0.0, 0.0, 0.0]])
        self.assertTrue(np.array_equal(
            qbar.ancestry_image(negative, hexes[:3], 8),
            self._ancestry_ref(negative, hexes[:3], 8),
        ))
        small = rng.random((4, 2)).astype(np.float32)
        self.assertTrue(np.array_equal(
            qbar.ancestry_image(small, hexes[:2], 5),
            self._ancestry_ref(small, hexes[:2], 5),
        ))
        fortran = np.asfortranarray(rng.random((6, 3)))
        self.assertTrue(np.array_equal(
            qbar.ancestry_image(fortran, hexes[:3], 7),
            self._ancestry_ref(fortran, hexes[:3], 7),
        ))
        base = np.zeros((5, 6))
        base[:, 1::2] = rng.random((5, 3))
        view = base[:, 1::2]
        self.assertFalse(view.flags.c_contiguous)
        self.assertTrue(np.array_equal(
            qbar.ancestry_image(view, hexes[:3], 6),
            self._ancestry_ref(view, hexes[:3], 6),
        ))
        short = np.array([[0.1, 0.1], [0.0, 0.0], [2.0, 0.0]])
        self.assertTrue(np.array_equal(
            qbar.ancestry_image(short, hexes[:2], 10),
            self._ancestry_ref(short, hexes[:2], 10),
        ))
        wide_q = rng.dirichlet(np.ones(4), size=4200)
        self.assertTrue(np.array_equal(
            qbar.ancestry_image(wide_q, hexes[:4], 9),
            self._ancestry_ref(wide_q, hexes[:4], 9),
        ))

        n_align = 0
        for n in (1, 2, 5, 11):
            for k in (1, 2, 3, 4):
                prev = rng.dirichlet(np.ones(k), size=n)
                nxt = rng.dirichlet(np.ones(k + 1), size=n)
                mask = np.ones(n, dtype=bool)
                self._assert_pong_match(prev, nxt, mask)
                if n > 1:
                    partial = mask.copy()
                    partial[0] = False
                    self._assert_pong_match(prev, nxt, partial)
                n_align += 1
        self.assertGreaterEqual(n_align, 16)
        for n in (1, 2, 7):
            for k in (1, 2, 3):
                mask = np.ones(n, dtype=bool)
                self._assert_pong_match(np.zeros((n, k)), np.zeros((n, k + 1)), mask)
                tied = np.full((n, k), 1.0 / k)
                tied_next = np.full((n, k + 1), 1.0 / (k + 1))
                self._assert_pong_match(tied, tied_next, mask)
                column = np.array([1.0, 0.0, 0.0, 0.5][:n])
                if column.shape[0] == n:
                    prev = np.column_stack([column for _c in range(k)])
                    nxt = np.column_stack([column for _c in range(k + 1)])
                    self._assert_pong_match(prev, nxt, mask)
        bad_prev = rng.random((4, 2))
        bad_next = rng.random((4, 4))
        bad_mask = np.ones(4, dtype=bool)
        with self.assertRaises(SystemExit) as new_exit:
            qbar.match_next_pong(bad_prev, bad_next, bad_mask)
        with self.assertRaises(SystemExit) as old_exit:
            self._match_pong_ref(bad_prev, bad_next, bad_mask)
        self.assertEqual(str(old_exit.exception), str(new_exit.exception))
        self.assertEqual(
            str(old_exit.exception),
            qbar.messages.text("k_columns_differ", "en"),
        )

        q_by_k = {}
        for k in range(2, 6):
            raw = rng.dirichlet(np.ones(k), size=9)
            text = "\n".join(" ".join("%.6f" % float(v) for v in row) for row in raw)
            q_by_k[k] = np.loadtxt(__import__("io").StringIO(text))
        groups = ["g%02d" % (i % 20) for i in range(9)]
        _aligned, perm, _meta = qbar.align_qs(
            q_by_k, groups, "", "all", [], 0.75, True, "pong", warn=False,
        )
        ks = sorted(q_by_k)
        prev = q_by_k[ks[0]][:, perm[ks[0]]]
        for k in ks[:-1]:
            mask = np.ones(9, dtype=bool)
            ref_perm, _sims, _split = self._match_pong_ref(prev, q_by_k[k + 1], mask)
            self.assertEqual(perm[k + 1], ref_perm)
            prev = q_by_k[k + 1][:, ref_perm]

        # Adding float32 columns, then upcasting, is not the same as upcasting
        # first. The matcher has to follow the first order.
        narrow = np.random.default_rng(0)
        nxt32 = narrow.random((32, 3)).astype(np.float32)
        prev32 = narrow.random((32, 2)).astype(np.float32)
        added = nxt32[:, 0] + nxt32[:, 1]
        up = nxt32.astype(np.float64)
        added_up = up[:, 0] + up[:, 1]
        self.assertNotEqual(
            self._pong_ref(prev32[:, 0], added),
            self._pong_ref(prev32[:, 0], added_up),
        )
        mask32 = np.ones(32, dtype=bool)
        self._assert_pong_match(prev32, nxt32, mask32)
        self._assert_pong_match(
            prev32, nxt32, mask32, merge_buf=np.empty((32, 8), dtype=np.float64, order="F"),
        )
        self._assert_pong_match(
            prev32, nxt32, mask32, merge_buf=np.empty((1, 1), dtype=np.float64, order="C"),
        )
        partial32 = mask32.copy()
        partial32[0] = False
        self._assert_pong_match(prev32, nxt32, partial32)
        self._assert_pong_match(
            prev32, nxt32, partial32,
            merge_buf=np.empty((64, 8), dtype=np.float64, order="F"),
        )
        dtype_rng = np.random.default_rng(20261024)
        for dtype in (np.float64, np.float32, np.float16, np.int32):
            for n, k in ((1, 1), (5, 2), (8, 3)):
                if np.issubdtype(dtype, np.integer):
                    prev_d = dtype_rng.integers(0, 7, size=(n, k), dtype=dtype)
                    nxt_d = dtype_rng.integers(0, 7, size=(n, k + 1), dtype=dtype)
                else:
                    prev_d = dtype_rng.dirichlet(np.ones(k), size=n).astype(dtype)
                    nxt_d = dtype_rng.dirichlet(np.ones(k + 1), size=n).astype(dtype)
                mask_d = np.ones(n, dtype=bool)
                self._assert_pong_match(prev_d, nxt_d, mask_d)
                if n > 1:
                    partial_d = mask_d.copy()
                    partial_d[-1] = False
                    self._assert_pong_match(prev_d, nxt_d, partial_d)

    def _assert_same_align(self, left, right):
        aligned_l, perm_l, meta_l = left
        aligned_r, perm_r, meta_r = right
        self.assertEqual(perm_l, perm_r)
        self.assertEqual(sorted(aligned_l), sorted(aligned_r))
        for key in aligned_l:
            self.assertTrue(np.array_equal(aligned_l[key], aligned_r[key]))
        self.assertEqual(sorted(meta_l), sorted(meta_r))
        for key in meta_l:
            self.assertEqual(meta_l[key]["n_mask"], meta_r[key]["n_mask"])
            self.assertEqual(meta_l[key]["pearson"], meta_r[key]["pearson"])
            self.assertTrue(np.array_equal(meta_l[key]["mask"], meta_r[key]["mask"]))
            self.assertEqual(meta_l[key].get("split_parent"), meta_r[key].get("split_parent"))

    def test_two_align_qs_threads_match_sequential(self):
        import concurrent.futures

        def chain(n, k_max, seed, dtype):
            draw = np.random.default_rng(seed)
            q_by_k = {}
            for k in range(2, k_max + 1):
                q_by_k[k] = draw.dirichlet(np.ones(k), size=n).astype(dtype)
            groups = ["g%02d" % (i % 7) for i in range(n)]
            return q_by_k, groups

        def run(item):
            q_by_k, groups = item
            return qbar.align_qs(
                q_by_k, groups, "", "all", [], 0.75, True, "pong", warn=False,
            )

        left = chain(60, 6, 11, np.float64)
        right = chain(40, 5, 29, np.float32)
        seq_left = run(left)
        seq_right = run(right)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_left = pool.submit(run, left)
            fut_right = pool.submit(run, right)
            par_left = fut_left.result()
            par_right = fut_right.result()
        self._assert_same_align(seq_left, par_left)
        self._assert_same_align(seq_right, par_right)


class ExportTests(unittest.TestCase):
    def test_parser_defaults_stay(self):
        parser = qbar.build_parser()
        self.assertEqual(_cli_flag(parser, "--export").default, "none")
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        self.assertEqual(_cli_flag(parser, "--palette").default, "science")
        help_s = _cli_flag(parser, "--export").help or ""
        self.assertTrue(all(ord(ch) < 128 for ch in help_s))
        self.assertIn("clumpp", help_s)
        self.assertIn("pong", help_s)
        self.assertIn("none", help_s)

    def test_indfile_columns_match_the_q(self):
        """2 by 2 Q, ids a and b: 2 data rows and 7 columns.

        Columns 6 and 7 are compared with the matrix in this test.
        The expected width is K + 5. The file is not read back through
        the Q reader.
        """
        q = np.array([[0.25, 0.75], [0.50, 0.50]], dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "clumpp")
            written = qbar.export_clumpp(path, {2: q}, ["a", "b"])
            self.assertIn(os.path.join(path, "K2.indfile"), written)
            with open(os.path.join(path, "K2.indfile"), encoding="utf-8", newline="\n") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(len(lines), 2)
            for index, line in enumerate(lines):
                fields = line.split()
                self.assertEqual(len(fields), int(q.shape[1]) + 5)
                self.assertEqual(fields[0], str(index + 1))
                self.assertEqual(fields[1], fields[0])
                self.assertEqual(fields[2], "1")
                self.assertEqual(fields[3], "1")
                self.assertEqual(fields[4], ":")
                self.assertEqual(float(fields[5]), float(q[index, 0]))
                self.assertEqual(float(fields[6]), float(q[index, 1]))
            with open(os.path.join(path, "ids.tsv"), encoding="utf-8", newline="\n") as handle:
                self.assertEqual(handle.read(), "index\tiid\n1\ta\n2\tb\n")
            self.assertFalse(any(name.startswith("drawparams") for name in os.listdir(path)))

    def test_rows_are_not_renormalised(self):
        q = np.array([[0.20, 0.20], [0.10, 0.70]], dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "clumpp")
            qbar.export_clumpp(path, {2: q}, ["a", "b"])
            with open(os.path.join(path, "K2.indfile"), encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            for index, line in enumerate(lines):
                fields = line.split()
                self.assertEqual(fields[5], "%.6f" % float(q[index, 0]))
                self.assertEqual(fields[6], "%.6f" % float(q[index, 1]))
                self.assertNotEqual(fields[5], "%.6f" % (float(q[index, 0]) / float(q[index].sum())))

    def test_group_code_names_and_pop_mean(self):
        """Column 4 follows the bar. The pop mean is summed in this test."""
        with tempfile.TemporaryDirectory() as tmp:
            q_path = os.path.join(tmp, "t.2.Q")
            ids_path = os.path.join(tmp, "ids.txt")
            groups_path = os.path.join(tmp, "groups.tsv")
            _write_q_rows(q_path, [[1.0, 0.0], [0.0, 1.0], [0.25, 0.75]])
            with open(ids_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("a\nb\nc\n")
            with open(groups_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("id\tgroup\na\tZ\nb\tM\nc\tZ\n")
            out = os.path.join(tmp, "out")
            qbar.main([
                "--q", q_path, "--ids", ids_path, "--groups", groups_path,
                "--id-col", "id", "--group-col", "group",
                "--within", "input", "--export", "clumpp,pong", "--outdir", out,
            ])
            with open(os.path.join(out, "order.tsv"), encoding="utf-8") as handle:
                order_rows = [line.split("\t") for line in handle.read().splitlines()[1:]]
            known = {
                "a": [1.0, 0.0],
                "b": [0.0, 1.0],
                "c": [0.25, 0.75],
            }
            seen = []
            for _rank, iid, group in order_rows:
                if group not in seen:
                    seen.append(group)
            code_of = {name: str(index + 1) for index, name in enumerate(seen)}
            with open(os.path.join(out, "export", "clumpp", "K2.indfile"), encoding="utf-8") as handle:
                ind_lines = handle.read().splitlines()
            self.assertEqual(len(ind_lines), len(order_rows))
            for row, (line, (_rank, iid, group)) in enumerate(zip(ind_lines, order_rows), start=1):
                fields = line.split()
                self.assertEqual(len(fields), 7)
                self.assertEqual(fields[0], str(row))
                self.assertEqual(fields[1], fields[0])
                self.assertEqual(fields[3], code_of[group])
                self.assertEqual(float(fields[5]), known[iid][0])
                self.assertEqual(float(fields[6]), known[iid][1])
            with open(os.path.join(out, "export", "clumpp", "ids.tsv"), encoding="utf-8", newline="\n") as handle:
                id_lines = handle.read().splitlines()
            self.assertEqual(id_lines[0], "index\tiid")
            self.assertEqual(
                id_lines[1:],
                ["%d\t%s" % (row, iid) for row, (_rank, iid, _group) in enumerate(order_rows, start=1)],
            )
            totals = {name: [0.0, 0.0] for name in seen}
            counts = {name: 0 for name in seen}
            for _rank, iid, group in order_rows:
                totals[group][0] += known[iid][0]
                totals[group][1] += known[iid][1]
                counts[group] += 1
            with open(os.path.join(out, "export", "clumpp", "K2.popq"), encoding="utf-8") as handle:
                pop_lines = handle.read().splitlines()
            self.assertEqual(len(pop_lines), len(seen))
            for line, name in zip(pop_lines, seen):
                fields = line.split()
                self.assertEqual(len(fields), 4)
                self.assertEqual(fields[0], "%s:" % code_of[name])
                mean = [totals[name][col] / counts[name] for col in range(2)]
                self.assertEqual(fields[1], "%.6f" % mean[0])
                self.assertEqual(fields[2], "%.6f" % mean[1])
                self.assertEqual(fields[3], str(counts[name]))
            with open(os.path.join(out, "export", "clumpp", "names.txt"), encoding="utf-8") as handle:
                name_lines = handle.read().splitlines()
            self.assertEqual(name_lines, ["%s %s" % (code_of[name], name) for name in seen])
            with open(os.path.join(out, "export", "pong", "ind2pop.txt"), encoding="utf-8") as handle:
                self.assertEqual(
                    handle.read().splitlines(),
                    [group for _rank, _iid, group in order_rows],
                )
            with open(os.path.join(out, "export", "pong", "K2.Q"), encoding="utf-8") as handle:
                q_lines = handle.read().splitlines()
            for line, (_rank, iid, _group) in zip(q_lines, order_rows):
                fields = line.split()
                self.assertEqual(fields, ["%.6f" % value for value in known[iid]])
            self.assertEqual(order_rows[0][1], "b")
            self.assertEqual(code_of["M"], "1")
            self.assertEqual(code_of["Z"], "2")

    def test_group_name_with_a_space_is_kept(self):
        q = np.array([[0.25, 0.75], [0.50, 0.50]], dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out")
            import io
            from contextlib import redirect_stderr
            buf = io.StringIO()
            with redirect_stderr(buf):
                qbar.export_clumpp(path, {2: q}, ["a", "b"], groups=["East Asia", "East Asia"])
                qbar.export_pong(os.path.join(tmp, "pong"), {2: q}, ["a", "b"], groups=["East Asia", "East Asia"])
            self.assertEqual(buf.getvalue(), "")
            with open(os.path.join(path, "names.txt"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "1 East Asia\n")
            with open(os.path.join(tmp, "pong", "ind2pop.txt"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "East Asia\nEast Asia\n")

    def test_hyphen_and_space_iids_export(self):
        """Column 2 stays the running index. The iid is only in ids.tsv."""
        q = np.array([[0.25, 0.75], [0.50, 0.50]], dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "clumpp")
            qbar.export_clumpp(path, {2: q}, ["106-A", "a b"])
            with open(os.path.join(path, "K2.indfile"), encoding="utf-8", newline="\n") as handle:
                lines = handle.read().splitlines()
            self.assertEqual([line.split()[0] for line in lines], ["1", "2"])
            self.assertEqual([line.split()[1] for line in lines], ["1", "2"])
            with open(os.path.join(path, "ids.tsv"), encoding="utf-8", newline="\n") as handle:
                self.assertEqual(handle.read(), "index\tiid\n1\t106-A\n2\ta b\n")
            for bad, needle in (("a\tb", "tab-separated"), ("a\nb", "newline")):
                refused = os.path.join(tmp, "refused-" + needle)
                with self.assertRaises(SystemExit) as ctx:
                    qbar.export_clumpp(refused, {2: q}, [bad, "c"])
                self.assertIn(needle, ctx.exception.code)
                self.assertFalse(os.path.exists(refused))
            with self.assertRaises(SystemExit) as ctx_zh:
                qbar.export_clumpp(os.path.join(tmp, "zh"), {2: q}, ["a\tb", "c"], language="zh")
            self.assertIn("a\tb", ctx_zh.exception.code)
            pong = os.path.join(tmp, "pong")
            qbar.export_pong(pong, {2: q}, ["a b", "c"], groups=["East Asia", "M"])
            with open(os.path.join(pong, "ind2pop.txt"), encoding="utf-8", newline="\n") as handle:
                self.assertEqual(handle.read(), "East Asia\nM\n")

    def test_empty_iid_is_kept_and_empty_group_is_refused(self):
        q = np.array([[0.25, 0.75], [0.50, 0.50]], dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "clumpp")
            qbar.export_clumpp(path, {2: q}, ["", "b"])
            with open(os.path.join(path, "ids.tsv"), encoding="utf-8", newline="\n") as handle:
                self.assertEqual(handle.read(), "index\tiid\n1\t\n2\tb\n")
            with open(os.path.join(path, "K2.indfile"), encoding="utf-8") as handle:
                self.assertEqual(handle.read().splitlines()[0].split()[1], "1")
            missing = os.path.join(tmp, "missing-group")
            with self.assertRaises(SystemExit) as ctx_group:
                qbar.export_clumpp(missing, {2: q}, ["a", "b"], groups=["", "M"])
            self.assertIn("empty group", ctx_group.exception.code)
            self.assertIn("not changed", ctx_group.exception.code)
            self.assertFalse(os.path.exists(missing))

    def test_pong_filemap_and_q_bytes(self):
        q2 = np.array([[0.25, 0.75], [0.50, 0.50]], dtype=float)
        q3 = np.array([[0.20, 0.20, 0.60], [0.10, 0.10, 0.80]], dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pong")
            qbar.export_pong(path, {3: q3, 2: q2}, ["a", "b"])
            with open(os.path.join(path, "filemap.txt"), encoding="utf-8", newline="\n") as handle:
                text = handle.read()
            self.assertEqual(text, "qbar_K2\t2\tK2.Q\nqbar_K3\t3\tK3.Q\n")
            for line, matrix, name in (
                (text.splitlines()[0], q2, "K2.Q"),
                (text.splitlines()[1], q3, "K3.Q"),
            ):
                run_id, k_text, rel = line.split("\t")
                self.assertEqual(len(line.split("\t")), 3)
                self.assertEqual(run_id, "qbar_K%s" % k_text)
                self.assertFalse(os.path.isabs(rel))
                self.assertEqual(os.path.dirname(rel), "")
                self.assertEqual(rel, name)
                self.assertNotIn("#", rel)
                with open(os.path.join(path, rel), encoding="utf-8", newline="\n") as handle:
                    body = handle.read()
                expect = []
                for row in matrix:
                    expect.append(" ".join("%.6f" % float(value) for value in row))
                self.assertEqual(body, "\n".join(expect) + "\n")
                for got, want in zip(body.splitlines(), matrix):
                    for token, value in zip(got.split(), want):
                        self.assertEqual(float(token), float(value))

    def test_pong_gap_names_missing_k(self):
        """K=2 and K=4 with --no-align still write. stderr names K=3."""
        import io
        from contextlib import redirect_stderr
        warning = (
            "Warning: pong filemap is missing K 3. "
            "pong aborts when a K between Kmin and Kmax is missing. "
            "The files were still written."
        )
        with tempfile.TemporaryDirectory() as tmp:
            q2 = os.path.join(tmp, "t.2.Q")
            q4 = os.path.join(tmp, "t.4.Q")
            ids_path = os.path.join(tmp, "ids.txt")
            _write_q_rows(q2, [[0.25, 0.75], [0.50, 0.50]])
            _write_q_rows(q4, [[0.10, 0.20, 0.30, 0.40], [0.40, 0.30, 0.20, 0.10]])
            with open(ids_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("a\nb\n")
            out = os.path.join(tmp, "out")
            buf = io.StringIO()
            with redirect_stderr(buf):
                qbar.main([
                    "--q", q2, q4, "--ids", ids_path, "--no-align",
                    "--export", "pong", "--outdir", out,
                ])
            self.assertIn(warning, buf.getvalue())
            pong = os.path.join(out, "export", "pong")
            self.assertTrue(os.path.isfile(os.path.join(pong, "K2.Q")))
            self.assertTrue(os.path.isfile(os.path.join(pong, "K4.Q")))
            self.assertFalse(os.path.exists(os.path.join(pong, "K3.Q")))
            with open(os.path.join(pong, "filemap.txt"), encoding="utf-8", newline="\n") as handle:
                self.assertEqual(handle.read(), "qbar_K2\t2\tK2.Q\nqbar_K4\t4\tK4.Q\n")
            only = os.path.join(tmp, "clumpp")
            quiet = io.StringIO()
            with redirect_stderr(quiet):
                qbar.main([
                    "--q", q2, q4, "--ids", ids_path, "--no-align",
                    "--export", "clumpp", "--outdir", only,
                ])
            self.assertNotIn("pong filemap is missing", quiet.getvalue())
            q5 = np.array([[0.2, 0.2, 0.2, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1, 0.6]], dtype=float)
            q3 = np.array([[0.2, 0.2, 0.6], [0.1, 0.1, 0.8]], dtype=float)
            gap = io.StringIO()
            with redirect_stderr(gap):
                qbar.export_pong(os.path.join(tmp, "wide"), {2: np.array([[0.25, 0.75], [0.5, 0.5]]), 5: q5}, ["a", "b"])
            self.assertIn("missing K 3, 4.", gap.getvalue())
            zh = io.StringIO()
            with redirect_stderr(zh):
                qbar.export_pong(
                    os.path.join(tmp, "zh"),
                    {4: np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]]), 2: np.array([[0.25, 0.75], [0.5, 0.5]])},
                    ["a", "b"], language="zh",
                )
            self.assertIn("缺少 K 3", zh.getvalue())
            closed = io.StringIO()
            with redirect_stderr(closed):
                qbar.export_pong(os.path.join(tmp, "closed"), {2: np.array([[0.25, 0.75], [0.5, 0.5]]), 3: q3}, ["a", "b"])
            self.assertNotIn("pong filemap is missing", closed.getvalue())

    def test_k1_is_written_with_a_warning(self):
        import io
        from contextlib import redirect_stderr
        q = np.array([[1.0], [1.0]], dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pong")
            buf = io.StringIO()
            with redirect_stderr(buf):
                qbar.export_pong(path, {1: q}, ["a", "b"])
            self.assertIn("K = 1", buf.getvalue())
            self.assertIn("K1.Q", buf.getvalue())
            self.assertTrue(os.path.isfile(os.path.join(path, "K1.Q")))
            with open(os.path.join(path, "filemap.txt"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "qbar_K1\t1\tK1.Q\n")

    def test_comma_subset_and_unknown_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            q_path = os.path.join(tmp, "t.2.Q")
            ids_path = os.path.join(tmp, "ids.txt")
            _write_q_rows(q_path, [[0.25, 0.75], [0.50, 0.50]])
            with open(ids_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("a\nb\n")
            both = os.path.join(tmp, "both")
            flipped = os.path.join(tmp, "flipped")
            only = os.path.join(tmp, "only")
            qbar.main(["--q", q_path, "--ids", ids_path, "--export", "clumpp, pong", "--outdir", both])
            qbar.main(["--q", q_path, "--ids", ids_path, "--export", "pong,clumpp", "--outdir", flipped])
            qbar.main(["--q", q_path, "--ids", ids_path, "--export", "pong", "--outdir", only])
            self.assertTrue(os.path.isdir(os.path.join(both, "export", "clumpp")))
            self.assertTrue(os.path.isdir(os.path.join(both, "export", "pong")))
            self.assertFalse(os.path.isdir(os.path.join(only, "export", "clumpp")))
            self.assertTrue(os.path.isfile(os.path.join(only, "export", "pong", "filemap.txt")))
            self.assertEqual(
                _export_bytes(os.path.join(both, "export")),
                _export_bytes(os.path.join(flipped, "export")),
            )
            for bad in ("nope", "clumpp,nope", "none,clumpp", "clumpp,", ""):
                with self.assertRaises(SystemExit) as ctx:
                    qbar.main([
                        "--q", q_path, "--ids", ids_path,
                        "--export", bad, "--outdir", os.path.join(tmp, "bad"),
                    ])
                self.assertIn("--export must be none", ctx.exception.code)
                if bad == "":
                    self.assertIn("got .", ctx.exception.code)
                else:
                    self.assertIn(bad, ctx.exception.code)
                self.assertFalse(os.path.exists(os.path.join(tmp, "bad")))

    def test_default_run_writes_no_export_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            q_path = os.path.join(tmp, "t.2.Q")
            ids_path = os.path.join(tmp, "ids.txt")
            _write_q_rows(q_path, [[0.25, 0.75], [0.50, 0.50]])
            with open(ids_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("a\nb\n")
            out = os.path.join(tmp, "out")
            qbar.main(["--q", q_path, "--ids", ids_path, "--outdir", out])
            self.assertFalse(os.path.exists(os.path.join(out, "export")))
            none = os.path.join(tmp, "none")
            qbar.main(["--q", q_path, "--ids", ids_path, "--export", "none", "--outdir", none])
            self.assertFalse(os.path.exists(os.path.join(none, "export")))

    def test_export_bytes_match_across_runs(self):
        q = np.array([[0.25, 0.75], [0.40, 0.60]], dtype=float)
        with tempfile.TemporaryDirectory() as tmp:
            first = os.path.join(tmp, "a")
            second = os.path.join(tmp, "b")
            qbar.export_clumpp(first, {2: q}, ["a", "b"], groups=["M", "Z"])
            qbar.export_pong(os.path.join(first, "pong"), {2: q}, ["a", "b"], groups=["M", "Z"])
            qbar.export_clumpp(second, {2: q}, ["a", "b"], groups=["M", "Z"])
            qbar.export_pong(os.path.join(second, "pong"), {2: q}, ["a", "b"], groups=["M", "Z"])
            self.assertEqual(_export_bytes(first), _export_bytes(second))

    def test_replicates_export_the_aligned_matrix_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            left = os.path.join(tmp, "a.2.Q")
            right = os.path.join(tmp, "b.2.Q")
            ids_path = os.path.join(tmp, "ids.txt")
            _write_q_rows(left, [[1.0, 0.0], [0.0, 1.0]])
            _write_q_rows(right, [[0.8, 0.2], [0.2, 0.8]])
            with open(ids_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("s1\ns2\n")
            out = os.path.join(tmp, "out")
            argv = [
                "--q", left, right, "--ids", ids_path, "--outdir", out,
                "--replicates", "--mode-sim-cut", "0.5", "--export", "pong",
            ]
            result = qbar.run(qbar.build_parser().parse_args(argv), argv)
            q_files = [
                name for name in os.listdir(os.path.join(out, "export", "pong"))
                if name.endswith(".Q")
            ]
            self.assertEqual(q_files, ["K2.Q"])
            plotted = result.aligned[2][result.order]
            expect = []
            for row in plotted:
                expect.append(" ".join("%.6f" % float(value) for value in row))
            with open(os.path.join(out, "export", "pong", "K2.Q"), encoding="utf-8") as handle:
                body = handle.read()
            self.assertEqual(body, "\n".join(expect) + "\n")
            with open(left, encoding="utf-8") as handle:
                raw = handle.read()
            self.assertNotEqual(body, raw)
            with open(os.path.join(out, "export", "pong", "filemap.txt"), encoding="utf-8") as handle:
                self.assertEqual(handle.read().splitlines(), ["qbar_K2\t2\tK2.Q"])

    def test_config_key_is_accepted(self):
        """The dest ``export`` is a config key. This does not import PyYAML."""
        from qbar.config import validate_config
        parser = qbar.build_parser()
        coerced = validate_config({"export": "clumpp,pong"}, parser)
        self.assertEqual(coerced["export"], "clumpp,pong")
        with self.assertRaises(SystemExit) as ctx:
            validate_config({"export": 1}, parser)
        self.assertIn("export", ctx.exception.code)

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_config_key_export(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            q_path = os.path.join(tmp, "t.2.Q")
            ids_path = os.path.join(tmp, "ids.txt")
            cfg = os.path.join(tmp, "run.yaml")
            _write_q_rows(q_path, [[0.25, 0.75], [0.50, 0.50]])
            with open(ids_path, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("a\nb\n")
            with open(cfg, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("export: pong\n")
            out = os.path.join(tmp, "out")
            qbar.main(["--config", cfg, "--q", q_path, "--ids", ids_path, "--outdir", out])
            self.assertTrue(os.path.isfile(os.path.join(out, "export", "pong", "filemap.txt")))
            self.assertFalse(os.path.isdir(os.path.join(out, "export", "clumpp")))
            with open(os.path.join(out, "config_resolved.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["export"], "pong")
            self.assertEqual(payload["sources"]["export"], "config")
            self.assertEqual(payload["id_col"], "analysis_IID")
            self.assertEqual(payload["group_col"], "Dong_Grp")
            self.assertEqual(payload["palette"], "science")


class PolygonTests(unittest.TestCase):
    def _ids(self, folder, names):
        path = os.path.join(folder, "ids.txt")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("".join("%s\n" % name for name in names))
        return path

    def _groups(self, folder, names, labels):
        path = os.path.join(folder, "groups.tsv")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("analysis_IID\tDong_Grp\n")
            for name, label in zip(names, labels):
                handle.write("%s\t%s\n" % (name, label))
        return path

    def _q(self, path, rows):
        np.savetxt(path, rows, fmt="%.6f")
        return path

    def _png_bytes(self, image):
        import io
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()

    def _independent_xy(self, q):
        """Weighted mean of the vertices. This does not call qbar.polygon."""
        matrix = np.asarray(q, dtype=np.float64)
        single = matrix.ndim == 1
        if single:
            matrix = matrix.reshape(1, -1)
        count = int(matrix.shape[1])
        theta = (np.pi / 2.0) + (2.0 * np.pi * np.arange(count, dtype=np.float64) / float(count))
        xy = np.column_stack((matrix @ np.cos(theta), matrix @ np.sin(theta)))
        return xy[0] if single else xy

    def _bar_rows(self, outdir):
        ids = []
        groups = []
        with open(os.path.join(outdir, "order.tsv"), encoding="utf-8") as handle:
            for line in handle.read().splitlines()[1:]:
                _rank, iid, group = line.split("\t")
                ids.append(iid)
                groups.append(group)
        return ids, groups

    def test_parser_defaults_and_help(self):
        parser = qbar.build_parser()
        self.assertEqual(_cli_flag(parser, "--id-col").default, "analysis_IID")
        self.assertEqual(_cli_flag(parser, "--group-col").default, "Dong_Grp")
        self.assertEqual(_cli_flag(parser, "--palette").default, "science")
        self.assertEqual(_cli_flag(parser, "--polygon").default, "none")
        self.assertIsNone(_cli_flag(parser, "--polygon-k").default)
        self.assertEqual(list(_cli_flag(parser, "--polygon").choices), ["none", "simplex"])
        for name in ("--polygon", "--polygon-k"):
            help_s = _cli_flag(parser, name).help or ""
            self.assertTrue(all(ord(ch) < 128 for ch in help_s), help_s)
            self.assertNotIn("\u2013", help_s)
            self.assertNotIn("\u2014", help_s)
        self.assertIn("polygon_K", _cli_flag(parser, "--polygon").help or "")
        zh = _cli_flag(qbar.build_parser(language="zh"), "--polygon").help or ""
        self.assertTrue(any(ord(ch) > 127 for ch in zh))
        self.assertIn("polygon_K", zh)
        from qbar.config import FILE_DESTS
        self.assertNotIn("polygon", FILE_DESTS)
        self.assertNotIn("polygon_k", FILE_DESTS)

    def test_hand_values(self):
        from qbar.polygon import polygon_xy
        pair = polygon_xy(np.array([
            [0.5, 0.0, 0.5, 0.0],
            [0.0, 0.5, 0.0, 0.5],
        ], dtype=float))
        self.assertLess(np.max(np.abs(pair)), 1e-12)
        self.assertFalse(np.allclose(
            np.array([0.5, 0.0, 0.5, 0.0]),
            np.array([0.0, 0.5, 0.0, 0.5]),
        ))
        k3 = polygon_xy(np.array([[0.7, 0.2, 0.1]], dtype=float))[0]
        self.assertLess(abs(k3[0] - (-np.sqrt(3.0) / 20.0)), 1e-12)
        self.assertLess(abs(k3[1] - 0.55), 1e-12)
        pure = polygon_xy(np.array([[1.0, 0.0, 0.0]], dtype=float))[0]
        self.assertLess(abs(pure[0]), 1e-12)
        self.assertLess(abs(pure[1] - 1.0), 1e-12)
        raw = np.array([[0.5, 0.2, 0.1]], dtype=float)
        got = polygon_xy(raw)[0]
        self.assertLess(np.max(np.abs(got - self._independent_xy(raw))), 1e-12)
        renorm = raw / raw.sum()
        self.assertGreater(abs(got[1] - float(self._independent_xy(renorm[0])[1])), 1e-3)

    def test_k3_inversion_and_k4_not_unique(self):
        from qbar.polygon import polygon_xy
        rng = np.random.default_rng(20261022)
        raw = rng.random((8, 3))
        rows = raw / raw.sum(axis=1, keepdims=True)
        rows = np.vstack((rows, np.eye(3)))
        theta = (np.pi / 2.0) + (2.0 * np.pi * np.arange(3, dtype=np.float64) / 3.0)
        system = np.vstack((np.cos(theta), np.sin(theta), np.ones(3, dtype=np.float64)))
        for row in rows:
            xy = self._independent_xy(row)
            solved = np.linalg.solve(system, np.array([xy[0], xy[1], 1.0]))
            self.assertLess(np.max(np.abs(solved - row)), 1e-8)
            got = polygon_xy(row.reshape(1, 3))[0]
            self.assertLess(np.max(np.abs(got - xy)), 1e-12)
        theta4 = (np.pi / 2.0) + (2.0 * np.pi * np.arange(4, dtype=np.float64) / 4.0)
        wide = np.vstack((np.cos(theta4), np.sin(theta4), np.ones(4, dtype=np.float64)))
        self.assertEqual(wide.shape, (3, 4))
        rank = int(np.linalg.matrix_rank(wide, tol=1e-8))
        self.assertLess(rank, wide.shape[1])
        self.assertEqual(rank, 3)
        difference = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
        self.assertLess(np.max(np.abs(wide @ difference)), 1e-12)
        shared = polygon_xy(np.array([
            [0.5, 0.0, 0.5, 0.0],
            [0.0, 0.5, 0.0, 0.5],
        ], dtype=float))
        self.assertLess(np.max(np.abs(shared[0] - shared[1])), 1e-12)

    def test_c1_at_top_and_counter_clockwise(self):
        from qbar.polygon import simplex, vertices
        basis = vertices(3)
        self.assertLess(abs(basis[0, 0]), 1e-12)
        self.assertLess(abs(basis[0, 1] - 1.0), 1e-12)
        self.assertLess(basis[1, 0], 0.0)
        for index in range(3):
            x0, y0 = basis[index]
            x1, y1 = basis[(index + 1) % 3]
            self.assertGreater(x0 * y1 - y0 * x1, 0.0)
        angles = np.arctan2(basis[:, 1], basis[:, 0])
        step = (angles[1] - angles[0]) % (2.0 * np.pi)
        self.assertLess(abs(step - (2.0 * np.pi / 3.0)), 1e-12)
        _image, geom = simplex(
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=float),
            ["a", "b", "c"],
            ["A", "B", "C"],
            ["#aa0000", "#00aa00", "#0000aa"],
            ["C1", "C2", "C3"],
        )
        self.assertLess(geom["vertices"][1]["math_x"], 0.0)
        self.assertLess(geom["vertices"][0]["y"], geom["vertices"][1]["y"])
        self.assertLess(geom["vertices"][0]["y"], geom["vertices"][2]["y"])
        center_x = geom["plot"]["x"] + geom["plot"]["width"] / 2.0
        center_y = geom["plot"]["y"] + geom["plot"]["height"] / 2.0
        for vertex in geom["vertices"]:
            self.assertAlmostEqual(vertex["x"], center_x + vertex["math_x"] * geom["radius_px"])
            self.assertAlmostEqual(vertex["y"], center_y - vertex["math_y"] * geom["radius_px"])
        self.assertEqual(geom["plot"]["width"], 1200)
        self.assertEqual(geom["plot"]["height"], 1200)
        self.assertGreater(geom["width"], 1200)
        self.assertEqual(geom["scale"], 2)
        self.assertTrue(geom["opaque"])
        self.assertEqual(_image.mode, "RGB")

    def test_k1_refused(self):
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            qpath = self._q(os.path.join(tmp, "t.1.Q"), [[1.0]])
            ids = self._ids(tmp, ["a"])
            out = os.path.join(tmp, "out")
            with self.assertRaises(SystemExit) as ctx:
                qbar.main(["--q", qpath, "--ids", ids, "--polygon", "simplex", "--outdir", out])
            self.assertEqual(ctx.exception.code, text("polygon_k1", "en"))
            self.assertFalse(os.path.exists(out))
            out_zh = os.path.join(tmp, "outzh")
            with self.assertRaises(SystemExit) as ctx_zh:
                qbar.main([
                    "--q", qpath, "--ids", ids, "--polygon", "simplex",
                    "--language", "zh", "--outdir", out_zh,
                ])
            self.assertEqual(ctx_zh.exception.code, text("polygon_k1", "zh"))
            self.assertNotEqual(text("polygon_k1", "en"), text("polygon_k1", "zh"))
            self.assertFalse(os.path.exists(out_zh))

    def test_polygon_k_not_in_run(self):
        from qbar.messages import text
        with tempfile.TemporaryDirectory() as tmp:
            q2 = self._q(os.path.join(tmp, "t.2.Q"), [[0.25, 0.75], [0.80, 0.20]])
            q3 = self._q(os.path.join(tmp, "t.3.Q"), [[0.20, 0.30, 0.50], [0.50, 0.20, 0.30]])
            ids = self._ids(tmp, ["a", "b"])
            out = os.path.join(tmp, "out")
            base = ["--q", q2, q3, "--ids", ids, "--polygon-k", "4"]
            with self.assertRaises(SystemExit) as ctx:
                qbar.main(base + ["--polygon", "simplex", "--outdir", out])
            self.assertEqual(
                ctx.exception.code,
                text("polygon_missing_k", "en", k=4, available="2, 3"),
            )
            self.assertFalse(os.path.exists(out))
            out_none = os.path.join(tmp, "none")
            with self.assertRaises(SystemExit) as ctx_none:
                qbar.main(base + ["--polygon", "none", "--outdir", out_none])
            self.assertEqual(
                ctx_none.exception.code,
                text("polygon_missing_k", "en", k=4, available="2, 3"),
            )
            self.assertFalse(os.path.exists(out_none))

    def test_k2_segment_and_corner_text(self):
        from qbar.polygon import CORNER_TEXT, polygon_xy, simplex
        rows = np.array([[0.3, 0.7], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=float)
        xy = polygon_xy(rows)
        for row, source in zip(xy, rows):
            self.assertLess(abs(row[0]), 1e-12)
            self.assertLess(np.max(np.abs(row - self._independent_xy(source))), 1e-12)
            self.assertGreaterEqual(row[1], -1.0 - 1e-9)
            self.assertLessEqual(row[1], 1.0 + 1e-9)
        _image, geom = simplex(rows, ["a", "b", "c", "d"], ["A"] * 4, ["#112233", "#445566"])
        self.assertEqual(geom["outline_kind"], "segment")
        self.assertEqual(geom["corner_text"], "")
        self.assertFalse(geom["many_to_one"])
        self.assertGreater(geom["vertices"][0]["math_y"], 0.0)
        self.assertLess(geom["vertices"][1]["math_y"], 0.0)
        self.assertLess(geom["vertices"][0]["y"], geom["vertices"][1]["y"])
        for point in geom["points"]:
            self.assertLess(abs(point["math_x"]), 1e-12)
        _image3, geom3 = simplex(
            np.array([[0.7, 0.2, 0.1]], dtype=float),
            ["a"], ["A"], ["#111111", "#222222", "#333333"],
        )
        self.assertEqual(geom3["corner_text"], "")
        self.assertFalse(geom3["many_to_one"])
        self.assertEqual(geom3["outline_kind"], "polygon")
        _image4, geom4 = simplex(
            np.array([[0.5, 0.0, 0.5, 0.0], [0.0, 0.5, 0.0, 0.5]], dtype=float),
            ["a", "b"], ["A", "B"], ["#111111", "#222222", "#333333", "#444444"],
        )
        self.assertEqual(geom4["corner_text"], CORNER_TEXT)
        self.assertEqual(geom4["corner_text"], "K>3: different Q can share one point")
        self.assertTrue(geom4["many_to_one"])
        self.assertLess(abs(geom4["points"][0]["math_x"]), 1e-12)
        self.assertLess(abs(geom4["points"][0]["math_y"]), 1e-12)
        self.assertLess(abs(geom4["points"][1]["math_x"]), 1e-12)
        self.assertLess(abs(geom4["points"][1]["math_y"]), 1e-12)

    def test_group_colours_draw_order_and_radius(self):
        from qbar.plot_static import TAB10_PALETTE
        from qbar.polygon import (
            CYCLE_NOTE, GROUP_COLOURS, POINT_R, POINT_R_LARGE, UNGROUPED_COLOUR, simplex,
        )
        self.assertEqual(tuple(GROUP_COLOURS), tuple(TAB10_PALETTE))
        q = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.0],
        ], dtype=float)
        _image, geom = simplex(
            q, ["b1", "a1", "a2", "b2"], ["B", "A", "A", "B"],
            ["#111111", "#222222", "#333333"],
        )
        self.assertEqual(geom["draw_order"], [0, 3, 1, 2])
        self.assertEqual(geom["points"][0]["colour"], GROUP_COLOURS[0])
        self.assertEqual(geom["points"][3]["colour"], GROUP_COLOURS[0])
        self.assertEqual(geom["points"][1]["colour"], GROUP_COLOURS[1])
        self.assertEqual(geom["group_note"], "")
        self.assertEqual(geom["point_radius"], POINT_R)
        tiled = np.tile(np.array([[0.2, 0.5, 0.3]], dtype=float), (11, 1))
        labels = ["g%02d" % index for index in range(11)]
        _image, wide = simplex(
            tiled, ["s%02d" % index for index in range(11)], labels,
            ["#111111", "#222222", "#333333"],
        )
        self.assertEqual(wide["group_note"], CYCLE_NOTE)
        self.assertEqual(wide["points"][0]["colour"], GROUP_COLOURS[0])
        self.assertEqual(wide["points"][10]["colour"], GROUP_COLOURS[0])
        self.assertEqual(wide["points"][1]["colour"], GROUP_COLOURS[1])
        _image, plain = simplex(
            np.array([[0.2, 0.8], [0.6, 0.4]], dtype=float),
            ["a", "b"], ["NA", "other"], ["#aa0000", "#00aa00"],
            has_groups=False,
        )
        self.assertEqual([point["colour"] for point in plain["points"]], [UNGROUPED_COLOUR, UNGROUPED_COLOUR])
        self.assertEqual(
            plain["group_legend"],
            [{"group": "samples", "colour": UNGROUPED_COLOUR, "marker": "circle"}],
        )
        self.assertTrue(plain["ungrouped"])
        self.assertEqual(plain["vertices"][0]["colour"], "#aa0000")
        self.assertEqual(plain["draw_order"], [0, 1])
        big_n = 5001
        big_q = np.full((big_n, 2), 0.5, dtype=float)
        _image, big = simplex(
            big_q,
            ["s%05d" % index for index in range(big_n)],
            ["g%02d" % (index % 20) for index in range(big_n)],
            ["#111111", "#222222"],
        )
        self.assertEqual(big["point_radius"], POINT_R_LARGE)
        self.assertEqual(big["points"][0]["radius"], 2.0)
        edge = np.full((5000, 2), 0.5, dtype=float)
        _image, edge_geom = simplex(
            edge,
            ["s%05d" % index for index in range(5000)],
            ["A"] * 5000,
            ["#111111", "#222222"],
        )
        self.assertEqual(edge_geom["point_radius"], 3.0)

    def test_twelve_groups_cycle_marker_and_bytes(self):
        from qbar.polygon import (
            CYCLE_NOTE, GROUP_COLOURS, MARKERS, SHAPE_NOTE, _note_lines, plan_simplex, simplex,
        )
        colours = ["#111111", "#222222", "#333333"]
        n = 12
        q = np.tile(np.array([[0.2, 0.5, 0.3]], dtype=float), (n, 1))
        labels = ["g%02d" % index for index in range(n)]
        ids = ["s%02d" % index for index in range(n)]
        image, geom = simplex(q, ids, labels, colours)
        again, _again = simplex(q, ids, labels, colours)
        self.assertEqual(image.tobytes(), again.tobytes())
        self.assertEqual(
            [item["marker"] for item in geom["group_legend"]],
            ["circle"] * 10 + ["square"] * 2,
        )
        for index, item in enumerate(geom["group_legend"]):
            self.assertEqual(item["marker"], MARKERS[(index // 10) % 4])
            self.assertEqual(item["colour"], GROUP_COLOURS[index % 10])
            self.assertIn("marker", item)
            self.assertEqual(geom["points"][index]["marker"], item["marker"])
            self.assertEqual(geom["points"][index]["colour"], item["colour"])
        self.assertEqual(geom["group_note"], CYCLE_NOTE)
        self.assertEqual(geom["group_note"], "Colours repeat after 10 groups; marker shape changes.")
        self.assertEqual(geom["shape_note"], "")
        self.assertEqual(
            _note_lines(geom["group_note"]),
            ["Colours repeat after 10 groups;", "marker shape changes."],
        )
        ten = plan_simplex(
            np.tile(q[:1], (10, 1)),
            ["s%02d" % index for index in range(10)],
            ["g%02d" % index for index in range(10)],
            colours,
        )
        self.assertEqual([item["marker"] for item in ten["group_legend"]], ["circle"] * 10)
        self.assertEqual(ten["group_note"], "")
        self.assertEqual(ten["shape_note"], "")
        forty = plan_simplex(
            np.tile(np.array([[1.0, 0.0]], dtype=float), (40, 1)),
            ["s%02d" % index for index in range(40)],
            ["g%02d" % index for index in range(40)],
            ["#111111", "#222222"],
        )
        self.assertEqual(forty["group_legend"][0]["marker"], "circle")
        self.assertEqual(forty["group_legend"][10]["marker"], "square")
        self.assertEqual(forty["group_legend"][20]["marker"], "triangle")
        self.assertEqual(forty["group_legend"][30]["marker"], "diamond")
        self.assertEqual(forty["group_note"], CYCLE_NOTE)
        self.assertEqual(forty["shape_note"], "")
        wide = plan_simplex(
            np.tile(np.array([[1.0, 0.0]], dtype=float), (41, 1)),
            ["s%02d" % index for index in range(41)],
            ["g%02d" % index for index in range(41)],
            ["#111111", "#222222"],
        )
        self.assertEqual(wide["shape_note"], SHAPE_NOTE)
        self.assertEqual(wide["shape_note"], "Shapes repeat after 40 groups.")
        self.assertEqual(wide["group_legend"][40]["marker"], "circle")
        self.assertEqual(wide["points"][40]["marker"], "circle")

    def test_marker_extents_match_the_circle(self):
        import math
        from qbar.polygon import _marker_points
        radius = 3.0
        diameter = 2.0 * radius
        for marker in ("square", "diamond"):
            pts = _marker_points(10.0, 20.0, radius, marker)
            xs = [point[0] for point in pts]
            ys = [point[1] for point in pts]
            self.assertAlmostEqual(max(xs) - min(xs), diameter, places=9)
            self.assertAlmostEqual(max(ys) - min(ys), diameter, places=9)
            self.assertAlmostEqual((max(xs) + min(xs)) / 2.0, 10.0, places=9)
            self.assertAlmostEqual((max(ys) + min(ys)) / 2.0, 20.0, places=9)
        pts = _marker_points(0.0, 0.0, radius, "triangle")
        xs = [point[0] for point in pts]
        ys = [point[1] for point in pts]
        self.assertAlmostEqual(max(xs) - min(xs), diameter, places=9)
        self.assertAlmostEqual(max(ys) - min(ys), radius * math.sqrt(3.0), places=9)
        self.assertAlmostEqual((max(xs) + min(xs)) / 2.0, 0.0, places=9)
        self.assertAlmostEqual((max(ys) + min(ys)) / 2.0, 0.0, places=9)
        top = min(pts, key=lambda point: point[1])
        self.assertAlmostEqual(top[0], 0.0, places=9)
        self.assertAlmostEqual(top[1], min(ys), places=9)

    def test_long_labels_stay_inside_and_short_labels_stay(self):
        import contextlib
        import io
        from qbar.messages import text
        from qbar.polygon import simplex
        long_name = "A" * 60
        zh = text("polygon_label_truncated", "zh", names="C2")
        self.assertIn("C2", zh)
        self.assertIn("图例", zh)
        for k in (4, 6):
            q = np.full((2, k), 1.0 / k, dtype=float)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                image, geom = simplex(
                    q, ["s0", "s1"], ["A", "B"],
                    ["#112233"] * k, [long_name] * k,
                )
            note = err.getvalue()
            self.assertEqual(note.count("\n"), 1)
            self.assertIn("bar legend", note)
            self.assertIn("C2", geom["truncated_vertices"])
            self.assertIn("C2", note)
            for name in geom["truncated_vertices"]:
                self.assertIn(name, note)
            gutter = geom["plot"]["x"] + geom["plot"]["width"]
            pixels = image.load()
            width, height = image.size
            for y in range(height):
                self.assertEqual(pixels[0, y], (255, 255, 255))
            for vertex in geom["vertices"]:
                if vertex["truncated"]:
                    self.assertTrue(vertex["label"].endswith("..."))
                    self.assertLess(len(vertex["label"]), 60)
                    self.assertEqual(vertex["label_full"], long_name)
                else:
                    self.assertEqual(vertex["label"], long_name)
                if vertex["label_anchor"] != "lm":
                    continue
                y_mid = int(round(vertex["y"] + vertex["label_dy"]))
                y0 = max(0, y_mid - 16)
                y1 = min(height, y_mid + 16)
                for y in range(y0, y1):
                    for x in range(int(gutter), width):
                        self.assertEqual(pixels[x, y], (255, 255, 255))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            _image, geom = simplex(
                np.full((1, 4), 0.25, dtype=float),
                ["s0"], ["A"], ["#112233"] * 4, ["C1", "C2", "C3", "C4"],
            )
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(geom["truncated_vertices"], [])
        self.assertEqual(
            [vertex["label"] for vertex in geom["vertices"]],
            ["C1", "C2", "C3", "C4"],
        )
        self.assertTrue(all(not vertex["truncated"] for vertex in geom["vertices"]))

    def test_tsv_bar_order_raw_q_and_selected_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b"])
            groups = self._groups(tmp, ["a", "b"], ["A", "A"])
            q3 = self._q(os.path.join(tmp, "t.3.Q"), [[0.5, 0.2, 0.1], [0.7, 0.2, 0.1]])
            out = os.path.join(tmp, "out")
            result = qbar.api.run(qbar.build_parser().parse_args([
                "--q", q3, "--ids", ids, "--groups", groups,
                "--polygon", "simplex", "--within", "input", "--outdir", out,
            ]), [
                "--q", q3, "--ids", ids, "--groups", groups,
                "--polygon", "simplex", "--within", "input", "--outdir", out,
            ])
            with open(os.path.join(out, "polygon_K3.tsv"), encoding="utf-8") as handle:
                body = handle.read()
            self.assertTrue(body.endswith("\n"))
            lines = body.splitlines()
            self.assertEqual(lines[0], "iid\tgroup\tx\ty\tq1\tq2\tq3")
            self.assertEqual(len(lines), 3)
            bar_ids, bar_groups = self._bar_rows(out)
            plotted = result.aligned[3][result.order]
            expect = self._independent_xy(plotted)
            for index, line in enumerate(lines[1:]):
                fields = line.split("\t")
                self.assertEqual(fields[0], bar_ids[index])
                self.assertEqual(fields[1], bar_groups[index])
                self.assertEqual(fields[2], "%.6f" % expect[index, 0])
                self.assertEqual(fields[3], "%.6f" % expect[index, 1])
                for column in range(3):
                    self.assertEqual(fields[4 + column], "%.6f" % plotted[index, column])
            self.assertEqual(lines[1].split("\t")[4:7], ["0.500000", "0.200000", "0.100000"])
            self.assertNotEqual(lines[1].split("\t")[3], "0.437500")
            self.assertTrue(os.path.isfile(os.path.join(out, "polygon_K3.png")))
            q2 = self._q(os.path.join(tmp, "t.2.Q"), [[0.2, 0.8], [0.6, 0.4]])
            largest = os.path.join(tmp, "largest")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--polygon", "simplex", "--outdir", largest,
            ])
            self.assertTrue(os.path.isfile(os.path.join(largest, "polygon_K3.png")))
            self.assertTrue(os.path.isfile(os.path.join(largest, "polygon_K3.tsv")))
            self.assertFalse(os.path.isfile(os.path.join(largest, "polygon_K2.png")))
            chosen = os.path.join(tmp, "chosen")
            qbar.main([
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--polygon", "simplex", "--polygon-k", "2", "--outdir", chosen,
            ])
            self.assertTrue(os.path.isfile(os.path.join(chosen, "polygon_K2.png")))
            self.assertFalse(os.path.isfile(os.path.join(chosen, "polygon_K3.png")))

    def test_colours_match_bar_after_permutation(self):
        from qbar.api import column_owners, legend_lines
        from qbar.plot_static import TAB10_PALETTE
        from qbar.polygon import simplex
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b", "c"])
            groups = self._groups(tmp, ["a", "b", "c"], ["A", "A", "B"])
            q2 = self._q(os.path.join(tmp, "t.2.Q"), [[0.80, 0.20], [0.70, 0.30], [0.20, 0.80]])
            q3_rows = [[0.10, 0.70, 0.20], [0.15, 0.65, 0.20], [0.70, 0.10, 0.20]]
            q3 = self._q(os.path.join(tmp, "t.3.Q"), q3_rows)
            argv = [
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--palette", "tab10", "--polygon", "simplex", "--polygon-k", "3",
                "--outdir", os.path.join(tmp, "out"),
            ]
            result = qbar.api.run(qbar.build_parser().parse_args(argv), argv)
            self.assertNotEqual(list(result.permutations[3]), [0, 1, 2])
            self.assertEqual(list(result.colours[3]), list(TAB10_PALETTE[:3]))
            self.assertFalse(np.allclose(result.aligned[3], np.asarray(q3_rows, dtype=float)))
            with open(os.path.join(tmp, "out", "perm_K3.tsv"), encoding="utf-8") as handle:
                hexes = [line.split("\t")[2] for line in handle.read().splitlines()[1:]]
            self.assertEqual(hexes, list(result.colours[3]))
            bar_ids, bar_groups = self._bar_rows(os.path.join(tmp, "out"))
            plotted = result.aligned[3][result.order]
            owners = column_owners(result.aligned[3], ["a", "b", "c"], ["A", "A", "B"], {})
            legend = legend_lines(result.aligned[3], ["A", "A", "B"], owners, result.colours[3])
            image, geom = simplex(plotted, bar_ids, bar_groups, result.colours[3], legend, k=3)
            self.assertEqual(geom["colours"], list(result.colours[3]))
            with open(os.path.join(tmp, "out", "polygon_K3.tsv"), encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            expect = self._independent_xy(plotted)
            for index, line in enumerate(lines[1:]):
                fields = line.split("\t")
                for column in range(3):
                    self.assertEqual(fields[4 + column], "%.6f" % plotted[index, column])
                self.assertEqual(fields[2], "%.6f" % expect[index, 0])
                self.assertEqual(fields[3], "%.6f" % expect[index, 1])
            with open(os.path.join(tmp, "out", "polygon_K3.png"), "rb") as handle:
                self.assertEqual(handle.read(), self._png_bytes(image))
            painted = [
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--palette", "tab10", "--color", "C1=#112233",
                "--polygon", "simplex", "--polygon-k", "3",
                "--outdir", os.path.join(tmp, "painted"),
            ]
            painted_result = qbar.api.run(qbar.build_parser().parse_args(painted), painted)
            self.assertEqual(painted_result.colours[3][0], "#112233")
            bar_ids, bar_groups = self._bar_rows(os.path.join(tmp, "painted"))
            owners = column_owners(
                painted_result.aligned[3], ["a", "b", "c"], ["A", "A", "B"], {},
            )
            legend = legend_lines(
                painted_result.aligned[3], ["A", "A", "B"], owners, painted_result.colours[3],
            )
            _image, geom = simplex(
                painted_result.aligned[3][painted_result.order],
                bar_ids, bar_groups, painted_result.colours[3], legend, k=3,
            )
            self.assertEqual(geom["vertices"][0]["colour"], "#112233")
            self.assertEqual(geom["colours"], list(painted_result.colours[3]))

    def test_state_names_and_colours(self):
        import json
        from qbar.api import column_owners, legend_lines
        from qbar.polygon import simplex
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b"])
            groups = self._groups(tmp, ["a", "b"], ["A", "B"])
            q2 = self._q(os.path.join(tmp, "t.2.Q"), [[0.8, 0.2], [0.25, 0.75]])
            editor = os.path.join(tmp, "editor")
            qbar.main(["--q", q2, "--ids", ids, "--groups", groups, "--editor", "--outdir", editor])
            with open(os.path.join(editor, "state.json"), encoding="utf-8") as handle:
                state = json.load(handle)
            state["clusters"]["2"][0]["colour"] = "#112233"
            state["clusters"]["2"][1]["colour"] = "#445566"
            state["clusters"]["2"][0]["name"] = "Alpha"
            state["clusters"]["2"][1]["name"] = "Beta"
            path = os.path.join(tmp, "state.json")
            with open(path, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(state, handle)
                handle.write("\n")
            argv = [
                "--q", q2, "--ids", ids, "--groups", groups,
                "--state", path, "--polygon", "simplex",
                "--outdir", os.path.join(tmp, "replay"),
            ]
            result = qbar.api.run(qbar.build_parser().parse_args(argv), argv)
            self.assertEqual(list(result.colours[2]), ["#112233", "#445566"])
            bar_ids, bar_groups = self._bar_rows(os.path.join(tmp, "replay"))
            owners = column_owners(result.aligned[2], ["a", "b"], ["A", "B"], {})
            legend = legend_lines(
                result.aligned[2], ["A", "B"], owners, result.colours[2], ["Alpha", "Beta"],
            )
            image, geom = simplex(
                result.aligned[2][result.order],
                bar_ids, bar_groups, result.colours[2], legend, k=2,
            )
            self.assertTrue(geom["legend"][0].startswith("Alpha"))
            self.assertTrue(geom["legend"][1].startswith("Beta"))
            self.assertEqual(geom["colours"], ["#112233", "#445566"])
            with open(os.path.join(tmp, "replay", "polygon_K2.png"), "rb") as handle:
                self.assertEqual(handle.read(), self._png_bytes(image))

    def test_core_mask_keeps_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b"])
            groups = self._groups(tmp, ["a", "b"], ["A", "A"])
            q2 = self._q(os.path.join(tmp, "t.2.Q"), [[0.90, 0.10], [0.60, 0.40]])
            q3 = self._q(os.path.join(tmp, "t.3.Q"), [[0.85, 0.10, 0.05], [0.55, 0.25, 0.20]])
            out = os.path.join(tmp, "out")
            argv = [
                "--q", q2, q3, "--ids", ids, "--groups", groups,
                "--align-mode", "core", "--align-groups", "A", "--qmax", "0.75",
                "--polygon", "simplex", "--polygon-k", "3", "--outdir", out,
            ]
            result = qbar.api.run(qbar.build_parser().parse_args(argv), argv)
            with open(os.path.join(out, "polygon_K3.tsv"), encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(len(lines), 3)
            plotted = result.aligned[3][result.order]
            for index, line in enumerate(lines[1:]):
                fields = line.split("\t")
                self.assertEqual(fields[4], "%.6f" % plotted[index, 0])
                self.assertEqual(fields[5], "%.6f" % plotted[index, 1])
                self.assertEqual(fields[6], "%.6f" % plotted[index, 2])

    def test_default_writes_no_polygon_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            qpath = self._q(os.path.join(tmp, "t.2.Q"), [[0.25, 0.75], [0.40, 0.60]])
            ids = self._ids(tmp, ["a", "b"])
            plain = os.path.join(tmp, "plain")
            qbar.main(["--q", qpath, "--ids", ids, "--outdir", plain])
            self.assertFalse(any(name.startswith("polygon_") for name in os.listdir(plain)))
            explicit = os.path.join(tmp, "explicit")
            qbar.main([
                "--q", qpath, "--ids", ids, "--polygon", "none", "--outdir", explicit,
            ])
            self.assertFalse(any(name.startswith("polygon_") for name in os.listdir(explicit)))

    def test_deterministic_bytes(self):
        from qbar.polygon import simplex
        q = np.array([[0.75, 0.25], [0.25, 0.75], [0.0, 1.0]], dtype=float)
        first, _geom = simplex(q, ["a", "b", "c"], ["A", "A", "B"], ["#112233", "#445566"])
        second, _geom2 = simplex(q, ["a", "b", "c"], ["A", "A", "B"], ["#112233", "#445566"])
        self.assertEqual(self._png_bytes(first), self._png_bytes(second))
        with tempfile.TemporaryDirectory() as tmp:
            ids = self._ids(tmp, ["a", "b", "c"])
            groups = self._groups(tmp, ["a", "b", "c"], ["A", "A", "B"])
            qpath = self._q(os.path.join(tmp, "t.2.Q"), q)
            left = os.path.join(tmp, "left")
            right = os.path.join(tmp, "right")
            argv_left = [
                "--q", qpath, "--ids", ids, "--groups", groups,
                "--polygon", "simplex", "--outdir", left,
            ]
            argv_right = [
                "--q", qpath, "--ids", ids, "--groups", groups,
                "--polygon", "simplex", "--outdir", right,
            ]
            qbar.main(argv_left)
            qbar.main(argv_right)
            for name in ("polygon_K2.png", "polygon_K2.tsv"):
                with open(os.path.join(left, name), "rb") as handle:
                    left_bytes = handle.read()
                with open(os.path.join(right, name), "rb") as handle:
                    right_bytes = handle.read()
                self.assertEqual(left_bytes, right_bytes)

    def test_vector_writes_no_polygon_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            qpath = self._q(os.path.join(tmp, "t.2.Q"), [[0.25, 0.75], [0.40, 0.60]])
            ids = self._ids(tmp, ["a", "b"])
            out = os.path.join(tmp, "out")
            qbar.main([
                "--q", qpath, "--ids", ids, "--polygon", "simplex",
                "--vector", "both", "--outdir", out,
            ])
            self.assertTrue(os.path.isfile(os.path.join(out, "polygon_K2.png")))
            self.assertFalse(os.path.isfile(os.path.join(out, "polygon_K2.pdf")))
            self.assertFalse(os.path.isfile(os.path.join(out, "polygon_K2.svg")))
            self.assertTrue(os.path.isfile(os.path.join(out, "bar_K2.svg")))

    def test_tab_in_iid_is_refused(self):
        from qbar.messages import text
        from qbar.polygon import simplex
        with self.assertRaises(SystemExit) as ctx:
            simplex(
                np.array([[0.4, 0.6]], dtype=float),
                ["bad\tid"], ["A"], ["#111111", "#222222"],
            )
        self.assertEqual(ctx.exception.code, text("polygon_field", "en", kind="iid", row=1))
        self.assertIn("iid", text("polygon_field", "zh", kind="iid", row=1))

    def test_config_keys_are_accepted(self):
        from qbar.config import validate_config
        parser = qbar.build_parser()
        coerced = validate_config({"polygon": "simplex", "polygon_k": 4}, parser)
        self.assertEqual(coerced["polygon"], "simplex")
        self.assertEqual(coerced["polygon_k"], 4)
        with self.assertRaises(SystemExit) as ctx:
            validate_config({"polygon": "pie"}, parser)
        self.assertIn("polygon", ctx.exception.code)

    @unittest.skipUnless(_yaml_mod is not None, "PyYAML is not installed")
    def test_config_key_polygon(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            q2 = self._q(os.path.join(tmp, "t.2.Q"), [[0.25, 0.75], [0.40, 0.60]])
            q3 = self._q(os.path.join(tmp, "t.3.Q"), [[0.2, 0.3, 0.5], [0.5, 0.2, 0.3]])
            ids = self._ids(tmp, ["a", "b"])
            cfg = os.path.join(tmp, "run.yaml")
            with open(cfg, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("polygon: simplex\npolygon_k: 2\n")
            out = os.path.join(tmp, "out")
            qbar.main(["--config", cfg, "--q", q2, q3, "--ids", ids, "--outdir", out])
            self.assertTrue(os.path.isfile(os.path.join(out, "polygon_K2.png")))
            self.assertFalse(os.path.isfile(os.path.join(out, "polygon_K3.png")))
            with open(os.path.join(out, "config_resolved.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["polygon"], "simplex")
            self.assertEqual(payload["polygon_k"], 2)
            self.assertEqual(payload["sources"]["polygon"], "config")
            self.assertEqual(payload["sources"]["polygon_k"], "config")
            self.assertEqual(payload["id_col"], "analysis_IID")
            self.assertEqual(payload["group_col"], "Dong_Grp")
            self.assertEqual(payload["palette"], "science")

    def test_polygon_import_does_not_load_pil(self):
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
        with open(os.path.join(src, "qbar", "polygon.py"), encoding="utf-8") as handle:
            for line in handle:
                self.assertFalse(line.startswith("import PIL"))
                self.assertFalse(line.startswith("from PIL"))
                self.assertNotIn("mock-up", line)
                self.assertNotIn("mockup", line.lower())
        if os.environ.get("QBAR_TEST_INSTALLED") == "1":
            code = (
                "import qbar.polygon\n"
                "import sys\n"
                "raise SystemExit(0 if 'PIL' not in sys.modules else 1)\n"
            )
        else:
            code = (
                "import sys\n"
                "sys.path.insert(0, %r)\n"
                "import qbar.polygon\n"
                "raise SystemExit(0 if 'PIL' not in sys.modules else 1)\n"
            ) % src
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tempfile.mkdtemp(),
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)


def _export_bytes(root):
    found = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root)
            with open(path, "rb") as handle:
                found[rel] = handle.read()
    return found


class WebPageTests(unittest.TestCase):
    _PRIVACY = (
        "Your files stay in this browser. They are not uploaded. "
        "The page loads one pinned Pyodide build and the local qbar wheel "
        "while the status says loading. After the status says ready, the page "
        "does not make another network request. The run and the downloads stay "
        "in this browser."
    )

    def _checkout(self, name):
        return _read_checkout(name)

    def test_page_has_no_external_url(self):
        import re
        html = self._checkout("web/index.html")
        self.assertIsNone(re.search(r"https?://", html))
        self.assertNotIn("integrity=", html)
        self.assertNotIn("pyodide-script", html)
        self.assertIn(self._PRIVACY, html)
        self.assertIn("209715200", html)
        self.assertIn('id="build-info"', html)
        self.assertIn("./dist/build-info.json", self._checkout("web/app.js"))
        self.assertNotIn("innerHTML", html)
        self.assertIn("Enter an integer", self._checkout("web/page_argv.mjs"))
        root = os.path.dirname(os.path.abspath(__file__))
        web = os.path.join(root, "web")
        for name in sorted(os.listdir(web)):
            if not name.endswith((".html", ".js", ".mjs", ".css")):
                continue
            text = self._checkout(os.path.join("web", name))
            self.assertIsNone(re.search(r"https?://", text), name)
            self.assertNotIn("innerHTML", text)

    def test_runtime_keeps_package_checksums(self):
        import json
        worker = self._checkout("web/worker.js")
        self.assertIn("qbar.api", worker)
        self.assertIn("build_parser", worker)
        self.assertIn("deps=False", worker)
        self.assertIn("checkIntegrity: true", worker)
        self.assertNotIn("checkIntegrity: false", worker)
        self.assertIn('new URL("./dist/pyodide/"', worker)
        init = worker.split("async function onInit", 1)[1].split("async function onRun", 1)[0]
        self.assertLess(init.find("WHEEL_NAME.test"), init.find("wheelResponse"))
        self.assertGreater(init.find("WHEEL_NAME.test"), 0)
        pins = json.loads(self._checkout("web/pyodide-pins.json"))
        self.assertEqual(pins["version"], "314.0.7")
        self.assertEqual(pins["date_checked"], "2026-10-24")
        for name in (
            "pyodide.mjs",
            "pyodide.asm.mjs",
            "pyodide.asm.wasm",
            "python_stdlib.zip",
            "pyodide-lock.json",
        ):
            self.assertIn(name, pins["files"])
            self.assertEqual(len(pins["files"][name]["sha256"]), 64)

    def test_docs_repeat_the_privacy_sentence(self):
        self.assertIn(self._PRIVACY, self._checkout("docs/web.md"))
        self.assertIn("docs/web.md", self._checkout("README.md"))
        ignore = self._checkout(".gitignore")
        self.assertRegex(ignore, r"(?m)^web/dist/$")

    def test_row_count_message_names_both_counts(self):
        from qbar.messages import text
        msg = text("row_count", "en", k=2, nrows=5, n=9)
        self.assertIn("5", msg)
        self.assertIn("9", msg)

    def test_build_web_manifest_sha256(self):
        import shutil
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "build_web.py")
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
            env["PIP_NO_INPUT"] = "1"
            try:
                proc = subprocess.run(
                    [sys.executable, script, "--offline", tmp],
                    cwd=os.path.dirname(os.path.abspath(__file__)),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
            except subprocess.TimeoutExpired:
                self.skipTest("pip wheel --offline did not finish")
            manifest = os.path.join(tmp, "manifest.json")
            if not os.path.isfile(manifest):
                self.skipTest("pip wheel is unavailable")
            import json
            payload = json.load(open(manifest, encoding="utf-8"))
            wheel = os.path.join(tmp, payload["wheel"])
            digest = hashlib_sha256(wheel)
            self.assertEqual(payload["sha256"], digest)
            self.assertTrue(payload["wheel"].startswith("qbar_plot-"))
            self.assertTrue(payload["wheel"].endswith(".whl"))
            # A fresh directory has no Pyodide files. Offline mode must not
            # download them. Exit 3 means those files are absent.
            if proc.returncode not in (0, 3):
                self.fail(proc.stderr or proc.stdout)
            info_path = os.path.join(tmp, "build-info.json")
            self.assertTrue(os.path.isfile(info_path), proc.stderr or proc.stdout)

    def test_build_info_writer(self):
        import importlib.util
        import json
        root = os.path.dirname(os.path.abspath(__file__))
        script = os.path.join(root, "tools", "build_web.py")
        spec = importlib.util.spec_from_file_location("qbar_build_web", script)
        if spec is None or spec.loader is None:
            self.skipTest("cannot load tools/build_web.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rev = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        status = subprocess.run(
            ["git", "-C", root, "status", "--porcelain"],
            capture_output=True,
            text=True,
        )
        if rev.returncode != 0 or status.returncode != 0:
            self.skipTest("git rev-parse or git status failed")
        version = None
        for line in self._checkout("src/qbar/__init__.py").splitlines():
            if line.startswith("__version__"):
                version = line.split("=", 1)[1].strip().strip("\"'")
        self.assertEqual(version, qbar.__version__)
        commit = rev.stdout.strip()
        dirty = bool(status.stdout.strip())
        with tempfile.TemporaryDirectory() as tmp:
            info = mod.write_build_info(root, tmp)
            self.assertIsNotNone(info)
            with open(os.path.join(tmp, "build-info.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
        self.assertEqual(payload["version"], version)
        self.assertEqual(payload["commit"], commit)
        self.assertEqual(len(commit), 40)
        self.assertEqual(payload["dirty"], dirty)
        prefix = "qbar %s (commit %s)" % (version, commit[:12])
        self.assertTrue(payload["display"].startswith(prefix))
        if dirty:
            self.assertTrue(payload["display"].endswith(" dirty"))
        else:
            self.assertEqual(payload["display"], prefix)
        self.assertEqual(info["display"], payload["display"])

    def test_pages_index_keeps_existing_files(self):
        import importlib.util
        root = os.path.dirname(os.path.abspath(__file__))
        script = os.path.join(root, "tools", "write_pages_index.py")
        spec = importlib.util.spec_from_file_location("qbar_write_pages_index", script)
        if spec is None or spec.loader is None:
            self.skipTest("cannot load tools/write_pages_index.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("v0.9.0", "v0.10.0", "v0.2.0.dev0"):
                os.makedirs(os.path.join(tmp, name))
                with open(os.path.join(tmp, name, "keep.txt"), "w", encoding="utf-8") as handle:
                    handle.write(name + "\n")
            with open(os.path.join(tmp, "KEEP.txt"), "w", encoding="utf-8") as handle:
                handle.write("root\n")
            with open(os.path.join(tmp, "v0.8.0"), "w", encoding="utf-8") as handle:
                handle.write("not a directory\n")
            names = mod.write_index(tmp)
            self.assertEqual(names, ["v0.9.0", "v0.10.0"])
            with open(os.path.join(tmp, "index.html"), encoding="utf-8") as handle:
                html = handle.read()
            self.assertIn('href="./v0.10.0/"', html)
            self.assertIn("Latest: <a href=\"./v0.10.0/\">v0.10.0</a>", html)
            self.assertIn('href="./v0.9.0/"', html)
            self.assertNotIn("v0.2.0.dev0", html)
            self.assertNotIn("http://", html)
            self.assertNotIn("https://", html)
            for name in ("v0.9.0", "v0.10.0", "v0.2.0.dev0"):
                with open(os.path.join(tmp, name, "keep.txt"), encoding="utf-8") as handle:
                    self.assertEqual(handle.read(), name + "\n")
            with open(os.path.join(tmp, "KEEP.txt"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "root\n")
            with open(os.path.join(tmp, "v0.8.0"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "not a directory\n")

    def test_node_syntax_when_node_exists(self):
        import shutil
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        root = os.path.dirname(os.path.abspath(__file__))
        for name in ("web/app.js", "web/worker.js", "web/page_argv.mjs"):
            proc = subprocess.run(
                [node, "--check", os.path.join(root, name)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
        script = (
            "import { qFilesForJob } from './web/page_argv.mjs';\n"
            "const named = [{role:'q', name:'a.2.Q'}, {role:'q', name:'a.3.Q'}];\n"
            "for (const bad of ['', ' ', '1.5', 'no', null]) {\n"
            "  let threw = false;\n"
            "  try { qFilesForJob({files: named, kMin: bad, kMax: 3}); }\n"
            "  catch (e) { threw = String(e && e.message || e).indexOf('integer') >= 0; }\n"
            "  if (!threw) process.exit(1);\n"
            "}\n"
            "const ok = qFilesForJob({files: named, kMin: 2, kMax: '3'});\n"
            "if (ok.length !== 2) process.exit(1);\n"
            "const plain = qFilesForJob({files:[{role:'q', name:'plain.Q'}], kMin: null, kMax: null});\n"
            "if (plain.length !== 1) process.exit(1);\n"
        )
        proc = subprocess.run(
            [node, "--input-type=module", "-e", script],
            cwd=root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


def hashlib_sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class FactPackCoverageTests(unittest.TestCase):
    def test_every_long_option_is_in_a_fact_pack_and_in_cli_md(self):
        """Every long option except --help is documented.

        The search is a whole option string. ``--q`` does not count as
        present inside ``--q-format``, and ``--align`` does not count as
        present inside ``--align-method``. ``-h`` and ``--help`` are skipped.
        """
        import glob
        import re
        root = os.path.dirname(os.path.abspath(__file__))
        flags = []
        for action in qbar.build_parser()._actions:
            for opt in action.option_strings:
                if opt.startswith("--") and opt != "--help":
                    flags.append(opt)
        pack_dir = os.path.join(root, "docs", "factpacks")
        cli_path = os.path.join(root, "docs", "cli.md")
        self.assertTrue(os.path.isdir(pack_dir), "missing %s" % pack_dir)
        self.assertTrue(os.path.isfile(cli_path), "missing %s" % cli_path)
        packs = []
        for path in sorted(glob.glob(os.path.join(pack_dir, "*.md"))):
            with open(path, encoding="utf-8") as handle:
                packs.append(handle.read())
        pack_text = "\n".join(packs)
        with open(cli_path, encoding="utf-8") as handle:
            cli_text = handle.read()

        def has(text, opt):
            return re.search(
                r"(?<![\w-])" + re.escape(opt) + r"(?![\w-])",
                text,
            ) is not None

        missing_packs = [opt for opt in flags if not has(pack_text, opt)]
        missing_cli = [opt for opt in flags if not has(cli_text, opt)]
        self.assertEqual(
            missing_packs,
            [],
            "flags missing from docs/factpacks: %s" % ", ".join(missing_packs),
        )
        self.assertEqual(
            missing_cli,
            [],
            "flags missing from docs/cli.md: %s" % ", ".join(missing_cli),
        )


def _q17_two(n):
    """Q17 ``two`` indicator block: pure columns, then ``0.3 + 0.4 * q0``."""
    half = int(n) // 2
    prev = np.zeros((n, 2), dtype=float)
    prev[:half, 0] = 1.0
    prev[half:, 1] = 1.0
    mixture = np.empty(n, dtype=float)
    mixture[:half] = 0.7
    mixture[half:] = 0.3
    return prev, np.column_stack([prev, mixture])


class AffinePearsonTieTests(unittest.TestCase):
    def test_q17_two_keeps_the_pure_column(self):
        from qbar.align import col_pearson, match_next
        from qbar.report import split_parent_of

        for n in (200, 1000):
            prev, nxt = _q17_two(n)
            pure = prev[:, 0]
            clipped = col_pearson(pure, 0.3 + 0.4 * pure)
            self.assertLessEqual(clipped, 1.0)
            self.assertGreater(clipped, 1.0 - 1e-6)
            mask = np.ones(n, dtype=bool)
            for method in ("greedy", "hungarian"):
                with self.subTest(n=n, method=method, order="file"):
                    perm, _scores = match_next(prev, nxt, mask, method)
                    self.assertEqual(list(perm), [0, 1, 2])
                    parent, share, _runner, runner = split_parent_of(
                        prev, nxt[:, perm[-1]], mask,
                    )
                    self.assertEqual(parent, 0)
                    self.assertAlmostEqual(share, 0.7, places=6)
                    self.assertAlmostEqual(runner, 0.3, places=6)
                with self.subTest(n=n, method=method, order="mixture-first"):
                    swapped = np.column_stack([nxt[:, 2], nxt[:, 1], nxt[:, 0]])
                    perm, _scores = match_next(prev, swapped, mask, method)
                    self.assertEqual(list(perm), [2, 1, 0])
                    parent, share, _runner, runner = split_parent_of(
                        prev, swapped[:, perm[-1]], mask,
                    )
                    self.assertEqual(parent, 0)
                    self.assertAlmostEqual(share, 0.7, places=6)
                    self.assertAlmostEqual(runner, 0.3, places=6)

    def test_align_method_help_names_replicate_pearson(self):
        action = next(
            item for item in qbar.build_parser()._actions
            if "--align-method" in item.option_strings
        )
        self.assertIn("within-K replicates by Pearson", action.help)
        self.assertIn("cross-K scores use G'", action.help)


class CircularVectorCapCliTests(unittest.TestCase):
    def test_over_cap_circular_cli_creates_nothing(self):
        from unittest import mock
        import qbar.plot_circular as plot_circular
        with tempfile.TemporaryDirectory() as tmp:
            q_path = os.path.join(tmp, "t.2.Q")
            np.savetxt(q_path, [[0.7, 0.3], [0.2, 0.8]], fmt="%.6f")
            ids = os.path.join(tmp, "ids.txt")
            with open(ids, "w", encoding="utf-8") as handle:
                handle.write("a\nb\n")
            out = os.path.join(tmp, "out")
            with mock.patch.object(plot_circular, "CIRCULAR_VECTOR_CAP", 0):
                with self.assertRaises(SystemExit) as caught:
                    qbar.main([
                        "--q", q_path,
                        "--ids", ids,
                        "--circular",
                        "--vector", "svg",
                        "--outdir", out,
                    ])
            message = caught.exception.code
            if not isinstance(message, str):
                message = str(caught.exception)
            self.assertIn("subpaths after merging", message)
            self.assertIn("cap of 0", message)
            self.assertIn("--vector off", message)
            self.assertFalse(os.path.exists(out))
            self.assertFalse(os.path.exists(os.path.join(out, "order.tsv")))
            self.assertFalse(os.path.exists(os.path.join(out, "circular.svg")))
            self.assertFalse(os.path.exists(os.path.join(out, "circular.pdf")))
            self.assertFalse(os.path.exists(os.path.join(out, "circular.png")))
            self.assertFalse(os.path.exists(os.path.join(out, "linkage_global.tsv")))


class PearsonMseTieBreakTests(unittest.TestCase):
    """|r1 - r2| <= 1e-12 follows MSE. A larger gap follows Pearson."""

    def _match(self, method, columns):
        """One old column against ``columns``, a list of (r, mse) pairs.

        Column j is identified by ``q_new[0, j] == j``. Both matchers read
        Pearson and MSE through ``col_pearson`` and ``_col_mse``.
        """
        from unittest import mock
        n_new = len(columns)
        q_prev = np.zeros((2, 1))
        q_new = np.zeros((2, n_new))
        for j in range(n_new):
            q_new[0, j] = j
        mask = np.ones(2, dtype=bool)
        table = {j: columns[j] for j in range(n_new)}

        def fake_pearson(_prev, new_col):
            return table[int(new_col[0])][0]

        def fake_mse(_prev, new_col):
            return table[int(new_col[0])][1]

        with mock.patch("qbar.align.col_pearson", side_effect=fake_pearson), \
                mock.patch("qbar.align._col_mse", side_effect=fake_mse):
            perm, rs = qbar.match_next(q_prev, q_new, mask, method)
        return perm, rs

    def test_tie_window_and_strict_gap(self):
        low = (0.9, 0.0)
        tied_worse = (0.9 + 1e-12, 10.0)
        close_mse = (0.9, 0.01)
        tied_mse = (0.9 + 1e-12, 0.02)
        strict = (0.9 + 1e-11, 10.0)
        cases = (
            ("tie-mse-0", low, tied_worse, low),
            ("tie-mse-0.01", close_mse, tied_mse, close_mse),
            ("strict-r", low, strict, strict),
        )
        for method in ("greedy", "hungarian"):
            for name, left, right, winner in cases:
                for order in ((left, right), (right, left)):
                    with self.subTest(method=method, name=name, order=order):
                        perm, rs = self._match(method, list(order))
                        chosen = order[perm[0]]
                        self.assertEqual(chosen, winner)
                        self.assertAlmostEqual(rs[0], winner[0])
                        self.assertIsNone(rs[-1])

    def test_hungarian_sum_keeps_the_tie_across_rows(self):
        """Three tied rows must not spend a match on the worse MSE column.

        Each old column has its own r=0.9, mse=0 column. One extra column
        is r=0.9+1e-12, mse=10. Those Pearson values share a snapped
        anchor, so the extra column stays unmatched.
        """
        from unittest import mock
        n_old = 3
        n_new = 4
        q_prev = np.zeros((2, n_old))
        q_new = np.zeros((2, n_new))
        for c in range(n_old):
            q_prev[0, c] = c
        for j in range(n_new):
            q_new[0, j] = j
        mask = np.ones(2, dtype=bool)

        def fake_pearson(prev, new_col):
            old = int(prev[0])
            new = int(new_col[0])
            if new == old:
                return 0.9
            if new == n_new - 1:
                return 0.9 + 1e-12
            return -1.0

        def fake_mse(prev, new_col):
            old = int(prev[0])
            new = int(new_col[0])
            if new == old:
                return 0.0
            if new == n_new - 1:
                return 10.0
            return 1.0

        with mock.patch("qbar.align.col_pearson", side_effect=fake_pearson), \
                mock.patch("qbar.align._col_mse", side_effect=fake_mse):
            perm, rs = qbar.match_next(q_prev, q_new, mask, "hungarian")
        self.assertEqual(perm[:n_old], [0, 1, 2])
        self.assertEqual(perm[-1], 3)
        self.assertEqual(rs[:n_old], [0.9, 0.9, 0.9])
        self.assertIsNone(rs[-1])

    def test_hungarian_maximizes_cardinal_pearson_sum(self):
        """MSE on the better Pearson edges must not change the cardinal sum.

        The third column is r=-1 so the stated 2 by 2 choice is the only
        competitive injection. ``match_next`` still needs K+1 columns.
        """
        from unittest import mock
        # name, pearson rows, mse rows, matched columns
        cases = (
            (
                "0.99 beats 0.21",
                [[0.99, 0.10, -1.0], [0.11, 0.00, -1.0]],
                [[100.0, 0.0, 0.0], [0.0, 100.0, 0.0]],
                [0, 1],
            ),
            (
                "1.01 beats 0.99",
                [[0.99, 0.50, -1.0], [0.51, 0.00, -1.0]],
                [[0.0, 100.0, 0.0], [100.0, 0.0, 0.0]],
                [1, 0],
            ),
        )
        for name, pearson, mse, expect in cases:
            with self.subTest(name=name):
                q_prev = np.zeros((2, 2))
                q_new = np.zeros((2, 3))
                q_prev[0, 0] = 0
                q_prev[0, 1] = 1
                for j in range(3):
                    q_new[0, j] = j
                mask = np.ones(2, dtype=bool)

                def fake_pearson(prev, new_col, pearson=pearson):
                    return pearson[int(prev[0])][int(new_col[0])]

                def fake_mse(prev, new_col, mse=mse):
                    return mse[int(prev[0])][int(new_col[0])]

                with mock.patch("qbar.align.col_pearson", side_effect=fake_pearson), \
                        mock.patch("qbar.align._col_mse", side_effect=fake_mse):
                    perm, rs = qbar.match_next(q_prev, q_new, mask, "hungarian")
                self.assertEqual(perm[:2], expect)
                self.assertEqual(perm[2], 2)
                chosen = sum(pearson[i][expect[i]] for i in range(2))
                rival_cols = [1 - col for col in expect]
                rival = sum(pearson[i][rival_cols[i]] for i in range(2))
                self.assertGreater(chosen, rival)
                self.assertAlmostEqual(sum(rs[:-1]), chosen)


class CircularWongPaletteCliTests(unittest.TestCase):
    def _run(self, folder, extra):
        q_path = os.path.join(folder, "t.2.Q")
        np.savetxt(q_path, [[0.7, 0.3], [0.2, 0.8]], fmt="%.6f")
        ids = os.path.join(folder, "ids.txt")
        with open(ids, "w", encoding="utf-8") as handle:
            handle.write("a\nb\n")
        out = os.path.join(folder, "out")
        code = qbar.main([
            "--q", q_path,
            "--ids", ids,
            "--circular",
            "--vector", "svg",
            "--outdir", out,
        ] + extra)
        self.assertEqual(code, 0)
        with open(os.path.join(out, "circular.svg"), encoding="utf-8") as handle:
            return handle.read().lower()

    def test_default_circular_uses_wong_and_science_is_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            default_svg = self._run(folder, [])
        self.assertIn("#0072b2", default_svg)
        self.assertIn("#e69f00", default_svg)
        self.assertNotIn("#dc1f26", default_svg)
        with tempfile.TemporaryDirectory() as folder:
            science_svg = self._run(folder, ["--palette", "science"])
        self.assertIn("#dc1f26", science_svg)
        self.assertNotIn("#0072b2", science_svg)


if __name__ == "__main__":
    unittest.main()
