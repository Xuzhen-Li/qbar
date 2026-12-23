"""Wave R6-A: --use-auto-groups feeds auto labels into ordering.

From a checkout: python3 -m unittest test_mer_r6_autogroups.py
"""
import os
import sys
import tempfile
import unittest

import numpy as np

if os.environ.get("QBAR_TEST_INSTALLED") == "1":
    _checkout = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [
        entry for entry in sys.path
        if os.path.abspath(entry or os.getcwd()) != _checkout
    ]
    del _checkout

import qbar


_ROWS = [
    [0.90, 0.05, 0.05],
    [0.80, 0.12, 0.08],
    [0.05, 0.90, 0.05],
    [0.08, 0.82, 0.10],
    [0.05, 0.05, 0.90],
    [0.10, 0.08, 0.82],
]
_IDS = ["a", "b", "c", "d", "e", "f"]
_ORDER = [
    "--no-align",
    "--order-mode", "group-hclust",
    "--group-order", "hclust",
    "--within", "hclust",
    "--dendrogram", "top",
    "--vector", "svg",
]


def _write_case(tmp, rows, ids):
    rows = np.asarray(rows, dtype=float)
    qpath = os.path.join(tmp, "t.%d.Q" % rows.shape[1])
    with open(qpath, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(" ".join("%.6f" % float(value) for value in row) + "\n")
    idpath = os.path.join(tmp, "ids.txt")
    with open(idpath, "w", encoding="utf-8", newline="\n") as handle:
        for iid in ids:
            handle.write(iid + "\n")
    return ["--q", qpath, "--ids", idpath]


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _contiguous_blocks(iids, sets):
    key = {}
    for group in sets:
        for iid in group:
            key[iid] = group
    blocks = []
    for iid in iids:
        token = key[iid]
        if blocks and blocks[-1] == token:
            continue
        if token in blocks:
            raise AssertionError("group %s is not contiguous" % sorted(token))
        blocks.append(token)
    return blocks


def _order_table(path):
    iids = []
    members = {}
    for line in _read(path).splitlines():
        if not line or line.startswith("rank\t"):
            continue
        _rank, iid, group = line.split("\t")
        iids.append(iid)
        members.setdefault(group, set()).add(iid)
    return iids, frozenset(frozenset(names) for names in members.values())


def _same_outputs(left, right):
    names = ["order.tsv", "blocks.tsv", "linkage_between_groups.tsv", "linkage_index.tsv"]
    for name in names:
        left_path = os.path.join(left, name)
        right_path = os.path.join(right, name)
        if not os.path.isfile(left_path) or not os.path.isfile(right_path):
            raise AssertionError("missing %s" % name)
        if _read(left_path) != _read(right_path):
            raise AssertionError("%s differs" % name)
    left_groups = sorted(name for name in os.listdir(left) if name.startswith("linkage_group_"))
    right_groups = sorted(name for name in os.listdir(right) if name.startswith("linkage_group_"))
    if left_groups != right_groups:
        raise AssertionError("linkage_group files differ")
    for name in left_groups:
        if _read(os.path.join(left, name)) != _read(os.path.join(right, name)):
            raise AssertionError("%s differs" % name)
    svgs = sorted(name for name in os.listdir(left) if name.endswith(".svg"))
    right_svgs = sorted(name for name in os.listdir(right) if name.endswith(".svg"))
    if not svgs or svgs != right_svgs:
        raise AssertionError("svg set differs: %s vs %s" % (svgs, right_svgs))
    for name in svgs:
        if _read(os.path.join(left, name)) != _read(os.path.join(right, name)):
            raise AssertionError("%s differs" % name)


def _assert_between_tree(outdir):
    linkage = _read(os.path.join(outdir, "linkage_between_groups.tsv")).splitlines()
    if len(linkage) < 2:
        raise AssertionError("between-group linkage is empty")
    blocks = _read(os.path.join(outdir, "blocks.tsv")).splitlines()
    if len(blocks) < 3:
        raise AssertionError("expected at least two group blocks")
    svgs = [name for name in os.listdir(outdir) if name.endswith(".svg")]
    if not svgs:
        raise AssertionError("no svg")
    drawn = False
    for name in svgs:
        text = _read(os.path.join(outdir, name))
        if "max distance" in text and "<line " in text:
            drawn = True
    if not drawn:
        raise AssertionError("between-group dendrogram was not drawn")


class UseAutoGroupsTests(unittest.TestCase):
    def test_flag_defaults_off_and_help_names_the_ward_pairing(self):
        parser = qbar.build_parser()
        flag = None
        for action in parser._actions:
            if "--use-auto-groups" in action.option_strings:
                flag = action
        self.assertIsNotNone(flag)
        self.assertEqual(flag.default, False)
        self.assertTrue(all(ord(ch) < 128 for ch in (flag.help or "")))
        self.assertIn("ward", flag.help)
        self.assertIn("euclidean", flag.help)
        self.assertIn("use_auto_groups", qbar.api.run.__doc__)
        args = parser.parse_args(["--q", "x.Q", "--outdir", "o"])
        self.assertFalse(args.use_auto_groups)

    def test_default_keeps_known_order_and_does_not_draw_a_between_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = _write_case(tmp, _ROWS, _IDS) + _ORDER
            plain = os.path.join(tmp, "plain")
            auto = os.path.join(tmp, "auto")
            self.assertEqual(qbar.main(base + ["--outdir", plain]), 0)
            self.assertEqual(qbar.main(base + [
                "--auto-groups", "major",
                "--outdir", auto,
            ]), 0)
            self.assertEqual(
                _read(os.path.join(plain, "order.tsv")),
                _read(os.path.join(auto, "order.tsv")),
            )
            _iids, members = _order_table(os.path.join(auto, "order.tsv"))
            self.assertEqual(members, frozenset([frozenset(_IDS)]))
            self.assertTrue(os.path.isfile(os.path.join(auto, "groups_auto.tsv")))
            self.assertNotIn("max distance", _read(os.path.join(auto, "bar_K3.svg")))
            known = os.path.join(tmp, "known.tsv")
            with open(known, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("id\tgroup\n")
                for iid, group in zip(_IDS, ["A", "A", "B", "B", "C", "C"]):
                    handle.write("%s\t%s\n" % (iid, group))
            kept = os.path.join(tmp, "kept")
            self.assertEqual(qbar.main(base + [
                "--groups", known, "--id-col", "id", "--group-col", "group",
                "--auto-groups", "major",
                "--outdir", kept,
            ]), 0)
            text = _read(os.path.join(kept, "order.tsv"))
            self.assertIn("\tA\n", text)
            self.assertNotIn("\tC1\n", text)

    def test_use_auto_groups_requires_a_method_before_reading_q(self):
        with self.assertRaises(SystemExit) as caught:
            qbar.main([
                "--q", "missing-r6.Q",
                "--outdir", "missing-r6-out",
                "--use-auto-groups",
            ])
        self.assertIn("requires --auto-groups", str(caught.exception.code))
        self.assertNotIn("No such file", str(caught.exception.code))

    def test_use_auto_groups_rejects_an_explicit_groups_file(self):
        with self.assertRaises(SystemExit) as caught:
            qbar.main([
                "--q", "missing-r6.Q",
                "--groups", "missing-r6.tsv",
                "--auto-groups", "major",
                "--use-auto-groups",
                "--outdir", "missing-r6-out",
            ])
        self.assertIn("cannot be combined with --groups", str(caught.exception.code))
        self.assertNotIn("No such file", str(caught.exception.code))

    def test_keyword_turns_the_option_on_when_the_namespace_flag_is_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = _write_case(tmp, _ROWS, _IDS) + _ORDER + ["--auto-groups", "major"]
            via_flag = os.path.join(tmp, "flag")
            via_kw = os.path.join(tmp, "kw")
            self.assertEqual(qbar.main(cmd + ["--use-auto-groups", "--outdir", via_flag]), 0)
            args = qbar.build_parser().parse_args(cmd + ["--outdir", via_kw])
            self.assertFalse(args.use_auto_groups)
            qbar.api.run(args, cmd + ["--outdir", via_kw], use_auto_groups=True)
            _same_outputs(via_flag, via_kw)
            _assert_between_tree(via_kw)

    def test_single_command_matches_two_step_and_draws_the_between_tree(self):
        cases = [
            ("hclust-average",
             ["--auto-groups", "hclust", "--auto-g", "3"],
             ["--hclust-dist", "correlation", "--hclust-linkage", "average"]),
            ("hclust-average-olo",
             ["--auto-groups", "hclust", "--auto-g", "3"],
             ["--hclust-dist", "correlation", "--hclust-linkage", "average", "--hclust-olo"]),
            ("hclust-ward",
             ["--auto-groups", "hclust", "--auto-g", "3"],
             ["--hclust-dist", "euclidean", "--hclust-linkage", "ward"]),
            ("hclust-ward-olo",
             ["--auto-groups", "hclust", "--auto-g", "3"],
             ["--hclust-dist", "euclidean", "--hclust-linkage", "ward", "--hclust-olo"]),
            ("kmeans",
             ["--auto-groups", "kmeans", "--auto-g", "3", "--auto-seed", "0"],
             []),
            ("kmeans-olo",
             ["--auto-groups", "kmeans", "--auto-g", "3", "--auto-seed", "0"],
             ["--hclust-olo"]),
            ("major", ["--auto-groups", "major"], []),
            ("major-olo", ["--auto-groups", "major"], ["--hclust-olo"]),
        ]
        for name, auto, ordering in cases:
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as tmp:
                    base = _write_case(tmp, _ROWS, _IDS)
                    labels = os.path.join(tmp, "labels")
                    one = os.path.join(tmp, "one")
                    two = os.path.join(tmp, "two")
                    self.assertEqual(qbar.main(base + auto + ordering + ["--outdir", labels]), 0)
                    groups = os.path.join(labels, "groups_auto.tsv")
                    self.assertTrue(os.path.isfile(groups))
                    self.assertEqual(qbar.main(
                        base + _ORDER + auto + ordering + ["--use-auto-groups", "--outdir", one]
                    ), 0)
                    self.assertEqual(qbar.main(
                        base + _ORDER + ordering + [
                            "--groups", groups, "--id-col", "id", "--group-col", "group",
                            "--outdir", two,
                        ]
                    ), 0)
                    _same_outputs(one, two)
                    _assert_between_tree(one)

    def test_hclust_auto_groups_and_order_are_invariant_to_row_shuffles(self):
        # Three unequal clusters. A row shuffle must keep the same membership
        # and the same contiguous blocks. A dendrogram may be mirrored, so the
        # block sequence may be reversed. Leaf order inside a block can swap
        # when two leaves are tied, and that swap is not a second claim here.
        rows = [
            [0.90, 0.06, 0.04],
            [0.72, 0.20, 0.08],
            [0.55, 0.35, 0.10],
            [0.20, 0.70, 0.10],
            [0.12, 0.55, 0.33],
            [0.08, 0.40, 0.52],
            [0.04, 0.06, 0.90],
            [0.10, 0.18, 0.72],
            [0.18, 0.28, 0.54],
        ]
        ids = list("abcdefghi")
        specs = [
            ("average", ["--hclust-dist", "correlation", "--hclust-linkage", "average"]),
            ("average-olo", [
                "--hclust-dist", "correlation", "--hclust-linkage", "average", "--hclust-olo",
            ]),
            ("ward", ["--hclust-dist", "euclidean", "--hclust-linkage", "ward"]),
            ("ward-olo", [
                "--hclust-dist", "euclidean", "--hclust-linkage", "ward", "--hclust-olo",
            ]),
        ]
        for name, extra in specs:
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as tmp:
                    original = os.path.join(tmp, "original")
                    self.assertEqual(qbar.main(
                        _write_case(tmp, rows, ids) + _ORDER + [
                            "--auto-groups", "hclust", "--auto-g", "3",
                            "--use-auto-groups", "--outdir", original,
                        ] + extra
                    ), 0)
                    base_iids, base_sets = _order_table(os.path.join(original, "order.tsv"))
                    base_blocks = _contiguous_blocks(base_iids, base_sets)
                    self.assertEqual(len(base_sets), 3)
                    _assert_between_tree(original)
                    for seed in (20261218, 20261219):
                        rng = np.random.default_rng(seed)
                        perm = rng.permutation(len(rows))
                        source = os.path.join(tmp, "in%d" % seed)
                        os.makedirs(source)
                        shuffled = os.path.join(tmp, "s%d" % seed)
                        self.assertEqual(qbar.main(
                            _write_case(
                                source,
                                [rows[i] for i in perm],
                                [ids[i] for i in perm],
                            ) + _ORDER + [
                                "--auto-groups", "hclust", "--auto-g", "3",
                                "--use-auto-groups", "--outdir", shuffled,
                            ] + extra
                        ), 0)
                        got_iids, got_sets = _order_table(os.path.join(shuffled, "order.tsv"))
                        got_blocks = _contiguous_blocks(got_iids, got_sets)
                        self.assertEqual(got_sets, base_sets)
                        self.assertEqual(len(got_blocks), 3)
                        # Without optimal leaf ordering, SciPy can swap the
                        # children of a merge when the input row order changes.
                        # With --hclust-olo the block sequence is the reference
                        # or its mirror.
                        if "--hclust-olo" in extra:
                            self.assertIn(
                                got_blocks,
                                (base_blocks, list(reversed(base_blocks))),
                            )
                        _assert_between_tree(shuffled)


if __name__ == "__main__":
    unittest.main()
