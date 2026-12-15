#!/usr/bin/env python3
"""Checks for qbar.chromopainter.

From the checkout:

    PYTHONPATH=src python -m unittest test_chromopainter.py

The checkout's ``qbar.py`` launcher would otherwise shadow the package, so
this file puts ``src`` first on ``sys.path``.

Set ``QBAR_TEST_INSTALLED=1`` to import the installed package instead. The
checkout directory is removed from ``sys.path`` first. Run the file as a
script from another directory:

    QBAR_TEST_INSTALLED=1 python /path/to/test_chromopainter.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("QBAR_TEST_INSTALLED") == "1":
    sys.path[:] = [
        entry for entry in sys.path
        if os.path.abspath(entry or os.getcwd()) != _HERE
    ]
else:
    sys.path.insert(0, os.path.join(_HERE, "src"))

from qbar.chromopainter import (  # noqa: E402
    load_chromopainter_matrix,
    load_chromopainter_set,
    load_donor_groups,
    write_chromopainter_donors,
)


def _write(folder, name, text):
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


class ChromoPainterTests(unittest.TestCase):
    def test_chunklengths_rows_sum_to_one(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "a.chunklengths.out", (
                "Recipient A B\n"
                "r1 1 3\n"
                "r2 1 1\n"
            ))
            table = load_chromopainter_matrix(path)
        self.assertEqual(table.recipient_ids, ["r1", "r2"])
        self.assertEqual(table.donor_names, ["A", "B"])
        self.assertIsNone(table.donor_map)
        self.assertEqual(table.matrix.dtype, np.float64)
        self.assertTrue(np.allclose(table.raw_row_sums, [4.0, 2.0]))
        self.assertTrue(np.allclose(table.matrix, [[0.25, 0.75], [0.5, 0.5]]))
        self.assertLess(np.max(np.abs(table.matrix.sum(axis=1) - 1.0)), 1e-12)

    def test_chunkcounts_and_comments(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "b.chunkcounts.out", (
                "# a comment\n"
                "\n"
                "recipient X Y\n"
                "p 2 2\n"
                "q 0 5\n"
            ))
            table = load_chromopainter_matrix(path)
        self.assertEqual(table.donor_names, ["X", "Y"])
        self.assertTrue(np.allclose(table.matrix[0], [0.5, 0.5]))
        self.assertTrue(np.allclose(table.matrix[1], [0.0, 1.0]))
        self.assertLess(np.max(np.abs(table.matrix.sum(axis=1) - 1.0)), 1e-12)

    def test_classic_cfactor_quoted_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "classic.chunkcounts.out", (
                "#Cfactor 0.873536222556156\n"
                '"","IND1","IND2"\n'
                '"r1",0,4\n'
                '"r2",2,2\n'
            ))
            bare = _write(folder, "bare.chunkcounts.out", (
                "#Cfactor 1\n"
                ",IND1,IND2\n"
                "r1,1,3\n"
            ))
            labeled = _write(folder, "labeled.chunkcounts.out", (
                "Recipient,IND1,IND2\n"
                "r1,1,1\n"
            ))
            quoted = load_chromopainter_matrix(path)
            unquoted = load_chromopainter_matrix(bare)
            recipient = load_chromopainter_matrix(labeled)
        self.assertEqual(quoted.recipient_ids, ["r1", "r2"])
        self.assertEqual(quoted.donor_names, ["IND1", "IND2"])
        self.assertTrue(np.allclose(quoted.raw_row_sums, [4.0, 4.0]))
        self.assertTrue(np.allclose(quoted.matrix, [[0.0, 1.0], [0.5, 0.5]]))
        self.assertLess(np.max(np.abs(quoted.matrix.sum(axis=1) - 1.0)), 1e-12)
        self.assertEqual(unquoted.donor_names, ["IND1", "IND2"])
        self.assertTrue(np.allclose(unquoted.matrix, [[0.25, 0.75]]))
        self.assertEqual(recipient.donor_names, ["IND1", "IND2"])
        self.assertTrue(np.allclose(recipient.matrix, [[0.5, 0.5]]))

    def test_csv_keeps_strict_checks_and_whitespace_comma_token(self):
        with tempfile.TemporaryDirectory() as folder:
            negative = _write(folder, "neg.chunkcounts.out", (
                "#Cfactor 1\n"
                '"","IND1"\n'
                '"r",-1\n'
            ))
            ragged = _write(folder, "ragged.chunkcounts.out", (
                '"","IND1","IND2"\n'
                '"r",1\n'
            ))
            dup_row = _write(folder, "dup.chunkcounts.out", (
                '"","IND1"\n'
                '"r",1\n'
                '"r",2\n'
            ))
            dup_col = _write(folder, "dupd.chunkcounts.out", (
                '"","IND1","IND1"\n'
                '"r",1,1\n'
            ))
            text = _write(folder, "text.chunkcounts.out", (
                '"","IND1"\n'
                '"r",abc\n'
            ))
            whitespace = _write(folder, "ws.chunklengths.out", (
                " Recipient,stillone A\n"
                "r 1 1\n"
            ))
            with self.assertRaises(SystemExit) as neg_caught:
                load_chromopainter_matrix(negative)
            with self.assertRaises(SystemExit) as ragged_caught:
                load_chromopainter_matrix(ragged)
            with self.assertRaises(SystemExit) as dup_row_caught:
                load_chromopainter_matrix(dup_row)
            with self.assertRaises(SystemExit) as dup_col_caught:
                load_chromopainter_matrix(dup_col)
            with self.assertRaises(SystemExit) as text_caught:
                load_chromopainter_matrix(text)
            kept = load_chromopainter_matrix(whitespace)
        self.assertIn("negative value", str(neg_caught.exception))
        self.assertIn("ragged row", str(ragged_caught.exception))
        self.assertIn("duplicate recipient", str(dup_row_caught.exception))
        self.assertIn("duplicate donor", str(dup_col_caught.exception))
        self.assertIn("not a finite number", str(text_caught.exception))
        self.assertEqual(kept.donor_names, ["Recipient,stillone", "A"])
        self.assertTrue(np.allclose(kept.matrix, [[0.5, 0.5]]))

    def test_empty_first_header_token(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "c.chunklengths.out", "\tA\tB\nr1\t1\t1\n")
            table = load_chromopainter_matrix(path)
        self.assertEqual(table.donor_names, ["A", "B"])
        self.assertEqual(table.recipient_ids, ["r1"])
        self.assertTrue(np.allclose(table.matrix, [[0.5, 0.5]]))

    def test_aggregate_dict_uses_first_seen_group_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "d.chunklengths.out", (
                "Recipient A B C\n"
                "r 2 3 5\n"
            ))
            table = load_chromopainter_matrix(path, donor_groups={"A": "G1", "B": "G1", "C": "G2"})
        self.assertEqual(table.donor_names, ["G1", "G2"])
        self.assertEqual(table.donor_map, [("A", "G1"), ("B", "G1"), ("C", "G2")])
        self.assertTrue(np.allclose(table.raw_row_sums, [10.0]))
        self.assertTrue(np.allclose(table.matrix, [[0.5, 0.5]]))

    def test_aggregate_from_tsv_and_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            matrix = _write(folder, "e.chunkcounts.out", "Recipient A B\nr 1 1\n")
            tsv = _write(folder, "donors.tsv", "donor_id\tpopulation\nA\tEast\nB\tWest\n")
            csv_path = _write(folder, "donors.csv", "id,pop\nA,East\nB,West\n")
            from_tsv = load_chromopainter_matrix(matrix, donor_groups=tsv)
            from_csv = load_chromopainter_matrix(matrix, donor_groups=csv_path)
            groups = load_donor_groups(tsv)
        self.assertEqual(groups, {"A": "East", "B": "West"})
        self.assertEqual(from_tsv.donor_names, ["East", "West"])
        self.assertEqual(from_csv.donor_names, ["East", "West"])
        self.assertTrue(np.allclose(from_tsv.matrix, [[0.5, 0.5]]))

    def test_headerless_and_explicit_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            headerless = _write(folder, "plain.tsv", "A\tG1\nB\tG2\n")
            chosen = _write(folder, "cols.csv", "sample,label,extra\nA,G1,x\nB,G2,y\n")
            self.assertEqual(load_donor_groups(headerless), {"A": "G1", "B": "G2"})
            self.assertEqual(
                load_donor_groups(chosen, donor_col="sample", group_col="label"),
                {"A": "G1", "B": "G2"},
            )

    def test_drop_self_zeros_matching_donor_before_norm(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "f.chunklengths.out", (
                "Recipient A B\n"
                "A 4 1\n"
                "B 1 1\n"
            ))
            table = load_chromopainter_matrix(path, drop_self=True)
        self.assertTrue(np.allclose(table.raw_row_sums, [1.0, 1.0]))
        self.assertTrue(np.allclose(table.matrix, [[0.0, 1.0], [1.0, 0.0]]))

    def test_set_one_file_and_two_files(self):
        with tempfile.TemporaryDirectory() as folder:
            one = _write(folder, "k2.chunkcounts.out", "Recipient A B\nr1 1 1\nr2 1 3\n")
            two = _write(folder, "k3.chunklengths.out", "Recipient A B C\nr1 1 1 2\nr2 1 0 1\n")
            single = load_chromopainter_set([one])
            both = load_chromopainter_set([two, one])
        self.assertEqual(single.recipient_ids, ["r1", "r2"])
        self.assertEqual(sorted(single.q_by_k), [2])
        self.assertEqual(sorted(both.q_by_k), [2, 3])
        self.assertEqual(both.donors_by_k[3], ["A", "B", "C"])
        self.assertEqual(both.recipient_ids, ["r1", "r2"])
        self.assertTrue(str(both.src_by_k[2]).endswith("k2.chunkcounts.out"))
        self.assertLess(np.max(np.abs(both.q_by_k[2].sum(axis=1) - 1.0)), 1e-12)

    def test_write_donors_is_one_based(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = write_chromopainter_donors(folder, {3: ["C", "A"], 2: ["B"]})
            with open(dest, encoding="utf-8") as handle:
                text = handle.read()
        self.assertEqual(text, "K\tdisplay_col\tdonor\n2\t1\tB\n3\t1\tC\n3\t2\tA\n")

    def test_negative_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "neg.chunklengths.out", "Recipient A\nr -1\n")
            with self.assertRaises(SystemExit) as caught:
                load_chromopainter_matrix(path)
        self.assertIn("negative value", str(caught.exception))

    def test_nan_and_inf_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            nan_path = _write(folder, "nan.chunkcounts.out", "Recipient A\nr nan\n")
            inf_path = _write(folder, "inf.chunkcounts.out", "Recipient A\nr inf\n")
            with self.assertRaises(SystemExit) as nan_caught:
                load_chromopainter_matrix(nan_path)
            with self.assertRaises(SystemExit) as inf_caught:
                load_chromopainter_matrix(inf_path)
        self.assertIn("not a finite number", str(nan_caught.exception))
        self.assertIn("not a finite number", str(inf_caught.exception))

    def test_zero_sum_row_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "zero.chunklengths.out", "Recipient A B\nr 0 0\n")
            with self.assertRaises(SystemExit) as caught:
                load_chromopainter_matrix(path)
        self.assertIn("zero-sum recipient: r", str(caught.exception))

    def test_drop_self_can_make_a_zero_sum_row(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "self.chunklengths.out", "Recipient A\nA 5\n")
            with self.assertRaises(SystemExit) as caught:
                load_chromopainter_matrix(path, drop_self=True)
        text = str(caught.exception)
        self.assertIn("zero-sum recipient: A", text)
        self.assertIn("--drop-self made 1 row(s) zero-sum", text)

    def test_ragged_row_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "ragged.chunkcounts.out", "Recipient A B\nr 1\n")
            with self.assertRaises(SystemExit) as caught:
                load_chromopainter_matrix(path)
        self.assertIn("ragged row", str(caught.exception))

    def test_duplicate_recipient_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "dup.chunklengths.out", "Recipient A\nr 1\nr 2\n")
            with self.assertRaises(SystemExit) as caught:
                load_chromopainter_matrix(path)
        self.assertIn("duplicate recipient", str(caught.exception))

    def test_duplicate_donor_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "dupd.chunklengths.out", "Recipient A A\nr 1 1\n")
            with self.assertRaises(SystemExit) as caught:
                load_chromopainter_matrix(path)
        self.assertIn("duplicate donor", str(caught.exception))

    def test_unmapped_donor_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "map.chunkcounts.out", "Recipient A B\nr 1 1\n")
            with self.assertRaises(SystemExit) as caught:
                load_chromopainter_matrix(path, donor_groups={"A": "G"})
        self.assertIn("unmapped donor: B", str(caught.exception))

    def test_duplicate_k_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            first = _write(folder, "one.chunkcounts.out", "Recipient A B\nr 1 1\n")
            second = _write(folder, "two.chunklengths.out", "Recipient C D\nr 1 1\n")
            with self.assertRaises(SystemExit) as caught:
                load_chromopainter_set([first, second])
        text = str(caught.exception)
        self.assertIn("donor-column count as K", text)
        self.assertIn("duplicate K 2", text)
        self.assertIn("one.chunkcounts.out", text)
        self.assertIn("two.chunklengths.out", text)

    def test_mismatched_recipients_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            first = _write(folder, "one.chunkcounts.out", "Recipient A\nr1 1\nr2 1\n")
            swapped = _write(folder, "two.chunklengths.out", "Recipient A B\nr2 1 1\nr1 1 1\n")
            with self.assertRaises(SystemExit) as caught:
                load_chromopainter_set([first, swapped])
        self.assertIn("recipient mismatch", str(caught.exception))

    def test_duplicate_donor_key_and_empty_group(self):
        with tempfile.TemporaryDirectory() as folder:
            dup = _write(folder, "dup.tsv", "donor\tgroup\nA\tG1\nA\tG2\n")
            empty = _write(folder, "empty.tsv", "donor\tgroup\nA\t\n")
            with self.assertRaises(SystemExit) as dup_caught:
                load_donor_groups(dup)
            with self.assertRaises(SystemExit) as empty_caught:
                load_donor_groups(empty)
        self.assertIn("duplicate donor key", str(dup_caught.exception))
        self.assertIn("empty group", str(empty_caught.exception))

    def test_existing_donor_tsv_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            write_chromopainter_donors(folder, {2: ["A"]})
            with self.assertRaises(SystemExit) as caught:
                write_chromopainter_donors(folder, {2: ["B"]})
            with open(os.path.join(folder, "chromopainter_donors.tsv"), encoding="utf-8") as handle:
                text = handle.read()
        self.assertIn("already exists", str(caught.exception))
        self.assertIn("2\t1\tA\n", text)


class ChromoPainterCliTests(unittest.TestCase):
    def test_cli_single_file_groups_drop_self_and_circular(self):
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            matrix = _write(folder, "paint.chunklengths.out", (
                "Recipient D1 D2 D3\n"
                "r1 2 0 1\n"
                "D1 3 1 1\n"
            ))
            groups = _write(folder, "donors.tsv", "donor\tgroup\nD1\tEast\nD2\tEast\nD3\tWest\n")
            out = os.path.join(folder, "out")
            code = qbar.main([
                "--q", matrix,
                "--q-format", "chromopainter",
                "--donor-groups", groups,
                "--drop-self",
                "--circular",
                "--vector", "off",
                "--outdir", out,
            ])
            self.assertEqual(code, 0)
            donors = os.path.join(out, "chromopainter_donors.tsv")
            with open(donors, encoding="utf-8") as handle:
                text = handle.read()
            self.assertEqual(text, "K\tdisplay_col\tdonor\n2\t1\tEast\n2\t2\tWest\n")
            self.assertTrue(os.path.isfile(os.path.join(out, "panel.png")))
            self.assertTrue(os.path.isfile(os.path.join(out, "circular.png")))
            self.assertFalse(os.path.exists(os.path.join(out, "circular.svg")))

    def test_cli_two_files_share_recipient_order(self):
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            first = _write(folder, "a.chunkcounts.out", "Recipient A B\nr1 1 1\nr2 1 3\n")
            second = _write(folder, "b.chunklengths.out", "Recipient A B C\nr1 1 1 2\nr2 1 0 1\n")
            out = os.path.join(folder, "out")
            code = qbar.main([
                "--q", first, second,
                "--q-format", "chromopainter",
                "--outdir", out,
            ])
            self.assertEqual(code, 0)
            with open(os.path.join(out, "chromopainter_donors.tsv"), encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("2\t1\tA\n", text)
            self.assertIn("3\t3\tC\n", text)
            self.assertTrue(os.path.isfile(os.path.join(out, "panel.png")))

    def test_cli_rejects_recipient_mismatch(self):
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            matrix = _write(folder, "paint.chunkcounts.out", "Recipient A\nr1 1\nr2 1\n")
            ids = _write(folder, "ids.txt", "r2\nr1\n")
            out = os.path.join(folder, "out")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", matrix, "--q-format", "chromopainter",
                    "--ids", ids, "--outdir", out,
                ])
        self.assertIn("do not match", str(caught.exception))
        self.assertFalse(os.path.isdir(out))

    def test_drop_self_zero_matches_names_an_example(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write(folder, "paint.chunklengths.out", "Recipient D1 D2\nr1 2 1\n")
            with self.assertRaises(SystemExit) as caught:
                load_chromopainter_matrix(path, drop_self=True)
        text = str(caught.exception)
        self.assertIn("matched 0 cells", text)
        self.assertIn("r1", text)
        self.assertIn("D1", text)
        self.assertIn("before --donor-groups", text)

    def test_cli_legend_follows_alignment_perm(self):
        import re
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            k2 = _write(folder, "k2.chunklengths.out", (
                "Recipient A B\n"
                "r1 9 1\n"
                "r2 8 2\n"
                "r3 2 8\n"
                "r4 1 9\n"
            ))
            k3 = _write(folder, "k3.chunklengths.out", (
                "Recipient C B A\n"
                "r1 1 1 9\n"
                "r2 1 2 8\n"
                "r3 1 8 2\n"
                "r4 1 9 1\n"
            ))
            out = os.path.join(folder, "out")
            code = qbar.main([
                "--q", k2, k3,
                "--q-format", "chromopainter",
                "--align-method", "greedy",
                "--circular", "--vector", "svg",
                "--outdir", out,
            ])
            self.assertEqual(code, 0)
            file_order = ["C", "B", "A"]
            perm_rows = []
            with open(os.path.join(out, "perm_K3.tsv"), encoding="utf-8") as handle:
                next(handle)
                for line in handle:
                    _c, raw, _hex, _owners = line.rstrip("\n").split("\t")
                    perm_rows.append(file_order[int(raw) - 1])
            with open(os.path.join(out, "chromopainter_donors.tsv"), encoding="utf-8") as handle:
                donor_text = handle.read()
            donor_rows = [
                line.split("\t")[2]
                for line in donor_text.splitlines()[1:]
                if line.startswith("3\t")
            ]
            with open(os.path.join(out, "circular.svg"), encoding="utf-8") as handle:
                svg = handle.read()
            legend = re.search(r'<g id="legend">.*?</g>', svg, re.S).group(0)
            labels = [
                item for item in re.findall(r"<text[^>]*>([^<]*)</text>", legend)
                if not item.startswith("K=")
            ]
            self.assertEqual(perm_rows, ["A", "B", "C"])
            self.assertEqual(donor_rows, ["A", "B", "C"])
            self.assertEqual(labels, ["A", "B", "C"])

    def test_cli_anchor_group_rotates_donor_names(self):
        import re
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            matrix = _write(folder, "paint.chunklengths.out", (
                "Recipient East Mid West\n"
                "e1 9 1 1\n"
                "w1 1 1 9\n"
            ))
            groups = _write(folder, "groups.tsv", "id\tgroup\ne1\tEast\nw1\tWest\n")
            out = os.path.join(folder, "out")
            code = qbar.main([
                "--q", matrix,
                "--q-format", "chromopainter",
                "--groups", groups,
                "--id-col", "id", "--group-col", "group",
                "--anchor-group", "West",
                "--circular", "--vector", "svg",
                "--outdir", out,
            ])
            self.assertEqual(code, 0)
            with open(os.path.join(out, "perm_K3.tsv"), encoding="utf-8") as handle:
                raws = [int(line.split("\t")[1]) for line in handle.read().splitlines()[1:]]
            self.assertEqual(raws, [3, 1, 2])
            with open(os.path.join(out, "chromopainter_donors.tsv"), encoding="utf-8") as handle:
                donors = [line.split("\t")[2] for line in handle.read().splitlines()[1:]]
            with open(os.path.join(out, "circular.svg"), encoding="utf-8") as handle:
                svg = handle.read()
            legend = re.search(r'<g id="legend">.*?</g>', svg, re.S).group(0)
            labels = [
                item for item in re.findall(r"<text[^>]*>([^<]*)</text>", legend)
                if not item.startswith("K=")
            ]
            self.assertEqual(donors, ["West", "East", "Mid"])
            self.assertEqual(labels, donors)

    def test_cli_nonconsecutive_donor_counts_name_no_align(self):
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            wide4 = _write(
                folder, "four.chunklengths.out",
                "Recipient A B C D\nr1 1 1 1 1\nr2 1 1 1 1\n",
            )
            wide8 = _write(
                folder, "eight.chunkcounts.out",
                "Recipient A B C D E F G H\nr1 1 1 1 1 1 1 1 1\nr2 1 1 1 1 1 1 1 1\n",
            )
            out = os.path.join(folder, "out")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", wide4, wide8,
                    "--q-format", "chromopainter",
                    "--outdir", out,
                ])
            text = str(caught.exception)
            self.assertIn("k, k+1", text)
            self.assertIn("--no-align", text)
            self.assertIn("4", text)
            self.assertIn("8", text)
            self.assertNotIn("Missing K=", text)
            self.assertFalse(os.path.isdir(out))
            plain = os.path.join(folder, "plain")
            code = qbar.main([
                "--q", wide4, wide8,
                "--q-format", "chromopainter",
                "--no-align",
                "--outdir", plain,
            ])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.isfile(os.path.join(plain, "panel.png")))

    def test_cli_width_reaches_circular_svg(self):
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            q2 = _write(folder, "t.2.Q", "0.9 0.1\n0.2 0.8\n0.8 0.2\n0.1 0.9\n")
            ids = _write(folder, "ids.txt", "s1\ns2\ns3\ns4\n")
            out = os.path.join(folder, "out")
            code = qbar.main([
                "--q", q2, "--ids", ids,
                "--circular", "--vector", "svg", "--width", "1800",
                "--outdir", out,
            ])
            self.assertEqual(code, 0)
            with open(os.path.join(out, "circular.svg"), encoding="utf-8") as handle:
                svg = handle.read()
            self.assertIn('width="1800"', svg)

    def test_cli_gap_without_circular_is_refused(self):
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            q2 = _write(folder, "t.2.Q", "0.9 0.1\n0.2 0.8\n")
            ids = _write(folder, "ids.txt", "s1\ns2\n")
            out = os.path.join(folder, "out")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", q2, "--ids", ids,
                    "--circular-gap", "-5",
                    "--outdir", out,
                ])
            self.assertIn("require --circular", str(caught.exception))
            self.assertFalse(os.path.isdir(out))
            ok = os.path.join(folder, "ok")
            code = qbar.main([
                "--q", q2, "--ids", ids,
                "--circular-gap", "1.5",
                "--circular-start-angle", "90",
                "--outdir", ok,
            ])
            self.assertEqual(code, 0)

    def test_cli_existing_circular_leaves_linkage_untouched(self):
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            q2 = _write(folder, "t.2.Q", "0.9 0.1\n0.8 0.2\n0.2 0.8\n0.1 0.9\n")
            q3 = _write(folder, "t.3.Q", (
                "0.7 0.2 0.1\n0.6 0.3 0.1\n0.1 0.2 0.7\n0.1 0.1 0.8\n"
            ))
            ids = _write(folder, "ids.txt", "s1\ns2\ns3\ns4\n")
            out = os.path.join(folder, "out")
            os.makedirs(out)
            linkage = os.path.join(out, "linkage_global.tsv")
            with open(linkage, "w", encoding="utf-8") as handle:
                handle.write("KEEP\n")
            png = os.path.join(out, "circular.png")
            with open(png, "wb") as handle:
                handle.write(b"OLD")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", q2, q3, "--ids", ids,
                    "--order-mode", "global-hclust",
                    "--circular", "--vector", "off",
                    "--outdir", out,
                ])
            self.assertIn("No file was written", str(caught.exception))
            self.assertIn("circular.png", str(caught.exception))
            with open(linkage, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "KEEP\n")
            with open(png, "rb") as handle:
                self.assertEqual(handle.read(), b"OLD")
            self.assertFalse(os.path.exists(os.path.join(out, "order.tsv")))

    def test_cli_pdf_ascii_checked_before_outdir(self):
        import qbar
        with tempfile.TemporaryDirectory() as folder:
            q2 = _write(folder, "t.2.Q", "0.9 0.1\n0.2 0.8\n")
            ids = _write(folder, "ids.txt", "s1\ns2\n")
            groups = _write(folder, "groups.tsv", "id\tgroup\ns1\tEast\ns2\t\u00d6st\n")
            out = os.path.join(folder, "out")
            os.makedirs(out)
            linkage = os.path.join(out, "linkage_global.tsv")
            with open(linkage, "w", encoding="utf-8") as handle:
                handle.write("KEEP\n")
            with self.assertRaises(SystemExit) as caught:
                qbar.main([
                    "--q", q2, "--ids", ids,
                    "--groups", groups, "--id-col", "id", "--group-col", "group",
                    "--circular", "--vector", "pdf",
                    "--outdir", out,
                ])
            self.assertIn("ASCII", str(caught.exception))
            with open(linkage, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "KEEP\n")
            self.assertFalse(os.path.exists(os.path.join(out, "circular.pdf")))
            self.assertFalse(os.path.exists(os.path.join(out, "order.tsv")))


if __name__ == "__main__":
    unittest.main()
