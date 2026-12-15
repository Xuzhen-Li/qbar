"""Read ChromoPainter chunk-length and chunk-count tables.

A ``.chunklengths.out`` or ``.chunkcounts.out`` file is either
whitespace-separated or the classic fineSTRUCTURE comma-separated table.
Lines before the header that are empty, or whose first non-whitespace
character is ``#``, are comments. ``#Cfactor`` is one of those comments.
The header is one of:

- a whitespace row whose first token is ``Recipient`` (any case), followed
  by one donor name per remaining token; or
- a whitespace row that begins with whitespace. That leading cell is empty.
  Column 0 of each data row is the recipient id, and every remaining header
  token is a donor name. A leading space wins over the ``Recipient`` rule:
  the first token is then a donor name, even if that token is ``Recipient``; or
- a comma-separated row, read with ``csv.reader``, whose first cell is empty
  (``""`` or a leading comma) or ``Recipient``. fineSTRUCTURE writes this as
  ``"","IND1","IND2"``. Data rows of that file are read the same way.

A whitespace-led line stays on the whitespace parser even if a later cell
contains a comma. Donor names in a whitespace table cannot contain
whitespace, because that table is split on whitespace. Each data row is a
recipient id plus one finite, non-negative float per donor. After an optional self-copy is zeroed and donor columns are
optionally summed by group, each row is divided by its sum.

``load_donor_groups`` reads a TSV or CSV. A tab is the delimiter when the
file sample has at least as many tabs as commas; otherwise a comma is used.
A header is used when ``donor_col`` and ``group_col`` are both present, or,
when those arguments are omitted, when the header contains one of ``id``,
``donor``, ``donor_id`` and one of ``group``, ``pop``, ``population``. The
search order is ``donor``, ``donor_id``, ``id`` and ``group``, ``pop``,
``population``. Extra columns are ignored. A file whose every row has exactly
two cells, and whose first row is not one of those headers, is read as
headerless ``donor group`` pairs. Those two cells use the same tab-or-comma
delimiter. A space does not separate columns. A donor key that appears twice, or a group
name that is empty after stripping, raises ``SystemExit``.

This module uses the standard library and numpy only.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_DONOR_HEADERS = ("donor", "donor_id", "id")
_GROUP_HEADERS = ("group", "pop", "population")


@dataclass
class ChromoPainterTable:
    """One normalized ChromoPainter matrix.

    ``matrix`` is float64 with shape ``(n_recipients, k_donors)``. Each row
    sums to 1. ``donor_names`` are the original donor columns, or the group
    names after aggregation, in first-seen group order. ``raw_row_sums`` is
    the sum of each row after ``drop_self`` and after aggregation, before
    dividing. ``donor_map`` is ``None`` when columns are not aggregated.
    Otherwise it is ``(donor_name, group_name)`` in the original column order.
    """

    matrix: np.ndarray
    recipient_ids: list[str]
    donor_names: list[str]
    raw_row_sums: np.ndarray
    donor_map: list[tuple[str, str]] | None


@dataclass
class ChromoPainterSet:
    """Several matrices that share one recipient list.

    ``q_by_k[k]`` has ``k`` columns. ``k`` is the column count after
    aggregation. ``src_by_k[k]`` is the file that produced that matrix.
    ``donors_by_k[k]`` is that matrix's ``donor_names``.
    """

    q_by_k: dict[int, np.ndarray]
    src_by_k: dict[int, Path]
    recipient_ids: list[str]
    donors_by_k: dict[int, list[str]]


def _fail(message: str) -> None:
    raise SystemExit(message)


def _as_path(path) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _delimiter(sample: str) -> str:
    return "\t" if sample.count("\t") >= sample.count(",") else ","


def _header_name(fieldnames: list[str], wanted: str | None, aliases: tuple[str, ...], kind: str) -> str:
    fields = [(name or "").strip() for name in fieldnames]
    if wanted is not None:
        if wanted not in fields:
            _fail(
                "donor group file is missing %s column %r; columns are %s"
                % (kind, wanted, ", ".join(fields))
            )
        return wanted
    lowered = {name.lower(): name for name in fields}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    return ""


def load_donor_groups(path, *, donor_col=None, group_col=None) -> dict[str, str]:
    """Return donor name to donor group.

    ``donor_col`` and ``group_col`` select header cells. Omit both to use the
    standard names, or the two-column headerless fallback. Pass both, or
    neither. A missing file, a duplicate donor, or an empty group raises
    ``SystemExit``.
    """
    if (donor_col is None) != (group_col is None):
        _fail("donor_col and group_col must be given together")
    src = _as_path(path)
    if not src.is_file():
        _fail("donor group file not found: %s" % src)
    text = src.read_text(encoding="utf-8")
    if not text.strip():
        _fail("donor group file is empty: %s" % src)
    sample = text[:4096]
    reader = csv.reader(text.splitlines(), delimiter=_delimiter(sample))
    rows = []
    for row in reader:
        if not row or all(not cell.strip() for cell in row):
            continue
        rows.append([cell.strip() for cell in row])
    if not rows:
        _fail("donor group file is empty: %s" % src)
    first = rows[0]
    donor_name = ""
    group_name = ""
    body = rows
    if donor_col is not None:
        donor_name = _header_name(first, donor_col, (), "donor")
        group_name = _header_name(first, group_col, (), "group")
        body = rows[1:]
    else:
        donor_name = _header_name(first, None, _DONOR_HEADERS, "donor")
        group_name = _header_name(first, None, _GROUP_HEADERS, "group")
        if donor_name and group_name:
            body = rows[1:]
        elif len(first) == 2 and all(len(row) == 2 for row in rows):
            donor_name = ""
            group_name = ""
            body = rows
        else:
            _fail(
                "donor group file needs a donor column (%s) and a group column (%s), "
                "or exactly two headerless columns: %s"
                % (", ".join(_DONOR_HEADERS), ", ".join(_GROUP_HEADERS), src)
            )
    if not body:
        _fail("donor group file has no data rows: %s" % src)
    found: dict[str, str] = {}
    for row in body:
        if donor_name:
            try:
                donor = row[first.index(donor_name)]
                group = row[first.index(group_name)]
            except IndexError:
                _fail("donor group file has a short row in %s" % src)
        else:
            if len(row) != 2:
                _fail("donor group file has a row that is not two columns in %s" % src)
            donor, group = row
        if not donor:
            _fail("donor group file has an empty donor name in %s" % src)
        if not group:
            _fail("empty group name for donor %r in %s" % (donor, src))
        if donor in found:
            _fail("duplicate donor key %r in %s" % (donor, src))
        found[donor] = group
    return found


def _comment(line: str) -> bool:
    stripped = line.strip()
    return (not stripped) or stripped.startswith("#")


def _csv_cells(line: str) -> list[str]:
    return [cell.strip() for cell in next(csv.reader([line]))]


def _csv_header_donors(line: str) -> list[str] | None:
    """Donors from a comma-separated header, or None when this is not one.

    A whitespace-led line is not this format. The first cell must be empty
    or ``Recipient``. ``None`` means the caller should use the whitespace
    header rules instead.
    """
    if not line or line[:1].isspace() or "," not in line:
        return None
    cells = _csv_cells(line)
    if not cells:
        return None
    first = cells[0]
    if first != "" and first.lower() != "recipient":
        return None
    donors = cells[1:]
    if not donors or any(name == "" for name in donors):
        _fail("ChromoPainter header has no donor columns")
    return donors


def _header_donors(line: str) -> list[str]:
    if line[:1].isspace():
        donors = line.split()
        if not donors:
            _fail("ChromoPainter header has no donor columns")
        return donors
    parts = line.split()
    if parts and parts[0].lower() == "recipient":
        donors = parts[1:]
        if not donors:
            _fail("ChromoPainter header has no donor columns")
        return donors
    _fail(
        "ChromoPainter header must start with Recipient or with whitespace; got %r"
        % line.strip()
    )
    return []


def _floats(tokens: list[str], path: Path, line_no: int) -> list[float]:
    values = []
    for token in tokens:
        try:
            value = float(token)
        except ValueError:
            _fail("not a finite number %r in %s line %d" % (token, path, line_no))
        if not np.isfinite(value):
            _fail("not a finite number %r in %s line %d" % (token, path, line_no))
        if value < 0:
            _fail("negative value %r in %s line %d" % (token, path, line_no))
        values.append(value)
    return values


def _mapping(donor_groups, donors: list[str], donor_col, group_col) -> dict[str, str] | None:
    if donor_groups is None:
        return None
    if isinstance(donor_groups, dict):
        mapping = {}
        for key, value in donor_groups.items():
            donor = str(key).strip()
            group = str(value).strip() if value is not None else ""
            if not donor:
                _fail("donor group mapping has an empty donor name")
            if not group:
                _fail("empty group name for donor %r" % donor)
            if donor in mapping:
                _fail("duplicate donor key %r" % donor)
            mapping[donor] = group
    else:
        mapping = load_donor_groups(donor_groups, donor_col=donor_col, group_col=group_col)
    missing = [donor for donor in donors if donor not in mapping]
    if missing:
        _fail("unmapped donor: " + ", ".join(missing))
    return mapping


def _aggregate(matrix: np.ndarray, donors: list[str], mapping: dict[str, str] | None):
    if mapping is None:
        return matrix, list(donors), None
    names: list[str] = []
    seen = set()
    for donor in donors:
        group = mapping[donor]
        if group not in seen:
            seen.add(group)
            names.append(group)
    grouped = np.zeros((matrix.shape[0], len(names)), dtype=np.float64)
    index = {name: pos for pos, name in enumerate(names)}
    for column, donor in enumerate(donors):
        grouped[:, index[mapping[donor]]] += matrix[:, column]
    donor_map = [(donor, mapping[donor]) for donor in donors]
    return grouped, names, donor_map


def load_chromopainter_matrix(
    path, *, donor_groups=None, donor_col=None, group_col=None, drop_self=False,
) -> ChromoPainterTable:
    """Read one ChromoPainter table and row-normalize it.

    ``donor_groups`` is a ``dict`` of donor to group, or a path read by
    ``load_donor_groups``. ``donor_col`` and ``group_col`` are used only when
    ``donor_groups`` is a path. Every donor column must be in the mapping.
    Columns are summed by group in the order each group is first seen across
    the donor columns. ``drop_self=True`` sets ``matrix[i, j] = 0`` where
    ``recipient_ids[i] == donor_names[j]`` before that sum and the division.
    The comparison is the raw donor column name, before ``--donor-groups``.
    Zero matched cells raise ``SystemExit`` and show one recipient id and
    one donor name. A zero row sum raises ``SystemExit`` and names those
    recipients. When ``drop_self`` made some of those rows zero, the
    message counts them.
    """
    src = _as_path(path)
    if not src.is_file():
        _fail("ChromoPainter file not found: %s" % src)
    lines = src.read_text(encoding="utf-8").splitlines()
    start = 0
    while start < len(lines) and _comment(lines[start]):
        start += 1
    if start >= len(lines):
        _fail("empty ChromoPainter table: %s" % src)
    csv_donors = _csv_header_donors(lines[start])
    donors = list(csv_donors) if csv_donors is not None else _header_donors(lines[start])
    if len(donors) != len(set(donors)):
        repeated = [name for name in donors if donors.count(name) > 1]
        _fail("duplicate donor %r in %s" % (repeated[0], src))
    width = 1 + len(donors)
    recipients: list[str] = []
    seen = set()
    values: list[list[float]] = []
    for line_no, line in enumerate(lines[start + 1:], start=start + 2):
        if not line.strip():
            _fail("blank line after the header in %s line %d" % (src, line_no))
        parts = _csv_cells(line) if csv_donors is not None else line.split()
        if len(parts) != width:
            _fail(
                "ragged row in %s line %d: expected %d columns, got %d"
                % (src, line_no, width, len(parts))
            )
        recipient = parts[0]
        if recipient in seen:
            _fail("duplicate recipient %r in %s" % (recipient, src))
        seen.add(recipient)
        recipients.append(recipient)
        values.append(_floats(parts[1:], src, line_no))
    if not recipients:
        _fail("empty ChromoPainter table: %s" % src)
    matrix = np.asarray(values, dtype=np.float64)
    before_sum = matrix.sum(axis=1).copy()
    if drop_self:
        matched = 0
        for row, recipient in enumerate(recipients):
            for column, donor in enumerate(donors):
                if recipient == donor:
                    matrix[row, column] = 0.0
                    matched += 1
        if donors and matched == 0:
            _fail(
                "--drop-self matched 0 cells. It compares each recipient id "
                "to the raw donor column name before --donor-groups "
                "aggregation. Example recipient %r, example donor %r."
                % (recipients[0], donors[0])
            )
    mapping = _mapping(donor_groups, donors, donor_col, group_col)
    matrix, names, donor_map = _aggregate(matrix, donors, mapping)
    raw = matrix.sum(axis=1)
    zero_idx = [i for i, total in enumerate(raw) if total == 0.0]
    if zero_idx:
        listed = ", ".join(recipients[i] for i in zero_idx)
        if drop_self:
            caused = sum(1 for i in zero_idx if before_sum[i] > 0.0)
            _fail(
                "zero-sum recipient: %s. --drop-self made %d row(s) zero-sum."
                % (listed, caused)
            )
        _fail("zero-sum recipient: " + listed)
    matrix = matrix / raw[:, None]
    return ChromoPainterTable(
        matrix=matrix,
        recipient_ids=recipients,
        donor_names=names,
        raw_row_sums=raw,
        donor_map=donor_map,
    )


def load_chromopainter_set(
    paths, *, donor_groups=None, donor_col=None, group_col=None, drop_self=False,
) -> ChromoPainterSet:
    """Load one or more tables that share recipient ids and row order.

    ``K`` is the donor-column count of each normalized matrix. Two files
    with the same count, such as ``.chunklengths.out`` and
    ``.chunkcounts.out`` from one painting, raise ``SystemExit`` and name
    both paths. A recipient list that differs in names or in order raises
    ``SystemExit``.
    """
    items = list(paths)
    if not items:
        _fail("no ChromoPainter files")
    q_by_k: dict[int, np.ndarray] = {}
    src_by_k: dict[int, Path] = {}
    donors_by_k: dict[int, list[str]] = {}
    recipient_ids: list[str] | None = None
    for path in items:
        table = load_chromopainter_matrix(
            path,
            donor_groups=donor_groups,
            donor_col=donor_col,
            group_col=group_col,
            drop_self=drop_self,
        )
        if recipient_ids is None:
            recipient_ids = list(table.recipient_ids)
        elif table.recipient_ids != recipient_ids:
            _fail(
                "recipient mismatch in %s; expected %s; got %s"
                % (path, ", ".join(recipient_ids), ", ".join(table.recipient_ids))
            )
        k = int(table.matrix.shape[1])
        if k in q_by_k:
            _fail(
                "ChromoPainter uses the donor-column count as K, so two files "
                "with the same donor count collide (duplicate K %d): %s and %s"
                % (k, src_by_k[k], path)
            )
        q_by_k[k] = table.matrix
        src_by_k[k] = _as_path(path)
        donors_by_k[k] = list(table.donor_names)
    return ChromoPainterSet(
        q_by_k=q_by_k,
        src_by_k=src_by_k,
        recipient_ids=recipient_ids or [],
        donors_by_k=donors_by_k,
    )


def write_chromopainter_donors(outdir, donors_by_k) -> Path:
    """Write ``chromopainter_donors.tsv``.

    The header is ``K``, ``display_col``, ``donor``. ``display_col`` is
    1-based and follows ``donors_by_k[K]``. That list is the drawn column
    order after alignment, not the raw file order. ``K`` is written in
    ascending order. The output directory must already exist. An existing
    ``chromopainter_donors.tsv`` is left in place and raises ``SystemExit``.
    """
    folder = _as_path(outdir)
    if not folder.is_dir():
        _fail("output directory not found: %s" % folder)
    dest = folder / "chromopainter_donors.tsv"
    if dest.exists():
        _fail("chromopainter_donors.tsv already exists: %s" % dest)
    lines = ["K\tdisplay_col\tdonor"]
    for k in sorted(donors_by_k):
        for column, donor in enumerate(donors_by_k[k], start=1):
            text = str(donor)
            if "\t" in text or "\n" in text or "\r" in text:
                _fail("donor name contains a tab or newline: %r" % text)
            lines.append("%s\t%d\t%s" % (k, column, text))
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest
