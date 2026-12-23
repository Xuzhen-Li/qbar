"""Programmatic entry point.

``run`` accepts the namespace from ``build_parser``. K is the column
count. Permutations are 0-based in the returned arrays and 1-based in
the TSV files.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, is_dataclass

import numpy as np

from .align import _refuse_clumpp_ladder, align_qs
from .exports import check_export_labels, parse_export, write_exports
from .bootstrap import bootstrap_support, write_match_support
from .permtest import permutation_columns
from .io import (
    check_shapes,
    collect_q,
    k_of,
    load_groups,
    load_ids,
    load_q_set,
    parse_colors,
    read_q,
)
from .logs import (
    check_logs_map,
    collect_logs,
    parse_admixture_log,
    write_cv_loglik_tsv,
)
from .autogroups import (
    auto_groups,
    check_auto_g_against_n,
    read_plink19_eigenvec,
    validate_auto_flags,
    write_groups_auto_summary,
    write_groups_auto_tsv,
)
from .flow import check_consecutive_k, cluster_flow, write_cluster_flow_tsv
from .lowconf import append_low_confidence_rows, read_low_confidence_table
from .messages import text as _msg
from .modes import assemble_replicates, require_replicate_flags, write_replicate_outputs
from .selectk import select_k_table, write_select_k_tsv, write_select_k_txt
from .order import (
    WITHIN,
    apply_order_mode,
    check_hclust_opts,
    place_layers_on_order,
    validate_order_flags,
    write_linkage_index,
    write_linkage_tsv,
)
from .parentshare import (
    check_parent_alpha,
    parent_interval_rows,
    write_parent_share_ci,
)
from .report import (
    column_label, refresh_swapped_scores, write_align_compare, write_align_report,
    write_tables,
)


def column_owners(q, iids, groups, rank):
    k = q.shape[1]
    owners = [[] for _ in range(k)]
    names = sorted(set(groups), key=lambda g: (rank.get(g, 10**6), g))
    qmax = q.max(axis=1)
    for g in names:
        ii = [i for i, x in enumerate(groups) if x == g]
        if not ii:
            continue
        j = ii[int(np.argmax(qmax[ii]))]
        c = int(np.argmax(q[j]))
        owners[c].append((g, iids[j], float(q[j, c])))
    return owners


def legend_lines(q, groups, owners, hexes, names=None):
    rows = []
    for c, hx in enumerate(hexes):
        title = "C%d" % (c + 1)
        if names is not None and c < len(names) and str(names[c]) != title:
            title = str(names[c])
        rows.append((hx, "%s %s" % (title, column_label(owners[c], q, groups, c))))
    return rows


def parse_within(items, *, language="en"):
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(_msg("within_group_syntax", language, item=item))
        name, mode = item.split("=", 1)
        mode = mode.strip()
        if mode not in WITHIN:
            raise SystemExit(_msg("within_mode", language, modes=", ".join(WITHIN), mode=mode))
        out[name.strip()] = mode
    return out


@dataclass
class RunResult:
    """Values this run already computed.

    K is the column count. ``permutations[K]`` is the 0-based raw-column
    order: position i holds the raw column drawn as aligned column i.
    The same order is written 1-based in ``perm_K{K}.tsv``. ``colours[K]``
    lists the hex colours in that aligned order. ``paths`` lists files
    written, in write order.
    """

    aligned: dict[int, np.ndarray]
    permutations: dict[int, list[int]]
    order: list[int]
    spans: list[dict[str, object]]
    colours: dict[int, list[str]]
    paths: list[str]


def _json_ready(value):
    """Return a JSON value. Namespace and dataclass keys are sorted."""
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, argparse.Namespace):
        return {key: _json_ready(item) for key, item in sorted(vars(value).items())}
    if is_dataclass(value) and not isinstance(value, type):
        raw = asdict(value)
        return {key: _json_ready(raw[key]) for key in sorted(raw)}
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    raise TypeError("run.json cannot store %s" % type(value).__name__)


def write_run_json(path, payload):
    """Write ``payload`` as UTF-8 JSON, indent 2, with a trailing newline.

    Keys stay in the given order. ``sort_keys`` is not used. Namespace
    and dataclass values are stored as objects.
    """
    data = _json_ready(payload)
    text = json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False, allow_nan=False)
    if not text.endswith("\n"):
        text += "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _git_stdout(root, cmd, env):
    try:
        proc = subprocess.run(
            cmd,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        return proc.stdout.decode("ascii")
    except UnicodeError:
        return None


def _git_commit():
    """HEAD if this file is tracked in the checkout that contains it.

    Otherwise ``unknown``. The hash is the stdout of ``git rev-parse HEAD``
    and is kept only when it is 40 hex characters.
    """
    code_path = os.path.realpath(__file__)
    directory = os.path.dirname(code_path)
    root = None
    while True:
        if os.path.exists(os.path.join(directory, ".git")):
            root = directory
            break
        parent = os.path.dirname(directory)
        if parent == directory:
            return "unknown"
        directory = parent
    rel = os.path.relpath(code_path, root)
    if rel == ".." or rel.startswith(".." + os.sep):
        return "unknown"
    env = os.environ.copy()
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_NAMESPACE",
    ):
        env.pop(key, None)
    env["GIT_TERMINAL_PROMPT"] = "0"
    if _git_stdout(root, ["git", "ls-files", "--error-unmatch", "--", rel], env) is None:
        return "unknown"
    text = _git_stdout(root, ["git", "rev-parse", "HEAD"], env)
    if text is None:
        return "unknown"
    commit = text.strip()
    if len(commit) == 40 and all(ch in "0123456789abcdef" for ch in commit):
        return commit
    return "unknown"


def _file_record(path):
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return {"path": path if isinstance(path, str) else os.fspath(path), "sha256": digest.hexdigest(), "nbytes": size}


def _input_records(q_paths, args, extra_paths=None):
    paths = list(q_paths)
    for path in (
        args.fam, args.ids, args.ind, args.groups, args.order_file, args.color_file,
        getattr(args, "pca", None),
    ):
        if path:
            paths.append(path)
    if extra_paths:
        for path in extra_paths:
            if path:
                paths.append(path)
    return [_file_record(path) for path in paths]


def _resolved_options(args):
    ready = {}
    for key in sorted(vars(args)):
        ready[key] = _json_ready(getattr(args, key))
    return ready


def _qbar_version():
    module = sys.modules.get("qbar")
    version = getattr(module, "__version__", None) if module is not None else None
    if isinstance(version, str):
        return version
    from . import __version__
    return __version__


def _dependency_versions():
    import PIL
    import scipy
    return {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pillow": PIL.__version__,
        "python": platform.python_version(),
    }


def _provenance_payload(args, argv, q_paths, started, extra_paths=None):
    versions = _dependency_versions()
    if argv is None:
        used = list(sys.argv[1:])
    else:
        used = list(argv)
    return {
        "qbar_version": _qbar_version(),
        "git_commit": _git_commit(),
        "argv": [str(item) for item in used],
        "resolved_options": _resolved_options(args),
        "inputs": _input_records(q_paths, args, extra_paths),
        "numpy": versions["numpy"],
        "scipy": versions["scipy"],
        "pillow": versions["pillow"],
        "python": versions["python"],
        "started": started,
        "platform": platform.platform(),
    }


def _bootstrap_request(args, language):
    """Return ``(n_boot, seed)``. Seed is checked only when ``n_boot`` > 0."""
    n_boot = getattr(args, "bootstrap", 0)
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or int(n_boot) < 0:
        raise SystemExit(_msg("bootstrap_negative", language, n=n_boot))
    n_boot = int(n_boot)
    if n_boot == 0:
        return 0, 0
    seed = getattr(args, "bootstrap_seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise SystemExit(_msg("bootstrap_seed_negative", language, seed=seed))
    return n_boot, int(seed)


def _perm_request(args, language):
    """Return ``(n_perm, seed, null)``. Seed and null are checked only when ``n_perm`` > 0."""
    n_perm = getattr(args, "perm", 0)
    if isinstance(n_perm, bool) or not isinstance(n_perm, (int, np.integer)) or int(n_perm) < 0:
        raise SystemExit(_msg("perm_negative", language, n=n_perm))
    n_perm = int(n_perm)
    if n_perm == 0:
        return 0, 0, None
    seed = getattr(args, "perm_seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise SystemExit(_msg("perm_seed_negative", language, seed=seed))
    null = getattr(args, "perm_null", None)
    if null is None:
        raise SystemExit(_msg("perm_null_required", language))
    if null not in ("rows", "column"):
        raise SystemExit(_msg("perm_null_choice", language, null=null))
    return n_perm, int(seed), null


def _parent_request(args, language, n_boot, n_perm):
    """Return ``(parent_ci, parent_test, alpha)``.

    Alpha is checked even when both flags are off. The default 0.05
    passes. ``--parent-ci`` requires ``n_boot`` > 0. ``--parent-test``
    requires ``n_perm`` > 0. A missing ``--perm-null`` is still reported
    by ``_perm_request`` before this function runs.
    """
    parent_ci = bool(getattr(args, "parent_ci", False))
    parent_test = bool(getattr(args, "parent_test", False))
    alpha = check_parent_alpha(getattr(args, "parent_alpha", 0.05), language)
    if parent_ci and n_boot <= 0:
        raise SystemExit(_msg("parent_ci_needs_bootstrap", language))
    if parent_test and n_perm <= 0:
        raise SystemExit(_msg("parent_test_needs_perm", language))
    return parent_ci, parent_test, alpha


def _na_support_rows(perm, meta, method):
    """ST1 columns when bootstrap did not run. Counts and the bootstrap seed are NA."""
    rows = []
    for k_to in sorted(meta):
        for index, raw in enumerate(perm[k_to]):
            rows.append({
                "K_to": int(k_to),
                "aligned_column": "C%d" % (index + 1),
                "raw_column": int(raw) + 1,
                "n_boot": "NA",
                "n_same": "NA",
                "support": "NA",
                "seed": "NA",
                "method": method,
                "n_empty_mask": "NA",
            })
    return rows


def _attach_permutation(rows, aligned, q_by_k, meta, method, n_perm, seed, null, *,
                        groups, align_mode, align_groups, qmax, jaccard_set, jaccard_cut,
                        language):
    """Append permutation fields. One K step is rerun, not the whole chain."""
    stats = []
    for k_to in sorted(meta):
        # q_prev is the aligned matrix from the full-data run, anchor included.
        stats.extend(permutation_columns(
            aligned[k_to - 1],
            q_by_k[k_to],
            method,
            n_perm,
            seed,
            null,
            groups=groups,
            align_mode=align_mode,
            align_groups=align_groups,
            qmax=qmax,
            jaccard_set=jaccard_set,
            jaccard_cut=jaccard_cut,
            language=language,
        ))
    if len(stats) != len(rows):
        raise SystemExit(_msg("perm_internal", language))
    for row, item in zip(rows, stats):
        row.update(item)


def _chromopainter_files(items, language):
    """Expand ChromoPainter paths. A directory is refused."""
    import glob
    files = []
    for item in items:
        if os.path.isdir(item):
            raise SystemExit(_msg("chromopainter_directory", language, path=item))
        hits = sorted(glob.glob(item))
        if not hits:
            if any(ch in item for ch in "*?["):
                raise SystemExit(_msg("chromopainter_no_match", language, item=item))
            hits = [item]
        files.extend(hits)
    uniq = []
    seen = set()
    for path in files:
        if path not in seen:
            seen.add(path)
            uniq.append(path)
    if not uniq:
        raise SystemExit(_msg("chromopainter_no_files", language))
    return uniq


def _id_mismatch_detail(got, expected):
    if len(got) != len(expected):
        return "length %d vs %d" % (len(got), len(expected))
    for index, pair in enumerate(zip(got, expected)):
        if pair[0] != pair[1]:
            return "row %d is %s, recipient is %s" % (index + 1, pair[0], pair[1])
    return "length %d" % len(got)


def _circular_number_set(value, default):
    """True when a circular number was set to something other than its default."""
    if value is None:
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return True
    if not np.isfinite(number):
        return True
    return abs(number - float(default)) > 1e-9


def _circular_color_choice_explicit(args, argv):
    """True when the circular figure should use the bar colours.

    ``main`` sets ``args._circular_colors_explicit`` from the command
    line and the config file, so ``--palette science`` is explicit and
    a config ``palette: science`` is explicit. A direct ``run`` call
    falls back to ``argv`` and to a palette other than the default.
    """
    marked = getattr(args, "_circular_colors_explicit", None)
    if marked is not None:
        return bool(marked)
    tokens = list(sys.argv[1:] if argv is None else argv)
    for token in tokens:
        if token == "--":
            break
        if token in ("--palette", "--color", "--color-file"):
            return True
        if token.startswith(("--palette=", "--color=", "--color-file=")):
            return True
    if getattr(args, "palette", "science") not in (None, "science"):
        return True
    if getattr(args, "color", None) or getattr(args, "color_file", None):
        return True
    if getattr(args, "state", None):
        return True
    return False


def _circular_outputs(outdir, vector_mode):
    """Files ``write_circular_files`` would create for this vector mode."""
    planned = [os.path.join(outdir, "circular.png")]
    if vector_mode in ("svg", "both"):
        planned.append(os.path.join(outdir, "circular.svg"))
    if vector_mode in ("pdf", "both"):
        planned.append(os.path.join(outdir, "circular.pdf"))
    return planned


def _pdf_label_ascii(text):
    for ch in str(text):
        code = ord(ch)
        if code < 32 or code > 126:
            return False
    return True


def _apply_donor_perm(donors_by_k, perm):
    """Reorder donor names into the column order ``perm`` draws."""
    for k in sorted(perm):
        order = [int(i) for i in perm[k]]
        names = donors_by_k[k]
        donors_by_k[k] = [names[i] for i in order]


def run(
    args: argparse.Namespace,
    argv: list[str] | None = None,
    *,
    use_auto_groups: bool = False,
) -> RunResult:
    """Run one plot from a parsed command line.

    ``args`` is the ``argparse.Namespace`` from ``build_parser``.
    Attribute names are that parser's option dests. A mapping is not
    accepted.

    K is the column count. Permutations are 0-based in ``permutations``
    and 1-based in the ``perm_K`` TSV files.

    ``argv`` is what ``args.txt`` records. ``None`` uses ``sys.argv``,
    the same choice ``main`` makes when it is called without argv.
    A list is written as the word ``qbar`` followed by that list.
    When ``args.provenance`` is true, ``run.json`` is written after
    ``args.txt``. Its ``argv`` is the list passed in, or ``sys.argv[1:]``
    when ``argv`` is ``None``.

    ``args.q_format`` selects the matrix layout: ``admixture``, ``meanq``,
    ``qopt``, or ``chromopainter``. The first three keep the previous
    readers and the previous duplicate-K error. ``chromopainter`` reads
    chunk-length or chunk-count tables. With no fam, ids, or ind file,
    the recipient ids are the sample ids. ``args.ind`` is an optional
    EIGENSTRAT .ind path. At most one of fam, ids, and ind is set.
    ``args.language`` is ``en`` or ``zh``.
    Help, errors, and warnings use ``en`` unless it is ``zh``.

    When ``args.logs`` is set, ADMIXTURE stdout is parsed and
    ``cv_loglik.tsv``, ``cv_loglik.png``, and ``cv_loglik.pdf`` are written.
    When it is omitted, those files are not written. ``args.logs_map``
    checks log and Q pairs and does not add a column.

    When ``args.select_k`` is set, the CV and log-likelihood rows are
    summarised into ``select_k.tsv``, ``select_k.txt``, ``select_k.png``,
    and ``select_k.pdf``. The flag requires ``args.logs``. When it is
    omitted, those files are not written. The barplot K list is the Q
    files and does not change because of this report.

    When ``args.replicates`` is set, several Q files may share one K.
    They are grouped into modes, and the major-mode mean is what the
    existing alignment sees. ``args.mode_sim_cut`` is required in that
    case and has no default. When every K has one file, no
    ``replicates_`` file is written and the matrices passed onward are
    the loaded ones. Without ``args.replicates``, two files at one K
    still raise the duplicate-K error.

    When ``args.align_compare`` is set and there is at least one alignment
    step, ``align_compare.tsv`` and ``align_compare.txt`` are written.
    The chosen alignment is unchanged. The text does not declare a better method.

    When ``args.bootstrap`` is greater than 0 and this run aligned at least
    one K to K+1 step, individuals are resampled and ``match_support.tsv``
    is written. The default 0 writes no file and does not draw a seed.
    ``args.bootstrap_seed`` is used only when the count is greater than 0.
    The matrices are the ones alignment used. With ``args.replicates``,
    that is one matrix per K: the major-mode mean when that K had two or
    more files, otherwise the loaded matrix.

    When ``args.perm`` is greater than 0 and this run aligned at least one
    K to K+1 step, ``match_support.tsv`` also carries ``n_perm``,
    ``n_extreme``, ``p``, ``null``, and ``zero_column``. ``args.perm_null``
    is required then and is ``rows`` or ``column``. The default 0 adds no
    columns and does not draw a seed. If bootstrap is 0, the bootstrap
    columns ``n_boot``, ``n_same``, ``support``, ``seed``, and
    ``n_empty_mask`` are NA. ``rows`` shuffles the K+1 matrix and reruns
    that one match. ``column`` shuffles the matched new column and
    recomputes its similarity. The null name is written on every row.

    When ``args.parent_ci`` is set, ``parent_share_ci.tsv`` carries a
    percentile interval for the largest parent share of each new column.
    The default is off. The flag requires ``args.bootstrap`` greater
    than 0. The interval uses the row-index vectors that bootstrap
    already drew. It does not draw another set and does not align
    again. ``args.parent_alpha`` defaults to 0.05 and must lie strictly
    between 0 and 1.

    When ``args.parent_test`` is set, the same file carries
    ``p_one_parent``. The default is off. The flag requires
    ``args.perm`` greater than 0 and uses ``args.perm`` and
    ``args.perm_seed``. ``args.perm_null`` is still required whenever
    ``args.perm`` is greater than 0, because that rule belongs to the
    match permutation. The parent test does not use the null. Columns
    for a flag that is off are NA. Either flag writes the file when
    this run aligned at least one K to K+1 step. Both off writes no
    ``parent_share_ci.tsv``. ``match_support.tsv`` is unchanged by
    these flags except through the bootstrap or permutation they require.

    When ``args.low_confidence_table`` is set and this run writes
    ``align_report.txt``, rows for ``args.align_method`` are copied onto
    the end of that file. The table does not change the low-confidence
    cut. If the method has no rows, a warning is written and the file
    is left as the report alone. If the table is set and no alignment
    report is written, a warning says the table is unused. The default
    is omitted, which does not read a table and does not add a warning.

    When ``args.cluster_flow`` is ``sankey``, the run writes
    ``cluster_flow.tsv``, ``cluster_flow.png``, and ``cluster_flow.pdf``.
    The default ``none`` writes none of them. ``args.flow_weight`` is
    ``share`` or ``jaccard`` and defaults to ``share``. Setting it to
    something other than ``share`` while ``cluster_flow`` is ``none`` is
    an error. ``share`` is ``parent_shares`` of each destination column
    on the alignment mask. ``jaccard`` is the member-set Jaccard, using
    ``args.jaccard_set`` and ``args.jaccard_cut``. The figure axis title
    is ``membership weight``. ``low_confidence`` on an edge is the
    destination column's flag from the alignment report when that report
    is written, and NA otherwise. ``--no-align`` with ``sankey`` is an
    error. A gap in K is reported first. When ``args.html`` is also set,
    the run writes ``cluster_flow.html`` beside those three files.
    Either flag alone does not write that file.

    When ``args.auto_groups`` is ``none`` (the default), the run writes no
    ``groups_auto.tsv`` and no ``groups_auto_summary.txt``. ``major``,
    ``threshold``, ``hclust``, and ``kmeans`` write both. Those groups do
    not replace ``args.groups`` in the figure order unless
    ``use_auto_groups`` is true or ``args.use_auto_groups`` is true.
    Either one being true turns the option on. The run still writes
    ``groups_auto.tsv``, then uses those labels as the sample groups for
    ordering, the dendrogram, the plot, and the summary. It is an error
    when ``--auto-groups`` is ``none``, and an error together with
    ``--groups``. Off, auto labels stay in the file and do not replace
    ``args.groups``. ``hclust`` follows ``--hclust-dist`` and
    ``--hclust-linkage``; ward needs euclidean. ``--auto-k`` selects
    the aligned matrix and defaults to the largest K. ``threshold`` uses
    ``--admix-cut``, which must be above 0 and at most 1 (default 0.5).
    A row is admixed only when its maximum is below the cut. ``hclust``
    and ``kmeans`` require ``--auto-g``. ``kmeans`` keeps the lowest
    within-cluster sum of squares among 10 restarts from one Generator
    seeded by ``--auto-seed`` (default 0). ``--pca`` with a required
    ``--pca-n`` is a PLINK 1.9 eigenvec (no header; FID, IID, then scores)
    and is accepted only by ``hclust`` and ``kmeans``. A non-default auto
    flag while ``--auto-groups`` is ``none`` is an error. ``hclust`` on
    every row uses the same byte cap as an all-rows tree: 4294967296 when
    ``--hclust-max-bytes`` is omitted.

    ``--order-mode within`` (the default) orders inside groups and writes no
    linkage file. ``global-hclust`` clusters every row at ``--hclust-k`` and
    writes ``linkage_global.tsv`` when that order is one tree.
    ``group-hclust`` keeps each group contiguous. ``--group-order hclust``
    orders groups by the mean Q row and writes ``linkage_between_groups.tsv``.
    ``--within hclust`` in that mode also writes ``linkage_group_<n>.tsv`` for
    each group of at least two rows, with ``n`` the 1-based input index.
    Either of those group files causes ``linkage_index.tsv`` to be written.
    ``--dendrogram top`` draws the tree above the bars and may make those
    figures taller. The default ``none`` does not. When ``--hclust-max-bytes``
    is omitted, the all-rows vector and the between-group vector refuse above
    4294967296 bytes before the distance vector is built. Within-group trees
    stay uncapped unless a byte value is set. ``0`` means no cap. A refusal
    writes no output file.

    ``args.palette`` chooses bar colours. A circular figure uses the Wong
    palette from ``circular_palette`` when ``--circular`` is set and the
    run did not pass ``--palette``, ``--color``, ``--color-file``, a
    config value for one of those, or ``--state``. An explicit palette
    or colour choice, including ``--palette science``, is shared with
    the bars. The default ``science`` is eight
    hex values sampled from Fig. 1D of Dong et al. 2023, Science 379:892,
    DOI 10.1126/science.add8655, then classic colours that are not already
    used, then ``hsv_hex``. ``classic`` is the previous 20 colours and
    restores the previous bar colours. ``tab10``, ``set1``, ``dark2``, and
    ``paired`` follow the same continuation. ``args.color_lock`` defaults
    to ``off``. ``on`` keeps the colour column c got at the lowest K,
    unless ``--color`` sets that column. ``args.greyscale_preview`` defaults
    to off and writes ``panel_grey.png``. ``args.vector`` defaults to
    ``off``. ``pdf`` writes the bar PDFs as vectors, ``svg`` also writes
    SVG and keeps those PDFs raster, and ``both`` writes both. PNG stays
    raster. A vector file above 200000 bar rectangles writes no output file.
    ``args.html`` defaults to off. When set, the run also writes
    ``panel.html``, including when there is only one K. The page embeds
    the ordered samples and draws them on a canvas. With ``--replicates``,
    each K row is labeled with the base name of the major-mode reference,
    or with the base name of the single Q file when that K has one file.
    The label has no directory. Otherwise the run label is empty.
    ``args.editor`` defaults to off. When set, the run also writes
    ``editor.html`` and ``state.json``. The page reuses the panel drawing
    code. ``args.state`` replays a state file after alignment: sample order,
    group order, per-K column swaps, names, and colours. It is an error
    together with ``--order-file``, ``--color``, or ``--color-file``
    when those flags were passed on the command line. The same three keys
    from a config file are cleared by ``main`` before ``run`` and are
    not an error.
    A K list or align method in the state that differs from the command
    is an error that names both values. Inputs in the state are base names
    and SHA256 only. Where a state swap moves columns of a K, the alignment
    scores for that step are computed again on the displayed columns, and a
    dendrogram built from that K is built again on the displayed matrix.
    A K that was not swapped keeps the scores and the tree from the alignment.

    ``args.sites`` is omitted by default. When it is set, the run writes
    ``map_pies.png`` and ``map_pies.tsv`` for the aligned matrix at
    ``--sort-k``, or the largest K when ``--sort-k`` is omitted. Column
    order and colours match the bar at that K, including ``--palette``,
    ``--color``, ``--color-file``, and colours from ``--state``. Mean Q
    is the arithmetic mean of every sample whose group equals the site
    group. The alignment mask does not remove rows from the bar, and it
    does not remove them from this mean. ``--basemap-image`` and
    ``--basemap-bbox`` are omitted together. The image is stretched to
    that box. A world file is not read. Nothing is downloaded.
    ``--vector`` does not write a map PDF or SVG.

    ``args.export`` defaults to ``none`` and then writes no ``export``
    directory. ``clumpp`` writes one indfile and one population Q file per
    K, plus ``names.txt`` and ``ids.tsv``, under ``export/clumpp``.
    Indfile column 2 repeats column 1. ``ids.tsv`` holds the iid.
    ``pong`` writes one Q file per K, ``filemap.txt``, and ``ind2pop.txt``
    under ``export/pong``.
    A comma-separated subset may name both. Rows are the plotted samples,
    in bar order. Values are not rescaled. With ``args.replicates``, each
    K is the aligned matrix, which is the major-mode mean when that K had
    more than one file.

    ``args.polygon`` defaults to ``none`` and then writes no polygon
    file. ``simplex`` writes ``polygon_K{k}.png`` and ``polygon_K{k}.tsv``
    for one K. ``args.polygon_k`` defaults to ``None``, which means the
    largest K in the run. A value that is not in the run is an error
    that names the available K, including when ``args.polygon`` is
    ``none``. K=1 is refused only when the mode is ``simplex``. Q is the
    aligned matrix at that K, in bar order, with the same colours and
    legend names as the bar. The alignment mask does not remove rows.
    Values are not rescaled. ``--vector`` does not write a polygon PDF
    or SVG.

    ``main`` applies ``--config`` before calling ``run``. ``run`` does not
    read YAML. ``config_resolved.json`` is written by ``main`` after a
    successful run when ``--config`` was passed. The config key ``export``
    is the same string as ``--export``.
    """
    if args.provenance:
        started = datetime.datetime.now().astimezone().isoformat()
    else:
        started = None
    # Imported on call so this module can be imported without the drawing code.
    from .plot_static import (
        PALETTE_NAMES, ancestry_image, assign_colors, render, write_cv_loglik_plot,
        write_select_k_plot, write_cluster_flow_plot, write_greyscale_png,
    )

    language = args.language
    export_kinds = parse_export(getattr(args, "export", "none"), language=language)
    editor_on = bool(getattr(args, "editor", False))
    state_arg = getattr(args, "state", None) or None
    # Config-sourced color, color_file, and order_file are cleared in main
    # when --state is set. A command-line flag still errors here.
    if state_arg and getattr(args, "order_file", None):
        raise SystemExit(_msg("state_conflict_order", language))
    if state_arg and (getattr(args, "color", None) or getattr(args, "color_file", None)):
        raise SystemExit(_msg("state_conflict_color", language))
    state_obj = None
    if state_arg:
        from .state import load_state
        state_obj = load_state(state_arg, language=language)
    palette_name = getattr(args, "palette", "science")
    color_lock = getattr(args, "color_lock", "off")
    greyscale = bool(getattr(args, "greyscale_preview", False))
    vector_mode = getattr(args, "vector", "off")
    vector_cap = getattr(args, "_vector_rect_cap", None)
    if vector_mode not in ("off", "pdf", "svg", "both"):
        raise SystemExit(_msg("vector_choice", language, got=vector_mode))
    if palette_name not in PALETTE_NAMES:
        raise SystemExit(_msg("palette_choice", language, name=palette_name))
    if color_lock not in ("off", "on"):
        raise SystemExit(_msg("color_lock_choice", language, mode=color_lock))
    sites_arg = getattr(args, "sites", None) or None
    basemap_image = getattr(args, "basemap_image", None) or None
    basemap_bbox = getattr(args, "basemap_bbox", None) or None
    if sites_arg or basemap_image or basemap_bbox:
        from .mappies import require_basemap_pair
        require_basemap_pair(sites_arg, basemap_image, basemap_bbox, language=language)
    flow_mode = getattr(args, "cluster_flow", "none")
    flow_weight = getattr(args, "flow_weight", "share")
    if flow_mode not in ("none", "sankey"):
        raise SystemExit(_msg("flow_mode_choice", language, mode=flow_mode))
    if flow_weight not in ("share", "jaccard"):
        raise SystemExit(_msg("flow_weight_choice", language, weight=flow_weight))
    # A non-default weight with the flow left off is an error. The default
    # share is not an error, including when the user passes it explicitly.
    if flow_mode != "sankey" and flow_weight != "share":
        raise SystemExit(_msg("flow_weight_needs_sankey", language, weight=flow_weight))
    auto_method = getattr(args, "auto_groups", "none")
    auto_k_arg = getattr(args, "auto_k", None)
    admix_cut = getattr(args, "admix_cut", 0.5)
    auto_g = getattr(args, "auto_g", None)
    auto_seed = getattr(args, "auto_seed", 0)
    pca_path = getattr(args, "pca", None)
    pca_n = getattr(args, "pca_n", None)
    # A non-default auto flag with --auto-groups none is an error. Passing
    # the stored defaults is not. Same rule as --flow-weight above.
    validate_auto_flags(
        auto_method, auto_k_arg, admix_cut, auto_g, auto_seed, pca_path, pca_n,
        language=language,
    )
    # Opt-in only. Checked before Q files are read.
    use_auto = bool(use_auto_groups or getattr(args, "use_auto_groups", False))
    if use_auto and auto_method == "none":
        raise SystemExit(_msg("use_auto_groups_needs_method", language))
    if use_auto and getattr(args, "groups", None):
        raise SystemExit(_msg("use_auto_groups_rejects_groups", language))
    table_path = getattr(args, "low_confidence_table", None)
    table_rows = None
    if table_path is not None:
        table_rows = read_low_confidence_table(table_path, language=language)
    n_boot, boot_seed = _bootstrap_request(args, language)
    n_perm, perm_seed, perm_null = _perm_request(args, language)
    parent_ci, parent_test, parent_alpha = _parent_request(args, language, n_boot, n_perm)
    check_hclust_opts(args.hclust_dist, args.hclust_linkage, language=language)
    order_mode = getattr(args, "order_mode", "within")
    group_order = getattr(args, "group_order", "input")
    dendrogram_mode = getattr(args, "dendrogram", "none")
    explicit_cap = getattr(args, "hclust_max_bytes", None)
    # Flag errors happen before any output file is created.
    validate_order_flags(
        order_mode, group_order, dendrogram_mode, explicit_cap, args.order_file,
        language=language,
    )
    logs = getattr(args, "logs", None)
    logs_map = getattr(args, "logs_map", None)
    select_k = bool(getattr(args, "select_k", False))
    plateau_fraction = getattr(args, "plateau_fraction", 0.05)
    log_paths = None
    log_rows = None
    if select_k and not logs:
        raise SystemExit(_msg("select_k_requires", language))
    if logs_map and not logs:
        raise SystemExit(_msg("logs_map_requires", language))
    replicates_on = bool(getattr(args, "replicates", False))
    mode_sim_cut = getattr(args, "mode_sim_cut", None)
    require_replicate_flags(replicates_on, mode_sim_cut, language)
    if logs:
        log_paths = collect_logs(logs, language=language)
        if logs_map:
            check_logs_map(logs_map, log_paths, language=language)
        log_rows = []
        for log_path in log_paths:
            log_rows.extend(parse_admixture_log(log_path, language=language))
    donors_by_k = None
    if getattr(args, "q_format", "admixture") == "chromopainter":
        if replicates_on:
            raise SystemExit(_msg("chromopainter_replicates", language))
        files = _chromopainter_files(args.q, language)
        from .chromopainter import load_chromopainter_set
        painter = load_chromopainter_set(
            files,
            donor_groups=getattr(args, "donor_groups", None),
            donor_col=getattr(args, "donor_col", None),
            group_col=getattr(args, "donor_group_col", None),
            drop_self=bool(getattr(args, "drop_self", False)),
        )
        q_by_k = painter.q_by_k
        src_paths = {
            k_value: [os.fspath(painter.src_by_k[k_value])] for k_value in painter.src_by_k
        }
        replicate_reports = {}
        donors_by_k = painter.donors_by_k
        if not args.fam and not args.ids and not getattr(args, "ind", None):
            iids = list(painter.recipient_ids)
        else:
            iids = load_ids(args.fam, args.ids, ind=args.ind, language=language)
            if iids != list(painter.recipient_ids):
                raise SystemExit(_msg(
                    "chromopainter_id_mismatch", language,
                    detail=_id_mismatch_detail(iids, list(painter.recipient_ids)),
                ))
        check_shapes(q_by_k, len(iids), language=language)
    else:
        if (
            getattr(args, "donor_groups", None)
            or getattr(args, "donor_col", None)
            or getattr(args, "donor_group_col", None)
            or bool(getattr(args, "drop_self", False))
        ):
            raise SystemExit(_msg("chromopainter_flags", language))
        files = collect_q(args.q, format=args.q_format, language=language)
        loaded = None
        if replicates_on:
            loaded = []
            for path in files:
                matrix = read_q(path, format=args.q_format, language=language)
                k_value = k_of(path, matrix, format=args.q_format, language=language)
                loaded.append((path, matrix, k_value))
        else:
            q_by_k, src = load_q_set(files, format=args.q_format, language=language)
        iids = load_ids(args.fam, args.ids, ind=args.ind, language=language)
        if replicates_on:
            for _path, matrix, k_value in loaded:
                check_shapes({k_value: matrix}, len(iids), language=language)
            q_by_k, src_paths, replicate_reports = assemble_replicates(
                loaded, args.align_method, mode_sim_cut, seed=0,
                jaccard_set=args.jaccard_set, jaccard_cut=args.jaccard_cut,
                language=language,
            )
        else:
            check_shapes(q_by_k, len(iids), language=language)
            src_paths = {k_value: [src[k_value]] for k_value in src}
            replicate_reports = {}
    groups = load_groups(args.groups, iids, args.id_col, args.group_col, args.rest_name, language=language)
    if state_obj is not None:
        from .state import check_state_inputs, command_inputs
        check_state_inputs(
            state_obj,
            command_inputs(
                files, fam=args.fam, ids_path=args.ids,
                ind=getattr(args, "ind", None), groups=args.groups,
            ),
            language=language,
        )
    within_group = parse_within(args.within_group, language=language)
    # Auto labels are not known yet. The missing-name check waits until
    # those labels replace groups.
    if not use_auto:
        unknown = sorted(set(within_group) - set(groups))
        if unknown:
            print(_msg("within_group_missing", language, names=", ".join(unknown)), file=sys.stderr)
    blocks = [x.strip() for x in args.blocks.split(",") if x.strip()] if args.blocks else []
    align_groups = [x.strip() for x in args.align_groups.split(",") if x.strip()]
    do_align = (len(q_by_k) > 1) if args.align is None else args.align
    # Name a missing K before the alignment requirement. Consecutive K
    # with --no-align then stops, because the flow needs that alignment.
    if flow_mode == "sankey" and args.align is False:
        check_consecutive_k(q_by_k, language=language)
        raise SystemExit(_msg("flow_needs_align", language))
    if donors_by_k is not None and do_align and len(q_by_k) > 1:
        painter_ks = sorted(q_by_k)
        for left, right in zip(painter_ks, painter_ks[1:]):
            if right != left + 1:
                raise SystemExit(_msg(
                    "chromopainter_k_gap", language, low=left, high=right,
                ))
    if do_align and len(q_by_k) > 1:
        ladder = sorted(q_by_k)
        if all(right == left + 1 for left, right in zip(ladder, ladder[1:])):
            _refuse_clumpp_ladder(q_by_k, ladder, args.align_method, language)
    aligned, perm, meta = align_qs(
        q_by_k, groups, args.anchor_group.strip(), args.align_mode,
        align_groups, args.qmax, do_align, args.align_method,
        args.jaccard_set, args.jaccard_cut, language=language,
    )
    if donors_by_k is not None:
        _apply_donor_perm(donors_by_k, perm)
    if flow_mode == "sankey":
        check_consecutive_k(aligned, language=language)
    ks = sorted(aligned)
    sort_k = args.sort_k or ks[-1]
    hclust_k = args.hclust_k or sort_k
    for name, k in (("--sort-k", sort_k), ("--hclust-k", hclust_k)):
        if k not in aligned:
            raise SystemExit(_msg("missing_q_for_k", language, name=name, k=k))
    if args.sort_col is not None and (args.sort_col < 1 or args.sort_col > sort_k):
        raise SystemExit(_msg("sort_col_range", language, k=sort_k))
    polygon_mode = getattr(args, "polygon", "none") or "none"
    if polygon_mode not in ("none", "simplex"):
        raise SystemExit(_msg("polygon_choice", language, value=polygon_mode))
    polygon_k_arg = getattr(args, "polygon_k", None)
    if polygon_k_arg is not None and int(polygon_k_arg) not in aligned:
        available = ", ".join(str(item) for item in ks)
        raise SystemExit(_msg(
            "polygon_missing_k", language, k=polygon_k_arg, available=available,
        ))
    polygon_k = ks[-1] if polygon_k_arg is None else int(polygon_k_arg)
    if polygon_mode == "simplex" and polygon_k == 1:
        raise SystemExit(_msg("polygon_k1", language))
    circular = bool(getattr(args, "circular", False))
    core_group = getattr(args, "circular_core_group", None)
    if isinstance(core_group, str):
        core_group = core_group.strip() or None
    if core_group and not circular:
        raise SystemExit(_msg("circular_core_needs_flag", language))
    start_angle = getattr(args, "circular_start_angle", 90.0)
    gap_deg = getattr(args, "circular_gap", 1.5)
    if circular:
        try:
            start_angle = float(start_angle)
            gap_deg = float(gap_deg)
        except (TypeError, ValueError):
            raise SystemExit(_msg("circular_angle", language)) from None
        if not np.isfinite(start_angle) or not np.isfinite(gap_deg) or gap_deg < 0:
            raise SystemExit(_msg("circular_angle", language))
    elif _circular_number_set(start_angle, 90.0) or _circular_number_set(gap_deg, 1.5):
        raise SystemExit(_msg("circular_angle_needs_flag", language))
    if args.order_file and blocks:
        print(_msg("order_file_ignores_blocks", language), file=sys.stderr)
    if order_mode != "within" and blocks:
        print(_msg("blocks_ignored", language, mode=order_mode), file=sys.stderr)
    if order_mode == "global-hclust" and (args.within != "iid" or within_group):
        print(_msg("within_ignored_global", language), file=sys.stderr)
    hc = {
        "dist": args.hclust_dist,
        "link": args.hclust_linkage,
        "olo": args.hclust_olo,
        "pre": args.hclust_pre,
    }
    # Auto groups, including the all-rows byte cap, finish before outdir exists.
    # Without --use-auto-groups the figure still orders by the known groups.
    auto_rows = None
    auto_details = {}
    auto_q = None
    if auto_method != "none":
        if auto_k_arg is None:
            auto_k = ks[-1]
        else:
            auto_k = auto_k_arg
            if auto_k not in aligned:
                raise SystemExit(_msg("auto_k_missing", language, k=auto_k))
        auto_q = aligned[auto_k]
        if auto_method in ("hclust", "kmeans"):
            check_auto_g_against_n(auto_g, auto_q.shape[0], language=language)
        pca_data = None
        if pca_path:
            pca_scores, n_ignored = read_plink19_eigenvec(
                pca_path, iids, pca_n, language=language,
            )
            pca_data = pca_scores
            auto_details["eigenvec_rows_ignored"] = n_ignored
        if auto_method == "hclust" and getattr(args, "hclust_pre", "none") != "none":
            print(_msg("hclust_pre_ignored", language), file=sys.stderr)
        auto_rows = auto_groups(
            auto_q,
            iids,
            auto_method,
            cut=admix_cut,
            g=auto_g,
            seed=auto_seed,
            dist=args.hclust_dist,
            link=args.hclust_linkage,
            olo=args.hclust_olo,
            max_bytes=explicit_cap,
            data=pca_data,
            pca_n=pca_n,
            k=auto_k,
            language=language,
            details=auto_details,
        )
    if use_auto:
        groups = [row[1] for row in auto_rows]
        unknown = sorted(set(within_group) - set(groups))
        if unknown:
            print(_msg("within_group_missing", language, names=", ".join(unknown)), file=sys.stderr)
    # Ordering, including the byte cap, finishes before outdir is created.
    arranged = apply_order_mode(
        iids, groups, blocks, args.within, within_group, args.rest_name,
        aligned[sort_k], aligned[hclust_k], args.sort_col, args.order_file,
        hc, order_mode, group_order, explicit_cap, language=language,
    )
    order = arranged["order"]
    spans = arranged["spans"]
    dendro_spec = None
    if dendrogram_mode == "top" and arranged["layers"]:
        dendro_spec = {"layers": arranged["layers"]}
    rank = {name: i for i, name in enumerate(blocks)}
    group_color, col_color = parse_colors(args.color, args.color_file, language=language)
    owners = {}
    hexes = {}
    # ks is ascending. A locked column keeps the colour from the lowest K
    # that included it. --color is applied inside assign_colors first.
    locked = []
    for k in ks:
        owners[k] = column_owners(aligned[k], iids, groups, rank)
        lock_from = locked if color_lock == "on" else None
        hexes[k] = assign_colors(
            k, owners[k], group_color, col_color,
            language=language, lock_from=lock_from, palette=palette_name,
        )
        if color_lock == "on" and len(locked) < k:
            locked.extend(hexes[k][len(locked):])
    circular_hexes = hexes
    if circular and not _circular_color_choice_explicit(args, argv):
        from .plot_circular import circular_palette
        circular_hexes = {int(k): circular_palette(int(k)) for k in ks}
    state_names = None
    kept_swaps = {k: list(range(int(k))) for k in ks}
    kept_flag = False
    editor_base_aligned = None
    editor_base_owners = None
    if editor_on:
        # Copy before a state swap replaces columns. The editor reapplies swaps.
        editor_base_aligned = {k: np.array(aligned[k], copy=True) for k in ks}
        editor_base_owners = {k: list(owners[k]) for k in ks}
    if state_obj is not None:
        from .state import apply_state
        applied = apply_state(
            {
                "iids": iids,
                "groups": groups,
                "aligned": aligned,
                "perm": perm,
                "hexes": hexes,
                "order": order,
                "align_method": args.align_method,
                "language": language,
            },
            state_obj,
        )
        order = applied["order"]
        spans = applied["spans"]
        state_names = applied["names"]
        kept_swaps = applied["swaps"]
        kept_flag = applied["alignment_overridden"]
        for k in ks:
            owners[k] = column_owners(aligned[k], iids, groups, rank)
        swapped_ks = refresh_swapped_scores(
            aligned, meta, kept_swaps, args.align_method,
            args.jaccard_set, args.jaccard_cut,
        )
        # The tree was built before the swap. Rebuild it from the displayed
        # matrix and keep the sample order the state already chose.
        if hclust_k in swapped_ks and (arranged["matrices"] or arranged["layers"]):
            rebuilt = apply_order_mode(
                iids, groups, blocks, args.within, within_group, args.rest_name,
                aligned[sort_k], aligned[hclust_k], args.sort_col, None,
                hc, order_mode, group_order, explicit_cap, language=language,
            )
            arranged["matrices"] = rebuilt["matrices"]
            arranged["index_groups"] = rebuilt["index_groups"]
            if dendro_spec is not None:
                dendro_spec = {
                    "layers": place_layers_on_order(
                        rebuilt["layers"], rebuilt["order"], order, spans,
                    ),
                }
    bar_h = args.bar_height or (220 if len(ks) == 1 else 120)
    # Draw at native sample width, then scale to --width. Height here is the
    # pre-scale resolution; render() resizes the bar to bar_h.
    rows = []
    for k in ks:
        rows.append({
            "k": k,
            "image": ancestry_image(aligned[k][order], hexes[k], height=max(bar_h, 40)),
            "legend": legend_lines(
                aligned[k], groups, owners[k], hexes[k],
                None if state_names is None else state_names[k],
            ),
            # Draw order. render() ignores this. Vector bars read it.
            "q": aligned[k][order],
        })
    if len(rows) == 1:
        figures = [{
            "png": os.path.join(args.outdir, "bar_K%d.png" % rows[0]["k"]),
            "rows": rows,
            "bar_h": bar_h,
        }]
    else:
        figures = []
        for row in rows:
            figures.append({
                "png": os.path.join(args.outdir, "bar_K%d.png" % row["k"]),
                "rows": [row],
                "bar_h": max(bar_h, 180),
            })
        figures.append({
            "png": os.path.join(args.outdir, "panel.png"),
            "rows": rows,
            "bar_h": bar_h,
        })
    if vector_mode != "off":
        # Count every vector file before the output directory is created.
        from .plot_vector import guard_vector_run
        guard_vector_run(
            figures, spans, args.width, args.title, dendro_spec, vector_mode,
            language=language, rect_cap=vector_cap,
        )
    map_image = None
    map_geometry = None
    poly_image = None
    poly_geometry = None
    if sites_arg:
        from .mappies import pies
        legend_for_k = None
        for row in rows:
            if row["k"] == sort_k:
                legend_for_k = row["legend"]
                break
        map_image, map_geometry = pies(
            sites_arg,
            aligned[sort_k],
            groups,
            hexes[sort_k],
            legend_for_k,
            k=sort_k,
            basemap_image=basemap_image,
            bbox=basemap_bbox,
            language=language,
        )
    if polygon_mode == "simplex":
        from .polygon import simplex
        legend_for_k = None
        for row in rows:
            if row["k"] == polygon_k:
                legend_for_k = row["legend"]
                break
        shown = [int(i) for i in order]
        poly_image, poly_geometry = simplex(
            aligned[polygon_k][shown],
            [iids[i] for i in shown],
            [groups[i] for i in shown],
            hexes[polygon_k],
            legend_for_k,
            k=polygon_k,
            has_groups=bool(getattr(args, "groups", None)),
            language=language,
        )
    if export_kinds:
        check_export_labels(export_kinds, iids, groups, order, language=language)
    blocked = []
    if donors_by_k is not None:
        blocked.append(os.path.join(args.outdir, "chromopainter_donors.tsv"))
    if circular:
        blocked.extend(_circular_outputs(args.outdir, vector_mode))
    found = [path for path in blocked if os.path.lexists(path)]
    if found:
        raise SystemExit(_msg(
            "output_exists_untouched", language, paths=", ".join(found),
        ))
    if circular and vector_mode in ("pdf", "both"):
        labels = []
        if getattr(args, "title", None):
            labels.append(args.title)
        if core_group:
            labels.append(core_group)
        if donors_by_k is not None:
            for k in ks:
                labels.extend(str(name) for name in donors_by_k[k])
        distinct = []
        for name in groups:
            if name not in distinct:
                distinct.append(name)
        if len(distinct) > 1:
            labels.extend(distinct)
        for label in labels:
            if label and not _pdf_label_ascii(label):
                raise SystemExit(_msg("vector_pdf_ascii", language, label=label))
    if circular and vector_mode not in ("off", None):
        from .plot_circular import CIRCULAR_VECTOR_CAP, guard_circular_vector_run
        shown_circ = [int(i) for i in order]
        plot_groups = [groups[i] for i in shown_circ]
        group_order_names = []
        for span in spans:
            if span["name"] not in group_order_names:
                group_order_names.append(span["name"])
        guard_circular_vector_run(
            ks,
            {k: aligned[k][shown_circ] for k in ks},
            vector_mode,
            cap=CIRCULAR_VECTOR_CAP,
            groups=plot_groups,
            group_order=group_order_names,
            colors_by_k=circular_hexes,
            width=args.width,
            gap_deg=gap_deg,
            start_angle_deg=start_angle,
            column_labels_by_k=donors_by_k,
            title=args.title or None,
            core_group=core_group,
            dendrogram=dendro_spec,
        )
    os.makedirs(args.outdir, exist_ok=True)
    linkage_paths = []
    for _name, _z in arranged["matrices"]:
        _path = os.path.join(args.outdir, _name)
        write_linkage_tsv(_path, _z)
        linkage_paths.append(_path)
        print(_path)
    if arranged["index_groups"] is not None:
        _path = os.path.join(args.outdir, "linkage_index.tsv")
        write_linkage_index(_path, arranged["index_groups"])
        linkage_paths.append(_path)
        print(_path)
    if map_image is not None:
        from .mappies import write_map_files
        map_png, map_tsv = write_map_files(args.outdir, map_image, map_geometry)
        print(map_png)
        print(map_tsv)
    if poly_image is not None:
        from .polygon import write_polygon_files
        poly_png, poly_tsv = write_polygon_files(args.outdir, poly_image, poly_geometry)
        print(poly_png)
        print(poly_tsv)
    circular_written = []
    donor_tsv = None
    if donors_by_k is not None:
        from .chromopainter import write_chromopainter_donors
        donor_tsv = os.fspath(write_chromopainter_donors(args.outdir, donors_by_k))
        print(donor_tsv)
    if circular:
        from .plot_circular import write_circular_files
        shown = [int(i) for i in order]
        plot_groups = [groups[i] for i in shown]
        group_order_names = []
        for span in spans:
            if span["name"] not in group_order_names:
                group_order_names.append(span["name"])
        try:
            circular_written = [
                os.fspath(path) for path in write_circular_files(
                    args.outdir,
                    ks=ks,
                    aligned={k: aligned[k][shown] for k in ks},
                    colors_by_k=circular_hexes,
                    groups=plot_groups,
                    group_order=group_order_names,
                    dendrogram=dendro_spec,
                    core_group=core_group,
                    column_labels_by_k=donors_by_k,
                    vector=vector_mode,
                    width=args.width,
                    start_angle_deg=start_angle,
                    gap_deg=gap_deg,
                    title=args.title or None,
                )
            ]
        except FileExistsError as exc:
            raise SystemExit(str(exc)) from None
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        for path in circular_written:
            print(path)
    grey_path = None
    html_path = None
    editor_path = None
    state_file = None
    if len(rows) == 1:
        out = os.path.join(args.outdir, "bar_K%d.png" % rows[0]["k"])
        render(
            out, rows, spans, args.width, bar_h, args.title,
            language=language, dendrogram=dendro_spec, vector=vector_mode, rect_cap=vector_cap,
        )
        print(out)
        grey_src = out
        if circular:
            panel = os.path.join(args.outdir, "panel.png")
            render(
                panel, rows, spans, args.width, bar_h, args.title,
                language=language, dendrogram=dendro_spec, vector=vector_mode, rect_cap=vector_cap,
            )
            print(panel)
            grey_src = panel
    else:
        for row in rows:
            one = os.path.join(args.outdir, "bar_K%d.png" % row["k"])
            render(
                one, [row], spans, args.width, max(bar_h, 180), args.title,
                language=language, dendrogram=dendro_spec, vector=vector_mode, rect_cap=vector_cap,
            )
        panel = os.path.join(args.outdir, "panel.png")
        render(
            panel, rows, spans, args.width, bar_h, args.title,
            language=language, dendrogram=dendro_spec, vector=vector_mode, rect_cap=vector_cap,
        )
        print(panel)
        grey_src = panel
    if greyscale:
        grey_path = os.path.join(args.outdir, "panel_grey.png")
        write_greyscale_png(grey_path, grey_src)
        print(grey_path)
    if bool(getattr(args, "html", False)) or editor_on:
        # Run labels are base names only. Both pages use the same list.
        run_labels = None
        run_list = [""] * len(ks)
        if replicates_on:
            run_labels = {}
            run_list = []
            for k in ks:
                report = replicate_reports.get(k)
                if report:
                    label = os.path.basename(report["modes"][0]["reference"])
                else:
                    label = os.path.basename(src_paths[k][0])
                run_labels[k] = label
                run_list.append(label)
        legend_text = [[text for _colour, text in row["legend"]] for row in rows]
        column_names = None
        if state_names is not None:
            column_names = [state_names[k] for k in ks]
    if bool(getattr(args, "html", False)):
        # Offline panel. Written only when --html is set. One K still gets a file.
        from .html_panel import write_panel_html
        html_path = os.path.join(args.outdir, "panel.html")
        write_panel_html(
            html_path,
            aligned,
            order,
            groups,
            hexes,
            run_labels,
            iids=iids,
            bar_w=args.width,
            bar_h=bar_h,
            title=args.title or "",
            rank=rank,
            legend=legend_text,
            language=language,
            column_names=column_names,
        )
        print(html_path)
    if editor_on:
        from .html_panel import build_editor_base, panel_payload, write_editor_html
        from .state import command_inputs, state_from_run, write_state_json
        recorded = []
        for item in command_inputs(
            files, fam=args.fam, ids_path=args.ids,
            ind=getattr(args, "ind", None), groups=args.groups,
        ):
            recorded.append({
                "role": item["role"],
                "name": item["name"],
                "sha256": item["sha256"],
            })
        cut = mode_sim_cut
        if cut is not None:
            cut = float(cut)
        payload = panel_payload(
            aligned, order, groups, hexes, run_labels,
            iids=iids, bar_w=args.width, bar_h=bar_h, title=args.title or "",
            rank=rank, legend=legend_text, language=language,
            column_names=column_names,
        )
        base = build_editor_base(
            iids, groups, editor_base_aligned, editor_base_owners, ks, run_list,
            args.width, bar_h, args.title or "",
        )
        state_dict = state_from_run({
            "iids": iids,
            "groups": groups,
            "order": order,
            "colours": hexes,
            "k": ks,
            "align_method": args.align_method,
            "inputs": recorded,
            "names": state_names,
            "swaps": kept_swaps,
            "alignment_overridden": kept_flag,
            "plot": {
                "align": bool(do_align),
                "align_mode": args.align_mode,
                "anchor_group": args.anchor_group.strip(),
                "align_groups": args.align_groups,
                "qmax": float(args.qmax),
                "jaccard_set": args.jaccard_set,
                "jaccard_cut": float(args.jaccard_cut),
                "palette": palette_name,
                "color_lock": color_lock,
                "order_mode": order_mode,
                "group_order_flag": group_order,
                "within": args.within,
                "rest_name": args.rest_name,
                "blocks": args.blocks,
                "q_format": args.q_format,
                "replicates": bool(replicates_on),
                "mode_sim_cut": cut,
                "width": int(args.width),
                "bar_height": int(args.bar_height),
                "title": args.title or "",
            },
            "qbar_version": _qbar_version(),
            "git_commit": _git_commit(),
        })
        editor_path = os.path.join(args.outdir, "editor.html")
        state_file = os.path.join(args.outdir, "state.json")
        write_editor_html(editor_path, payload, state_dict, base)
        write_state_json(state_file, state_dict)
        print(editor_path)
        print(state_file)
    write_tables(args.outdir, iids, groups, order, spans, perm, owners, hexes, meta, aligned)
    groups_auto_tsv = None
    if auto_rows is not None:
        groups_auto_tsv = os.path.join(args.outdir, "groups_auto.tsv")
        write_groups_auto_tsv(groups_auto_tsv, auto_rows)
        groups_auto_summary = os.path.join(args.outdir, "groups_auto_summary.txt")
        write_groups_auto_summary(
            groups_auto_summary,
            auto_rows,
            auto_q,
            known_groups=groups if getattr(args, "groups", None) else None,
            rest_name=args.rest_name,
            details=auto_details,
        )
        print(groups_auto_tsv)
        print(groups_auto_summary)
    report_rows = None
    if args.align_report and meta:
        report_rows = write_align_report(args.outdir, aligned, meta, groups, args.align_method, perm, args.align_report_low)
        if table_rows is not None:
            append_low_confidence_rows(
                os.path.join(args.outdir, "align_report.txt"),
                table_rows,
                args.align_method,
                language=language,
            )
    elif table_rows is not None:
        if args.align_report:
            print(_msg("lowconf_no_report", language), file=sys.stderr)
        else:
            print(_msg("lowconf_unused", language), file=sys.stderr)
    flow_tsv = None
    flow_html_path = None
    if flow_mode == "sankey":
        edges = cluster_flow(
            aligned,
            meta,
            args.align_method,
            flow_weight,
            jaccard_set=getattr(args, "jaccard_set", "dominant"),
            jaccard_cut=getattr(args, "jaccard_cut", 0.5),
            report_rows=report_rows,
            language=language,
        )
        flow_tsv = os.path.join(args.outdir, "cluster_flow.tsv")
        write_cluster_flow_tsv(flow_tsv, edges)
        flow_png = os.path.join(args.outdir, "cluster_flow.png")
        write_cluster_flow_plot(flow_png, aligned, edges, hexes)
        print(flow_png)
        if bool(getattr(args, "html", False)):
            # Offline flow page. Written only when sankey and --html are both set.
            from .html_panel import write_cluster_flow_html
            flow_html_path = os.path.join(args.outdir, "cluster_flow.html")
            write_cluster_flow_html(
                flow_html_path, edges, hexes, aligned=aligned, language=language,
            )
            print(flow_html_path)
    if getattr(args, "align_compare", False) and meta:
        write_align_compare(
            args.outdir, q_by_k, aligned, meta, perm, args.align_method,
            args.jaccard_set, args.jaccard_cut,
        )
    support_path = None
    support_rows = []
    # None leaves the bootstrap loop unchanged. A list receives its index vectors.
    boot_indices = [] if parent_ci else None
    if n_boot > 0 and meta:
        support_rows = bootstrap_support(
            q_by_k,
            args.align_method,
            n_boot,
            boot_seed,
            groups=groups,
            anchor=args.anchor_group.strip(),
            align_mode=args.align_mode,
            align_groups=align_groups,
            qmax=args.qmax,
            jaccard_set=args.jaccard_set,
            jaccard_cut=args.jaccard_cut,
            language=language,
            indices_out=boot_indices,
        )
    if n_perm > 0 and meta:
        if not support_rows:
            support_rows = _na_support_rows(perm, meta, args.align_method)
        _attach_permutation(
            support_rows, aligned, q_by_k, meta, args.align_method,
            n_perm, perm_seed, perm_null,
            groups=groups,
            align_mode=args.align_mode,
            align_groups=align_groups,
            qmax=args.qmax,
            jaccard_set=args.jaccard_set,
            jaccard_cut=args.jaccard_cut,
            language=language,
        )
    if support_rows:
        support_path = os.path.join(args.outdir, "match_support.tsv")
        write_match_support(support_path, support_rows)
    parent_path = None
    if (parent_ci or parent_test) and meta:
        parent_rows = parent_interval_rows(
            aligned,
            meta,
            boot_indices,
            parent_alpha,
            n_boot,
            n_perm,
            perm_seed,
            want_ci=parent_ci,
            want_test=parent_test,
            language=language,
        )
        parent_path = os.path.join(args.outdir, "parent_share_ci.tsv")
        write_parent_share_ci(parent_path, parent_rows)
    if log_paths is not None:
        write_cv_loglik_tsv(os.path.join(args.outdir, "cv_loglik.tsv"), log_rows)
        write_cv_loglik_plot(os.path.join(args.outdir, "cv_loglik.png"), log_rows)
        if select_k:
            # The bar K list above is the Q files. This report does not drop a K.
            select_table = select_k_table(log_rows, plateau_fraction=plateau_fraction)
            write_select_k_tsv(os.path.join(args.outdir, "select_k.tsv"), select_table)
            write_select_k_txt(
                os.path.join(args.outdir, "select_k.txt"),
                select_table,
                plateau_fraction=plateau_fraction,
            )
            write_select_k_plot(os.path.join(args.outdir, "select_k.png"), select_table)
    replicate_paths = write_replicate_outputs(args.outdir, replicate_reports)
    export_paths = []
    if export_kinds:
        export_paths = write_exports(
            args.outdir, export_kinds, aligned, iids, groups, order, language=language,
        )
        for _path in export_paths:
            print(_path)
    with open(os.path.join(args.outdir, "args.txt"), "w") as f:
        f.write(" ".join(sys.argv if argv is None else ["qbar"] + list(argv)) + "\n")
        for k in ks:
            for path in src_paths[k]:
                f.write("K%d\t%s\n" % (k, path))
    run_json = None
    if args.provenance:
        extra_paths = None
        if log_paths is not None:
            extra_paths = list(log_paths)
            if logs_map:
                extra_paths.append(logs_map)
        payload = _provenance_payload(args, argv, files, started, extra_paths)
        plat = payload.pop("platform")
        payload["finished"] = datetime.datetime.now().astimezone().isoformat()
        payload["platform"] = plat
        run_json = os.path.join(args.outdir, "run.json")
        write_run_json(run_json, payload)
    print("order\t%s" % os.path.join(args.outdir, "order.tsv"))
    paths = []
    if len(rows) == 1:
        _bar = os.path.join(args.outdir, "bar_K%d.png" % rows[0]["k"])
        paths.append(_bar)
        paths.append(os.path.splitext(_bar)[0] + ".pdf")
        if vector_mode in ("svg", "both"):
            paths.append(os.path.splitext(_bar)[0] + ".svg")
        if circular:
            _panel = os.path.join(args.outdir, "panel.png")
            paths.append(_panel)
            paths.append(os.path.splitext(_panel)[0] + ".pdf")
            if vector_mode in ("svg", "both"):
                paths.append(os.path.splitext(_panel)[0] + ".svg")
    else:
        for _row in rows:
            _bar = os.path.join(args.outdir, "bar_K%d.png" % _row["k"])
            paths.append(_bar)
            paths.append(os.path.splitext(_bar)[0] + ".pdf")
            if vector_mode in ("svg", "both"):
                paths.append(os.path.splitext(_bar)[0] + ".svg")
        _panel = os.path.join(args.outdir, "panel.png")
        paths.append(_panel)
        paths.append(os.path.splitext(_panel)[0] + ".pdf")
        if vector_mode in ("svg", "both"):
            paths.append(os.path.splitext(_panel)[0] + ".svg")
    if grey_path is not None:
        paths.append(grey_path)
    if map_image is not None:
        paths.append(os.path.join(args.outdir, "map_pies.png"))
        paths.append(os.path.join(args.outdir, "map_pies.tsv"))
    if poly_image is not None:
        paths.append(os.path.join(args.outdir, "polygon_K%d.png" % polygon_k))
        paths.append(os.path.join(args.outdir, "polygon_K%d.tsv" % polygon_k))
    if donor_tsv is not None:
        paths.append(donor_tsv)
    paths.extend(circular_written)
    if html_path is not None:
        paths.append(html_path)
    if editor_path is not None:
        paths.append(editor_path)
        paths.append(state_file)
    paths.append(os.path.join(args.outdir, "order.tsv"))
    paths.append(os.path.join(args.outdir, "blocks.tsv"))
    paths.extend(linkage_paths)
    for _k in sorted(perm):
        paths.append(os.path.join(args.outdir, "perm_K%d.tsv" % _k))
    if meta:
        paths.append(os.path.join(args.outdir, "align.tsv"))
    if args.align_report and meta:
        paths.append(os.path.join(args.outdir, "align_report.tsv"))
        paths.append(os.path.join(args.outdir, "align_report.txt"))
    if getattr(args, "align_compare", False) and meta:
        paths.append(os.path.join(args.outdir, "align_compare.tsv"))
        paths.append(os.path.join(args.outdir, "align_compare.txt"))
    if support_path is not None:
        paths.append(support_path)
    if parent_path is not None:
        paths.append(parent_path)
    if flow_tsv is not None:
        paths.append(flow_tsv)
        paths.append(os.path.join(args.outdir, "cluster_flow.png"))
        paths.append(os.path.join(args.outdir, "cluster_flow.pdf"))
        if flow_html_path is not None:
            paths.append(flow_html_path)
    if groups_auto_tsv is not None:
        paths.append(groups_auto_tsv)
        paths.append(os.path.join(args.outdir, "groups_auto_summary.txt"))
    if log_paths is not None:
        paths.append(os.path.join(args.outdir, "cv_loglik.tsv"))
        paths.append(os.path.join(args.outdir, "cv_loglik.png"))
        paths.append(os.path.join(args.outdir, "cv_loglik.pdf"))
        if select_k:
            paths.append(os.path.join(args.outdir, "select_k.tsv"))
            paths.append(os.path.join(args.outdir, "select_k.txt"))
            paths.append(os.path.join(args.outdir, "select_k.png"))
            paths.append(os.path.join(args.outdir, "select_k.pdf"))
    paths.extend(replicate_paths)
    paths.extend(export_paths)
    paths.append(os.path.join(args.outdir, "args.txt"))
    if run_json is not None:
        paths.append(run_json)
    return RunResult(
        aligned=aligned,
        permutations=perm,
        order=order,
        spans=spans,
        colours=hexes,
        paths=paths,
    )
