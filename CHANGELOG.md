# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

## 0.4.0 - 2026-12-23

### Added

- `--q-format chromopainter` reads a ChromoPainter `.chunklengths.out` or `.chunkcounts.out` table. K is the donor-column count after optional `--donor-groups` aggregation. `--drop-self` zeros a cell whose recipient id equals the raw donor name before that aggregation. The run writes `chromopainter_donors.tsv`. A row-normalized copying matrix is not an ADMIXTURE ancestry proportion.
- `--circular` writes a concentric radial layout (`circular.png`, and `circular.svg` / `circular.pdf` when `--vector` asks for them). `--width` is passed through to that figure. A fixed 22 degree opening, centered on `--circular-start-angle`, holds the K labels. `--circular-gap` is the gap between sample-group sectors, not that opening.
- `CITATION.cff` version is 0.4.0 and date-released is 2026-12-23. `.zenodo.json` has a `version` field of `0.4.0`.
- `--use-auto-groups` is off by default. When set, the run uses the `groups_auto.tsv` labels for ordering. It stops before the Q matrices are read if `--auto-groups` is `none` or if `--groups` is also set.

### Changed

- Annotated tag `v0.3.1` is commit `8765de1`. On that commit the package version string is `0.3.0`. That tag already includes `--perm-null rows`, which uses the align method's unrounded match score. The leftover p is NA. `--perm-null column` and the default `--perm 0` are unchanged. Numbers produced under that tag are not 0.4.0 results.
- ChromoPainter donor names follow `perm[k]`. `chromopainter_donors.tsv` column `display_col` and the circular legend are the drawn order, not the raw file order.
- `col_pearson` is clamped to [-1, 1]. For `greedy` and `hungarian`, when two Pearson values differ by at most 1e-12, the smaller mean squared difference wins. An equal distance keeps the earlier column.
- Circular SVG and PDF count closed subpaths after merging, and stop at 200000, the same vector budget as the bar figures.
- Two ChromoPainter files with the same donor-column count name both paths and say that K is that count. Non-consecutive donor counts name `--no-align` instead of `Missing K=`. `--drop-self` that matches zero cells is an error and shows one recipient id and one donor name. Existing `chromopainter_donors.tsv` and `circular.*` outputs, and a non-ASCII PDF label, are refused before the output directory is created. `clumpp-full`, `clumpp-greedy`, and `clumpp-largek` match within-K replicates by Pearson; their cross-K scores use G'.
- GitHub Actions runs Python 3.9, 3.12, and 3.13, installs `.[config]`, and runs `test_qbar.py`, `test_chromopainter.py`, `test_circular.py`, and `test_mer_r6_autogroups.py`. The source distribution excludes `/bench`. `bench/` and `paper/` are git-ignored.

## 0.3.0 - 2026-10-26

### Added

- The static page shows `qbar <version> (commit <12-char sha>)` from `web/dist/build-info.json`. `tools/build_web.py` writes that file from `src/qbar/__init__.py` and `git rev-parse HEAD`. A checkout that `git status --porcelain` does not report as clean adds ` dirty`. Command-line defaults are unchanged.
- `web/tests/` is a Playwright suite. It loads the page from `127.0.0.1`, checks the version line, refuses any request whose host is not `127.0.0.1`, runs `demo/2448` at K=2 and K=3 and compares that fixture with the command line through `tools/web_check.mjs`, and refuses a file above 209715200 bytes. `.github/workflows/web.yml` runs the suite on pull requests and on pushes to `main`. Command-line defaults are unchanged.
- `.github/workflows/pages.yml` publishes the built page into `<tag>/` on `gh-pages` when a `v*.*.*` tag is pushed. It keeps older version directories and refreshes a root `index.html`. The job fails unless `build-info.json` version equals the tag without the leading `v`. GitHub Pages stays off until the repository owner chooses Settings, Pages, Deploy from branch `gh-pages`. Command-line defaults are unchanged.
- A documentation index at `docs/README.md`, a walk-through at `docs/tutorial.md`, and `docs/factpacks/BASE.md` for the parser flags that had no fact pack. A unit test checks that every long option from `build_parser` appears in `docs/cli.md` and in some file under `docs/factpacks/`. Command-line defaults are unchanged.
- A local browser check of the static page is recorded in `docs/factpacks/F10.md`: 2000 samples, K from 2 to 10, three runs of 2.046 s, 1.443 s, and 2.033 s from click to done, on an Apple M1 Pro. Command-line defaults are unchanged.
- A static page under `web/` runs the qbar package in Pyodide. `tools/build_web.py` builds a wheel into `web/dist/` and writes `manifest.json` with the wheel's sha256. The same build downloads Pyodide 314.0.7 into `web/dist/pyodide/` and checks each file against `web/pyodide-pins.json`. The page loads that directory from the same origin. `web/dist/` is git-ignored. The page is not published. After that build, local use is `python -m http.server` with its directory set to `web/`, as `docs/web.md` describes. Command-line defaults are unchanged.
- `--polygon simplex` writes optional `polygon_K<k>.png` and `polygon_K<k>.tsv`. The default `none` writes neither. `--polygon-k` chooses the K, and the default is the largest K in the run. Each point is the Q-weighted mean of regular-polygon vertices, with C1 at the top and later vertices counter-clockwise. Rows follow the bar and are not rescaled. K=1 is refused. When K is above 3 the figure says that different Q can share one point. Group i uses tab10 colour i % 10. The marker is a circle, square, triangle, or diamond for each further 10 groups. More than 10 groups say that colours repeat and the marker shape changes. More than 40 groups say that shapes repeat. A vertex name that does not fit is truncated with `...`, and stderr names that vertex. The full name stays in the bar legend.
- `--export` writes optional CLUMPP, DISTRUCT, and pong files. The value is a comma-separated subset of `clumpp` and `pong`. The default `none` writes no `export` directory. `clumpp` writes `K<k>.indfile`, `K<k>.popq`, `names.txt`, and `ids.tsv` under `export/clumpp`. Indfile column 2 is the same running index as column 1. `ids.tsv` maps that index to the iid. `pong` writes `K<k>.Q`, `filemap.txt`, and `ind2pop.txt` under `export/pong`. Rows follow the bar order and are not rescaled. With `--replicates`, each K is the aligned matrix.
- `--sites` writes optional `map_pies.png` and `map_pies.tsv`. Pies sit on longitude and latitude with no projection. The default is to omit `--sites`, so a default run writes neither file. `--basemap-image` and `--basemap-bbox` are optional and must be passed together. A world file is not read. Nothing is downloaded. `--vector` does not write a map PDF or SVG.
- `--config` reads an optional YAML file of settings. The extra is `qbar[config]` (PyYAML). Precedence is the command line, then the file, then the defaults. A flag on the command line wins even when it repeats the default. Paths in the file are resolved from the working directory. A `store_true` value that is true in the file stays on unless the file is edited (`--align` / `--no-align` is the exception). With `--state`, `color`, `color_file`, and `order_file` from the file are ignored, one stderr line names them, and `config_resolved.json` records them under `state_override`. A non-finite number is an error that names the key. The default run does not write `config_resolved.json`.
- `--editor` writes optional `editor.html` and `state.json`. The page is offline. It can move a sample within its group, reorder groups, swap two columns at one K, rename a column, and set a column colour. `--state` replays that file after alignment. A colour that is not `#rrggbb` exits with the usual colour message, including from `--color` and `--color-file`. Where a swap moves columns of a K, the unmatched column moves with that swap, and the alignment scores for that K, plus a dendrogram built from that K, are computed again on the displayed matrix. `align.tsv` lists those scores in display order, writes `NA` when the unmatched column is not last, and still omits it when it is last. A K that was not swapped is left as it was. Using `--state` with `--order-file`, `--color`, or `--color-file` is an error. Both flags default off, so a default run does not write those files.
- `--html` writes optional `panel.html`, one offline file. The bars are drawn on a canvas and hover text shows the sample, its group, K, run, and Q. The default is off, so a default run does not write that file.
- `--vector` writes optional vector PDF and SVG for the bar figures. The default `off` keeps the PNG and the raster PDF. `pdf` writes `bar_K*.pdf` and `panel.pdf` as vectors. `svg` also writes `bar_K*.svg` and `panel.svg` and leaves the PDF raster. `both` writes vector PDFs and SVGs. PNG stays raster. A vector file with more than 200000 bar rectangles stops the run and writes no output file.
- `--auto-groups` can write `groups_auto.tsv` and `groups_auto_summary.txt` from the aligned Q (`major`, `threshold`, `hclust`, `kmeans`). The default `none` writes neither file. `hclust` and `kmeans` can instead cluster a PLINK 1.9 eigenvec (`--pca` with required `--pca-n`). Known labels stay `--groups`. When that file is set, the summary adds a contingency table and does not compute an adjusted Rand index.
- `--order-mode global-hclust` clusters every row and writes `linkage_global.tsv` when that order is one tree. `--order-mode group-hclust` keeps each group contiguous. `--group-order hclust` orders groups by the mean Q row and writes `linkage_between_groups.tsv`. `--dendrogram top` draws that tree above the bars. The defaults stay `--order-mode within`, `--group-order input`, and `--dendrogram none`, so a default run is unchanged. When `--hclust-max-bytes` is omitted, the new modes refuse before the distance vector if `N*(N-1)/2*8` exceeds 4294967296. Within-group trees stay uncapped unless a byte value is set. `0` means no cap.
- `--cluster-flow sankey` together with `--html` also writes `cluster_flow.html`, one offline file next to the flow table. The page embeds those rows and draws one column of nodes per K, with links weighted by `weight` and coloured like the bars. Hover text shows the row. Either flag alone does not write that file. A default run does not write it.
- `--cluster-flow sankey` writes `cluster_flow.tsv`, `cluster_flow.png`, and `cluster_flow.pdf` for membership weight between aligned columns at consecutive K. The default `none` writes none of them. `--flow-weight` chooses `share` (default) or `jaccard`. A value other than `share` is an error when `--cluster-flow` is `none`.
- `--low-confidence-table` copies precision and recall rows for the active align method onto the end of `align_report.txt` when `--align-report` is also set. It is omitted by default. It does not change the low-confidence cut. `REPORT_LOW` stays 0.5, 0.5, 0.8, and 0.5 for greedy, hungarian, pong, and jaccard.
- `--parent-ci` writes `parent_share_ci.tsv` with a percentile interval for the largest parent share. It is off by default and requires `--bootstrap` greater than 0. `--parent-alpha` defaults to 0.05. `--parent-test` adds a one-parent residual p value to that file. It is off by default and requires `--perm` greater than 0. With both flags off, that file is not written.
- `--perm` adds an optional permutation p value for each column match on `match_support.tsv`. The default is 0, which adds no columns. `--perm-null` is required when `--perm` is greater than 0. The choices are `rows` and `column`, and the help lists `rows` first. `--perm-seed` defaults to 0 and is used only when `--perm` is greater than 0.
- `--bootstrap` resamples individuals and writes `match_support.tsv` with how often each column match returns. The default is 0, which writes no file. `--bootstrap-seed` defaults to 0 and is used only when `--bootstrap` is greater than 0.
- `--align-compare` writes `align_compare.tsv` and `align_compare.txt`. It compares every align method that can run with the chosen method. No method is declared better. It is off by default.
- `--align-method clumppling-ilp` assigns each column of the next Q to one column of the previous Q by a binary program solved with scipy.optimize.milp. A solver status other than 0 stops the run.
- `--align-method clumpp-largek` locks column pairs by column G' after the same zero padding and does not stop when K+1 is above 8.
- `--align-method clumpp-greedy` returns the same permutation as clumpp-full on one K to K+1 pair. The published Greedy differs only with more than two runs at one K.
- `--align-method clumpp-full` pads the previous Q with one zero column and searches every permutation to maximize G'. It stops when K+1 is above 8. The default method stays greedy.
- `--replicates` groups several Q files at one K into modes and aligns the major-mode mean across K. It is off by default. A second file at one K still exits with the duplicate-K error unless `--replicates` is set. `--mode-sim-cut` is required with that flag and is not calibrated. No default cut is shipped.
- `--select-k` writes optional `select_k.tsv`, `select_k.txt`, `select_k.png`, and `select_k.pdf` from the CV and log-likelihood table. `--plateau-fraction` defaults to 0.05. The default run is unchanged: it does not write select_k files.
- `--logs` and `--logs-map` read optional ADMIXTURE stdout into `cv_loglik.tsv` and a CV error plot (`cv_loglik.png`, `cv_loglik.pdf`). The default run is unchanged: it does not read logs and does not write those files.
- `--q-format` selects `admixture` (the default), `meanq`, or `qopt`. `--ind` reads sample IDs from column 1 of an EIGENSTRAT `.ind` file and is off by default. The default remains `.Q`. Other outputs are unchanged.
- `--provenance` writes `run.json`. It is off by default. Other outputs are unchanged.
- `qbar.api.run` returns `RunResult`.
- The install notes in `README.md` and `README.zh.md` include `pip install qbar-plot` after the first PyPI release, and `pip install .` from a checkout. The installed command is `qbar`. `python3 qbar.py` still works.
- `docs/cli.md` is generated from the argument parser by `tools/gen_cli_docs.py`.
- `docs/choosing-alignment-method.md` describes the four alignment methods. Speed and agreement are not filled in.
- `CONTRIBUTING.md`, the Contributor Covenant 2.1 code of conduct, a bug-report template, and a pull-request template.
- `CITATION.cff` version is 0.3.0 and date-released is 2026-10-26; `.zenodo.json` has no version field.
- `README.md` and `README.zh.md` link to `docs/choosing-alignment-method.md` from the alignment-method section.
- GitHub Actions also runs on Python 3.15, on the same two operating systems.
- GitHub Actions installs the package and runs the tests on ubuntu-latest and macos-latest for Python 3.9 and 3.14. The workflow does not compare PNG or PDF bytes (58369c4).
- The unit tests can import an installed qbar when `QBAR_TEST_INSTALLED` is `1` (93951eb).
- The pip distribution name is qbar-plot. The `qbar` command runs the same program (a2a83d8).
- qbar can be imported. The implementation lives under src/qbar. `python qbar.py` still runs the same command (8b361b1).
- `tools/run_demo_cases.sh` runs the demo cases, and `tools/compare_outputs.py` compares two output directories (cc6eefd).
- Alignment methods, an align report, hclust options, and the full README (fe7a173, GitHub pull request #6).
- The full-group order file used in the README example (adbe3a0).
- A beginner README with screenshots (cd615f6).
- An English README, with the Chinese text kept in `README.zh.md` (9b7270c).

### Changed

- The package version is 0.3.0, and `CITATION.cff` `date-released` is 2026-10-26.
- Pong alignment scores each raw column pair once and each merged column once. The bar image counts cumulative bounds on a finite non-decreasing row and still uses searchsorted on any other row. Floats and pixels match the previous bodies. A constant column still has Pearson correlation 0.
- The default bar colours are now the Science palette (`--palette science`). `--palette classic` restores the previous 20 colours. `--palette` also accepts `tab10`, `set1`, `dark2`, and `paired`. `--color-lock on` keeps each aligned column's colour from the lowest K unless `--color` sets that column. The default is `off`. `--greyscale-preview` writes `panel_grey.png` and is off by default.
- The scipy dependency in `pyproject.toml` and `requirements.txt` is now `scipy>=1.9.0`, because clumppling-ilp uses `scipy.optimize.milp`.
- Help and errors are English. `--language zh` selects the previous Chinese text. Column-name defaults are unchanged.
- Implementation is split into modules `io`, `align`, `order`, `report`, `plot_static`, `api`, and `cli`. Outputs are unchanged.
- An --ids line with more than one whitespace-separated token still uses the first token as the ID. qbar warns on stderr with how many lines did that, and shows the first example. Output files are unchanged (584b084).
- A directory given to --q now includes lowercase .q files as well as .Q files. .Q files stay in the same sorted order, and the same file is not added twice (6471e3b).
- Both READMEs state the no-align anchor exception (76c8d62).
- State that core mode needs qmax at both adjacent K (55febd8).
- Document comma and equals limits on group names (76bbd3f).
- List the README options that --help already has (3aca7cd).
- Document the loaded Q value bounds (7ba5f17).
- Document the core-mode purest-person fallback (c1c5b59).
- State that no-align still applies the anchor (a579357).
- Say the align-mode mask is shared by every method (b872c82).
- Dispatch pong and jaccard inside match_next (2ef55fb).
- Update the module docstring to describe all alignment methods (305f5d5).
- Restore the DOI, the hclust method, and the output list in the README (cf69fa0).
- Remove an unused align screenshot, and note that a single-K run does not write align.tsv (e6266aa, GitHub pull request #1).
- Remove the duplicate align section from the README (1d78f6d).
- Point the order-file example at `demo/2448/order.txt` (a5820ea).
- Polish the README and add an order-file example (3bcbd00).
- Rewrite the Chinese README text so readers can follow it. At this commit that text was still `README.md` (2ceb1b7).

### Fixed

- A status-0 clumppling-ilp solution that is not a valid assignment stops with a message that names clumppling-ilp and what was malformed.
- Pearson correlation is 0 when either column is constant. Centering a constant float column is not always an exact zero, so those columns used to score about 1 or about -1 (c25f65f).
- When groups share the highest column mean, the legend keeps the group that appears first in the sample list. An exact tie no longer follows hash order (97bfe75).
- A Q matrix that contains NaN stops with an error instead of being drawn. Inf is still rejected by the range check (b9d8639).
- A one-row Q file stays one row, and a one-column file stays one column. A one-row file used to be read as one column, so each proportion was treated as a different person. A file with one number is one person and K=1 (9b00ec4).
- Drop the deprecated Pillow fromarray mode argument (ff8d660).
- Warn on stderr when a group name is too narrow to draw (abe34ca).
- Do not call a tied or low-confidence column a split (9b023d0).
- Flag low confidence from the printed similarity (2dbabc4).
- Name the Q file when it is not whitespace-separated numbers (19bea3c).
- Exit when an hclust distance is not finite (963295f).
- Remove the undefined c_align name (ab8374f).

## 0.1.0 - 2026-10-11

No git tag exists for 0.1.0. This heading is the initial public commit 58c7a27 (2026-10-11). The commit message is "Initial release of qbar".

### Added

- `qbar.py`, `test_qbar.py`, `requirements.txt`, the `demo/2448` inputs, `demo/README.md`, a Chinese `README.md`, `.gitignore`, and the MIT license (58c7a27).
