# Quantitative Vesicle Analysis v7 — verification

## v7.0.5 · Hierarchy selection with hidden reference data

**All 674 regression tests passed in 233.871 seconds.**

- Step 6 now has **Data selection** for Condition, Condition 2, Time-point, Sub-condition, numeric sub_2/sub_3 and Replicate. The native dialog has per-level and whole-dialog Select all actions, no None action, and prevents unchecking a level's last value. It rejects empty intersections and unavailable saved selections until corrected. Cancel leaves active settings unchanged.
- The synthetic example has **768 measurement rows**. Selecting CAPS, +TEV, FLAG, sub_2 = 1, sub_3 = 1, timepoints 30/60 min and reps 1/2/4 leaves **12 plotted object rows**, six experiment means and **three matched pairs**. Both Initial and Control are hidden.
- The retained Initial references have means **10, 20 and 40** for reps 1, 2 and 4. Normalized means are **2.1, 2.2, 2.4** at 30 min and **3.2, 3.4, 3.8** at 60 min. The selected-control cutoff stays **5**, using all four control replicates; filtering the control pool to reps 1/2/4 would incorrectly produce 4.
- Thirteen new tests cover all seven selection levels, OR/AND behavior, numeric zero and missing metadata, all six hidden normalization-reference levels, unplotted hierarchy cohort matching, missing/excluded references, independent same-number combined replicates, QC/channel/image exclusions, legacy/new replay scope, three figure types, associated statistics/exports, native selection controls, configuration round trips and the CLI.
- Normalization never borrows another biological replicate. Other selected hierarchy values define the reference cohort even when those levels are absent from the x axis. Missing references remain missing. Control cutoffs retain all eligible control rows in the selected channel; QC, review exclusions and image exclusions still apply.
- Comparisons involving explicitly hidden values leave the active multiple-testing family while their definitions stay in the saved configuration. The synthetic example activates one of three saved comparisons, and its Holm family size is one.
- The **27 targeted tests passed** in **5.164 seconds**, including existing normalization checks and five combined synthetic runs. The obsolete source-text assertion requiring plot configuration version 7 was replaced with a real GUI-save/backend-load round trip for the new configuration.
- Source CSV and adjacent synthetic draft-marker bytes were SHA-256 identical before/after GUI preview/export. Original research Results and Step 5 drafts were not accessed. Step 3, Step 4 measurement processing, Step 5, combination logic, flat-field correction and the shared edit canvas are unchanged.
- New saved plots use configuration version 8. The GUI migrates earlier replicate selections to the approved plot-only scope; direct CLI replay of version 1–7 settings retains the old scope. Measurement schema 6.0 and combined-project schema 2 remain unchanged.
- Tested on Windows / Python 3.13 / PyQt6 offscreen, including rendering the native dialog and normalized preview. The Mac launcher remains included; native macOS execution was not tested.

[Machine-readable synthetic evidence](validation/v7/selection-v7.0.5.json) · [Full regression log](validation/v7/regression-v7.0.5.log) · [Targeted regression log](validation/v7/selection-v7.0.5.log)

[Native selection dialog](validation/v7/step6-selection-v7.0.5.png) · [Normalized preview](validation/v7/step6-normalized-preview-v7.0.5.png) · [Synthetic normalized figure](validation/v7/selected-normalized-example-v7.0.5.png)

## v7.0.4 · Step 3 drawing stability and dashed outlines

- Reproduced the v7.0.3 circle-preview crash: a conditional local OpenCV import left the preview's drawing variable unbound. Circle/trace previews now use Qt vector drawing; ellipse mode, its filling/preview paths, and the unused global OpenCV import are removed.
- The fresh **659-test regression suite passed** in **230.055 seconds**. After final pixel-coordinate and trace-state refinements, **40 focused checks passed** in **22.126 seconds**, including 11 Step 3 stability tests. Existing shape bending, movement, save/Enter, overlap rejection, Undo, GUI construction, and preview checks passed.
- Real Qt mouse events on an **81-object synthetic membrane field** exercised the circle preview and modal editor. Saving adds one mask while preserving neighboring IDs. Cancel, failed saves, tiny drags and rejected overlaps preserve the saved TIFF. Undo restores the previous mask and can be saved/reloaded.
- Dashed boundaries use a one-screen-pixel cosmetic pen at 55% opacity. Fill stays at 12%, with separate opacity and hide controls in the overview and shape editor. Zero fill plus hidden boundaries reproduces the underlying image; display-only changes leave mask arrays and saved bytes unchanged. Holes, border contacts and sparse IDs render correctly.
- Pixel selection now uses the pixel-edge coordinate convention, preventing a one-pixel shift at high zoom. An unrelated left click no longer discards a right-click trace. Esc/tool changes cancel unfinished guides. Contour caches refresh after deletion and Undo.
- The first suite attempt encountered a Windows temporary-directory rename permission error in an unchanged calibration test. It passed on retry and in the fresh full run. Offscreen unpressed cursor movement was made deterministic in the tracing test with explicit Qt event dispatch.
- Original research Results and Step 5 draft folders were not opened or written. Scientific processing, Step 5 logic, Step 6 analysis, combined-run logic, schemas, and the shared Step 5 canvas are unchanged.
- Step 6 filtering remains an external interactive proposal, not an application feature in this release. Its controls and responsive layouts passed browser checks at 736, 520 and 320 px, with no JavaScript errors.
- The Mac launcher is retained with executable ZIP permissions. Native macOS execution remains untested.

[Machine-readable evidence](validation/v7/step3-v7.0.4.json) · [Full regression log](validation/v7/regression-v7.0.4.log) · [Final Step 3/GUI checks](validation/v7/step3-v7.0.4.log)

[Step 3 field view](validation/v7/step3-dashed-v7.0.4.png) · [Step 3 shape editor](validation/v7/step3-editor-v7.0.4.png)

## v7.0.3 · Independent replicate numbers and editable S1

- Every source is editable. Removed the repeated “S1 reference values” column; each mapping shows only its recorded value, project value and affected groups/images. Added Replicate coverage to the preview and explicit source-specific biological matching.
- **651 regression tests passed** in 224.956 seconds on Windows / Python 3.13. Ten new tests cover independent same-number repeats, editing S1, source-order invariance, exact-group collision checks, specific matching among up to five sources, invalid/stale matches, numeric replicate filtering, pooled means, paired/unpaired comparisons, reference normalization, and old/new snapshot formats.
- The actual wizard was tested on copies of both user-supplied reviewed runs, with the small extra FLAG source first. Applied the confirmed mappings only to that source: Overnight-beads → FLAG-beads and replicate 1 → 6. The larger source remained unchanged.
- The saved project contains **FLAG 1–6 and DELTA 1–6**, all **1,106 rows**, and the original **136 exclusions**. Scientific columns, QC flags and Step 5 decisions were preserved.
- The extra FLAG 6 and existing DELTA 6 have distinct analysis identities. A diagnostic paired comparison retains only the existing within-source matches 1–5 and reports both sixth repeats as unmatched. This test does not assert that the first five repeats are biologically paired. A diagnostic Welch comparison includes six eligible repeats on each side.
- Cross-source reference normalization does not borrow DELTA 6 as FLAG 6's baseline. Selecting numeric replicate 6 retains both independent repeats. Reversing source order preserves means and numerical comparison results.
- The project was saved, reopened, exported in all three figure types, and reopened again. File inventories and SHA-256 checks verified **939 original files unchanged** (652 Results files and 287 adjacent draft files). Source copies were also unchanged.
- New combined-project schema 2 seals analysis identities in the snapshot and records assignments/matches in its JSON audit. Version 1 projects remain readable. Measurement schema 6.0 and Step 5 draft identity are unchanged.
- The Mac launcher is included with executable ZIP permission. Native macOS execution remains untested.

[Machine-readable evidence](validation/v7/combine-replicates-v7.0.3.json) · [Regression log](validation/v7/regression-v7.0.3.log)

## v7.0.2 · Mac launcher packaging update

Added **Launch Quantitative Vesicle Analysis.command**, with LF line endings and Unix executable permission in the ZIP. It anchors to its own application folder, checks existing Python environments, supports an optional explicit interpreter path, and preserves startup error output. It does not install packages or modify Results or drafts.

Bash syntax checking and **10 launcher smoke checks passed** using stub interpreters: local environment preference, Conda fallback, quoted paths containing spaces/apostrophes/shell metacharacters, saved interpreter paths with CRLF or without a final newline, explicit override precedence, invalid paths, missing dependencies, empty configuration, missing GUI files, and nonzero application exit codes. These checks ran under Bash 5.3 on Windows; the launcher uses syntax supported by macOS Bash 3.2. Native Finder/macOS execution remains untested. The previous 641-test application regression result is unchanged; no application Python files changed in this packaging update.

[Launcher test evidence](validation/v7/mac-launcher-v7.0.2.json)

## v7.0.2 · Reviewed runs and system metadata

- Reproduced the reported error on a copy of the larger CS-FLAG bead run: v7.0.1 accepts its intact Windows folder, but reports "Geometry artifact is missing or changed: Corrections/desktop.ini" when that Windows sidecar is absent.
- Patched loading, measurement publication, reviewed-run publication and retained-stage recovery to exclude only recognized OS metadata. The original manifest bytes and Step 5 draft lookup identity remain unchanged.
- **641 regression tests passed** in 224.088 seconds on Windows / Python 3.13, including 10 new metadata tests. Coverage includes missing/changed sidecars in historical manifests, new Step 4 publications, Step 5 publication and recovery, binary AppleDouble JSON/CSV files, two to five synthetic sources, both path syntaxes, and continued rejection of invalid paths or missing/changed scientific files.
- The actual combine wizard accepted copies of both supplied Results folders (1,027 and 79 rows), created a standalone project with **1,106 rows and 136 exclusions**, opened it in Step 6, exported all three figure types, and reopened it. Scientific columns and Step 5 decisions matched their sources exactly.
- The test project assigns S2 replicate 1 to 7 only to exercise the workflow without reusing a replicate ID. It retains both original condition names. This is a test fixture, not a biological mapping recommendation; users still review condition names and replicate correspondence in the wizard.
- A real correction NPZ was deliberately changed and then removed on the test copy. Both cases were blocked; the artifact was restored after each check.
- File inventories and SHA-256 checks verified all **939 original files** unchanged: 652 files across the two Results folders and 287 adjacent draft files. The source copies were unchanged after the wizard/export/tamper tests as well, apart from the two deliberate OS metadata changes used to reproduce the issue before testing.
- No dependency or measurement-schema change. The cross-platform failure was simulated on Windows; native macOS execution was not tested.

[Machine-readable evidence](validation/v7/merge-v7.0.2.json) · [Regression log](validation/v7/regression-v7.0.2.log)

## v7.0.1 · Step 6 normalization

All 51 targeted tests passed on Windows (offscreen Qt), including comparisons, Mean bars, SuperPlots, five-source combined projects, and v7 replicate filters. The synthetic time-course tests compared fold changes with independently calculated per-condition, per-replicate ratios and verified paired t-test results. The exported normalization CSV, statistics JSON and SVG agreed with the preview for the selected replicates. Missing and zero baselines excluded only the affected matches; the existing condition-normalization checks still passed.

## v7.0.0 · full release

Tested on Windows, using the existing scientific Python environment and PyQt6 offscreen. This is a source release. The Windows test did not exercise a live microscope acquisition, a new Cellpose GPU inference, or a native macOS session.

| Check | Result |
|---|---|
| Desktop, numerical and compatibility regression suite | 627/627 passed. The final focused run was 5/5, including one additional path-entry/morphology regression. |
| Shared fluorescein reference | Corrected two synthetic fluorescence channels with the same field. Replacing the specimen image did not change the calibration. DIC matched byte for byte; missing and digitally clipped reference inputs were rejected. |
| Step 3 editing | Mouse events exercised rim bending, internal movement, undo and Return to save. Saved labels were reread from TIFF. Cancel and overlap rejection preserved the previous mask and neighboring IDs. |
| Step 5 review | Both native and aligned edge flags produced default exclusions, including rows with no value. Bulk Enter retained them. An individual validation survived reopening/publication without fabricating a missing number. |
| Crowded labels | The rendered 38-object SUPER field was checked pixel by pixel: outside and selected-only labels left protected membrane pixels unchanged. |
| Step 6 subset | Combined five synthetic reviewed runs, selected reps 1, 2 and 4, checked the control median, exported source values and experiment means, and checked both raw and normalized paired tests. Three matched pairs fell to two when one condition lacked rep4. |
| Reviewed field, opening and publication | The isolated copy of the 561-nm rep1 field reopened its existing Step 5 draft. Objects 16 and 17 had **two pixels overlapping a stale outline, zero between their final outlines**. Both edit orders gave identical structural and measurement labels and preserved all 25 memberships. An introduced seven-pixel overlap blocked both review and publication. |
| Reviewed field, Step 3 through plotting | In a second disposable copy, editing mask 16 left every other mask unchanged. Step 4 produced 25 rows without retired columns. Step 6 selected 561, and all three fitted previews opened with rep1 selected. |
| Data integrity | Before/after SHA-256 inventories matched all **232 Results files and 313 draft files** in the isolated fixture. The experimental source folders were never used as output. |

[Step 3 screenshot](validation/v7/step3-mask-editor.png) · [Step 5 screenshot](validation/v7/step5-review.png) · [Machine-readable record](validation/v7/verification.json)

To run the desktop and synthetic tests in the release directory: `python run_regression_tests.py`. The synthetic screenshots can be regenerated with `python validation/v7/capture_views.py`. Experimental images and drafts are not included in the distribution.
