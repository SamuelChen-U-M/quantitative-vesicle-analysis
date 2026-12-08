# Plate-reader replicate measurements in Step 6

Open **Step 6 → Import replicate data…**. No Results directory is required.
This window uses the same mean-bar renderer, replicate symbols, compact column
spacing, axes and paired-test implementation as the image-analysis mean bars.
It does not read or publish Step 5 decisions.

## Input

Use **Save CSV template…**, or start with `examples/replicate_template.csv`.
Excel can edit this CSV or save it as an `.xlsx` workbook. The first row is:

| Replicate | Condition A | Condition B | Condition C |
| --- | --- | --- | --- |
| 1 | your value | your value | your value |
| 2 | your value | your value | your value |

Rename the condition headers and fill in one numeric measurement per replicate
and condition. The provided blank template has seven replicate rows; add more
rows or condition columns as needed. Do not add titles or notes above the header.
For Excel files, select the data worksheet when prompted.

- A row represents the same biological preparation across the conditions being
  compared. Replicate identifiers must be unique; `1` and `rep1` identify the
  same replicate. Imported display labels use the `rep` prefix.
- Values are already replicate-level measurements. Do not enter technical wells
  as separate biological replicates. Average technical wells beforehand if
  that is your experimental design.
- Blank cells remain missing. Zero is a valid measurement. Text, nonfinite
  values, duplicated identifiers and empty conditions are rejected.
- Paste Excel formulas as values before import, so stale cached formula results
  cannot silently enter the analysis. The importer does not calculate formulas.
- `examples/synthetic_replicates.csv` is an explicitly synthetic three-condition,
  seven-replicate example. Do not use those values as experimental data.

## Plot and comparisons

The **Imported data** tab previews the accepted values. **Appearance** provides
title, axis labels, Y limits, tick interval, bar width/opacity, marker spacing,
marker size, log axis, legend/count visibility and SD or SEM error bars.
The window initially borrows applicable bar/figure appearance from Step 6,
but clears old axis limits, titles, normalization and image-data filters.
Bar heights are arithmetic means of the available independent replicate values,
with equal weight per replicate. SD uses the sample standard deviation; SEM is
SD divided by the square root of the number of available replicates. A condition
with one value has no error interval. Counts describe replicates, not objects.

In **Paired comparisons**, check the comparisons that belong to your planned
testing family. None are preselected. The software runs two-sided paired t-tests
on the matching replicate IDs and applies Holm correction over the selected
comparisons. Each comparison reports its actual number of complete pairs.
Missing values are never imputed. A test with fewer than two complete pairs or
zero variance of paired differences is reported as not testable. Bars can
include values without a counterpart; tests use only complete pairs.
Non-testable planned comparisons remain in the Holm family, following the
existing Step 6 policy. Interpretation depends on an appropriate experimental
pairing and the assumptions of a paired t-test for the replicate differences.

For three complete conditions with seven rows, each bar has **n = 7** and each
selected comparison has **7 pairs**, not 21 independent replicates.

## Export and provenance

**Export figure and data…** creates a new timestamped subfolder under the folder
you choose. It contains SVG, PDF and PNG figures; replicate values and bar
summary CSVs; a comparison CSV when tests were selected; and `analysis.json`.
The JSON includes input values, missing cells, source path and SHA-256, worksheet,
plot settings, selected comparisons and software version. SVG remains vector
artwork with editable text and the existing black axes.

The import window has no automatic normalization or control-cutoff feature.
Supply the intended replicate measurements, including any experimental baseline
correction, explicitly. Image-analysis settings never silently transform them.
Source Excel/CSV files, image Results and Step 5 drafts are unchanged.

## v7.0.7 validation

44 focused tests passed, covering the new CSV/XLSX importer, existing mean-bar
and SuperPlot rendering, normalization and paired statistics. A synthetic
3-condition × 7-replicate dataset reproduced SciPy paired t-tests and an
independent Holm calculation, with SD and SEM checked against NumPy. Missing
cells reduced only the applicable paired sample size; invalid cells were rejected.
An offscreen Qt smoke test verified the dialog, invalid-axis recovery and the
Step 6 entry point without Results. SVG/PDF/PNG and audit exports were generated.
macOS execution was not tested in this Windows environment.
