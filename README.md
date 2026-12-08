# Quantitative Vesicle Analysis v7.0.8

A desktop GUI and command-line pipeline for quantifying fluorescence in giant unilamellar vesicles (GUVs) from microscope images. It segments vesicles with Cellpose on a structural channel, supports manual mask review and correction, measures membrane, lumen and local-background intensity in a separate quantified channel, and produces per-replicate statistics and publication-ready plots (SVG/PDF). See [Install and run](#install-and-run) to get started and [Methods](Methods_image_analysis.md) for a methods-section template.

## What's new

**v7.0.8 — Editable log-axis exports.** Fixes oversized hidden bars in SVG/PDF files that prevented moving them in Illustrator. Re-export affected plots with this version. See [release notes](UPDATE_V7_0_8.md).

**v7.0.7 — Import replicate data.** Step 6 can plot already summarized plate-reader measurements from Excel or CSV using the normal mean-bar renderer. See [replicate import instructions](REPLICATE_IMPORT.md). Includes paired comparisons with Holm correction, SD/SEM, editable axes, and vector exports. No Results folder is required.

**v7.0.6 — Closer columns for Bars + experiment means.** In Step 6, leave the shared Plot size width on Auto for the compact layout. With standard bar settings, each bar fills about 55% of the distance to the next column in the same hierarchy group. An explicit plot width takes precedence. The x and y axes export as individual black SVG paths. Y-axis ticks are black and tick numbers export as editable text.

**v7.0.5 — Step 6 data selection with hidden references retained.** Open **Data → Data selection** (the former Replicates button). Select Condition, Condition 2, Time-point, Sub-condition, numeric sub_2/sub_3 and Replicate values. Values within a level use OR; levels combine with AND. Use **Select all** for the current level or **Select all levels**. There is no None button, and the last checked value cannot be unchecked. Apply is disabled for a combination with no rows. Cancel leaves the active selection unchanged.

The selection limits every Step 6 figure and its associated statistics and data exports. It does not change measurements or Step 5 decisions. Normalization can use a hidden reference value (for example Initial while plotting only 30 min and 60 min). Other selected hierarchy values still define the normalization cohort, including levels omitted from the x axis; other plotted levels and biological replicate identities must match. Unrelated replicates never supply a missing baseline. Control cutoffs use all eligible rows of the chosen control condition in the selected fluorescence channel, including unselected timepoints and replicates. QC, explicit image exclusions and Step 5 exclusions continue to apply to both reference paths.

Comparisons involving explicitly hidden hierarchy values are inactive and do not enter the multiple-testing family; their definitions remain saved so selecting those groups again restores them. Missing measurements/QC within a selected group are still reported by the existing comparison policy. Normalization exports include the matched reference mean, reference object/image counts, and whether the reference column was hidden.

Selection settings are saved in **plot configuration version 8**, readable by v7.0.5 or later. Opening an older configuration in this GUI imports its selected replicate numbers into the new selector and uses the new reference policy. Direct command-line replay of a version 1–7 configuration keeps its original replicate-filter scope; a version 8 configuration replays the new policy. The measurement and combined-project schemas are unchanged.

**v7.0.4 — Step 3 circle crash fix and clearer mask boundaries.** Fixed the crash while dragging an Add circle preview. Release the mouse to open the shape editor, drag the rim or interior, and press Enter to save; Cancel keeps the original mask. Ellipse mode and its drawing code have been removed. Esc discards an unfinished circle or trace.

Step 3 now separates **Mask tools**, **Mask display**, and **Finish verification**. Dashed boundaries stay one screen pixel wide when zoomed; both the field view and shape editor offer opacity and hide controls. Fill opacity is independent of boundary opacity. Existing object IDs, overlap checks, atomic saving, and Undo are retained. Mouse-interaction failures are reported in the status line instead of escaping the Qt event callback.

**v7.0.3 — combine independent replicates without false pairing.** Every source, including S1, now has an editable tab. S1/S2 are folder-order labels, not replicate numbers. Recorded value → Project value changes only matching rows in that source; the table shows the affected groups and images.

For the extra FLAG run, change its Condition from **Overnight-beads → FLAG-beads** and its Replicate from **1 → 6**, leaving the larger source unchanged. This gives FLAG 1–6 and DELTA 1–6. Leave **Biological matching** at **Independent of earlier sources**: these two sixth repeats are independent. Either folder may be added first.

The same project number may appear in different hierarchy groups without implying a biological match. Such repeats have separate analysis identities, shown as **rep6 (S1)** and **rep6 (S2)** when needed in legends and exports. Means, paired tests and within-replicate normalization use those identities, so one independent repeat cannot supply another's baseline. Numeric replicate selection applies to the displayed number in the plotting selection; selecting 6 includes both independent sixth repeats. Biological identities still govern matching, and unselected controls remain eligible.

Only select **Same repeat as S…** for a known biological match. Matching is chosen on the later source's tab and names the specific earlier source/recorded repeat. Existing matching within a source is preserved; source-local numbering by itself is not new evidence that those samples are biologically paired. The paired-test export lists unmatched repeats; the unpaired/Welch option uses all eligible repeats on each side.

Reusing a number within the exact same full hierarchy group requires another number or an explicit biological match. The preview's **Replicate coverage** tab shows project groups, numbers, analysis identities, source and counts. All mappings and explicit matches are recorded in **combined_project.json**. New combined projects use schema 2 and need v7.0.3 or later; older projects remain readable with their recorded decisions. Recreate an older combined project if its biological matching was chosen incorrectly.

**v7.0.2 — combine reviewed runs across Windows and macOS.** Fixed the false “Geometry artifact is missing or changed: Corrections/desktop.ini” error. Older publications sometimes listed Windows folder settings as geometry. Readers now ignore only recognized system sidecars (desktop.ini, Thumbs.db, .DS_Store, and AppleDouble ._* files). Measurements, outlines, correction arrays and review audits still require their recorded hashes. New publications omit these sidecars from the geometry manifest; saved drafts and source Results are never rewritten by loading or combining.

Install this release in its own folder and open the same reviewed Results folders in Step 6. No remeasurement, republishing, or manual deletion of desktop.ini is needed. A working v7 Python environment can run this release without reinstalling dependencies. Check that the window title shows **v7.0.8**.

**Opening a reviewed run:** open the same Results folder in Step 5 and keep its adjacent hidden draft folder in place. V7 reads existing outlines and decisions without converting the draft. Publish writes a separate revision. Install v7 alongside v6 rather than copying files over the old installation.

- **Step 1 — illumination.** Off by default. Enable only with a separate fluorescein reference set. The same correction is applied to all fluorescence channels; DIC remains raw. See [Flat-field correction](#flat-field-correction-optional-non-destructive).
- **Step 3 — segmentation.** Select **Add circle**, then drag from centre to rim. To adjust a Cellpose mask, click **Edit outline** and the mask, or choose its object ID. Drag the cyan rim to bend it, or the interior to move it. Choose a reach; Undo drag or Cancel leaves the saved mask intact. **Save mask (Enter)** writes the working segmentation and keeps an existing ID. Mask fill defaults to 12%. Boundaries are thin dashed lines at 55% opacity; change Outline opacity, uncheck Dashed outlines, or hide the whole overlay. At 0% fill, only enabled outlines remain. Display controls never alter saved mask pixels.
- **Step 4 — measurement.** GLCM texture, LoG speckles and the optional uncorrected v3 columns are retired. Aggregate detection for local background remains available. Historical CSVs retain their values.
- **Step 5 — review.** A vesicle touching the image edge in its segmentation or aligned fluorescence mask starts as **× Excluded** (purple), even when its metric is missing. **○ Ready** is pale blue-grey. Bulk Enter keeps exclusions. Use **Validate in all metrics** to override one; validation cannot create an undefined measurement. Green **Publish reviewed run** creates the new revision; blue **Continue to plotting** becomes available when there are no unpublished changes.
- **Step 6 — data selection.** Open single or combined Results, choose a fluorescence channel and click **Data selection**. Choose hierarchy values and replicate IDs for plots, associated statistics and exports. Hidden normalization references and controls remain eligible under the policies above. Selection settings are saved with the figure configuration. Segmentation-only Results retain a separate morphology view. Combining two to five reviewed runs preserves source folders and writes a readable mapping audit.

**Step 6 — normalize to a time point (v7.0.1).** In **Figure → Mean bars**, turn on **Normalize to reference within each replicate**. Choose **Time-point** as the reference level, then select your baseline (for example **Before** or **0 min**). If the level is marked **not plotted**, click **Add Time-point to plot hierarchy**. This adds a shared x-axis row; the normalization itself applies only to Mean bars and their tests. You may use Condition, Condition 2, Time-point, Sub-condition, sub_2 or sub_3, including their custom names. Replicate remains the matching unit.

Keep Condition or other groups you want to keep separate in the plot hierarchy. With Condition and Time-point plotted, rep2’s After mean is divided by rep2’s Before mean in that same condition. A valid baseline plots at 1. If the matching baseline is missing, nonfinite or not positive, that replicate/group has no normalized value; the normalization CSV records why. If the baseline has no eligible data anywhere, the preview asks you to select another reference. Existing condition normalization continues to match within time point.

Existing object IDs, measurement schema, plot configurations, command filenames, and draft lookup keys are retained.

[Validation results and screenshots](VALIDATION_V7.md)

## Install and run

Use a compatible Python 3 scientific environment (v7 tested on Windows with Python 3.13). Installation pulls in PyTorch and Cellpose,
so allow 5-15 minutes and a few GB.

### Windows

Double-click, in this order:

| File | What it does |
|---|---|
| `setup_windows.bat` | Once. Creates `.venv` beside these scripts and installs everything. |
| `launch_vesicle_analysis.bat` | Every time. Starts the application. |
| `launch_with_console.bat` | Use instead when it will not start - keeps errors on screen. |
| `run_tests_windows.bat` | Confirms the measurement path is correct on this PC. |
| `run_pipeline_windows.bat` | Headless. Drag a config `.json` onto it, or run it once with no argument to get an example. |
| `enable_gpu_windows.bat` | Only if you have an NVIDIA GPU. See below. |

**NVIDIA GPU on Windows.** `pip install cellpose` pulls the **CPU-only** build of
PyTorch, because the CUDA builds live on a separate package index. Cellpose then
falls back to the CPU silently even with "Use GPU" ticked, and segmentation takes
roughly 30-60 seconds per image instead of 1-3. `setup_windows.bat` now detects
this and says so; `enable_gpu_windows.bat` swaps in the matching CUDA build. The
give-away in the Tab 2 log is the per-image time next to the progress bar.

The batch files anchor to their own folder, so the install may live anywhere,
including a path with spaces. From Command Prompt instead:

```bat
cd /d "C:\path\to\Quantitative_Vesicle_Analysis_v7.0.8"
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe vesicle_analysis_gui.py
```

If Python is missing, install it from python.org and tick **Add python.exe to
PATH** in the installer.

### macOS: double-click launcher

Double-click **Launch Quantitative Vesicle Analysis.command** in Finder. Keep it in this folder beside the Python scripts. It opens Terminal, checks for a compatible Python environment and starts this copy of the application. You can move the whole folder; paths containing spaces work.

The launcher first uses an explicit interpreter selection, if configured. Otherwise it checks this folder's **.venv**, the active Conda environment, common Miniforge/Miniconda/Anaconda locations (including **~/miniforge3/bin/python3.12**), Homebrew and Python on PATH. It prints the chosen Python and application folder. A startup error stays visible; the launcher does not install or update packages automatically.

For a different existing environment, create **mac_python_path.txt** beside the launcher. Its first line must be the full path to the Python executable, without quotes, for example:

```text
/Users/yourname/miniforge3/envs/vesicles/bin/python
```

An explicit choice is used as given; if it is broken, the launcher reports the error. From Terminal, the **QVA_PYTHON** environment variable overrides that optional file. To use automatic detection again, remove the optional file and unset QVA_PYTHON if you set it.

The release ZIP records executable permission for the launcher. If a sync/copy tool drops that permission, open Terminal in this folder and run:

```bash
chmod +x "Launch Quantitative Vesicle Analysis.command"
```

### macOS and Linux: first-time setup or manual launch

```bash
cd /path/to/Quantitative_Vesicle_Analysis_v7.0.8
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python check_dependencies.py
python vesicle_analysis_gui.py
```

On macOS, if you get "Python is not installed as a framework", launch with
`pythonw vesicle_analysis_gui.py`.

### Headless, any platform

```bash
python run_pipeline.py --write-example-config experiment.json
python run_pipeline.py --config experiment.json
```

Each backend is also a standalone script: `preprocess_flatfield.py`,
`measure_vesicles.py`, `compute_ratio_summary.py`. Every one prints a full
`--help`.

---

## The measurement model

### Compartments

Regions are derived from each actual mask, and every width is **physical**, so
the same band is sampled at any magnification:

```
        ┌─ outside annulus ──────── local background (median), excludes every
        │                           other object and a clearance around it
        ├─ gap
        ├─ membrane band ────────── straddles the contour, ± half-width
   ─────┼─ contour ──────────────── radial profiles are sampled along the normal
        ├─ membrane band
        ├─ lumen guard band ─────── keeps membrane PSF bleed out of the lumen
        └─ lumen
```

Defaults (µm): membrane half-width 0.47, lumen gap 0.47, outside gap 0.47,
annulus width 1.17, neighbour clearance 0.70. At 0.233 µm/px these are 2, 2, 2,
5 and 3 px. Set the membrane half-width near your optical resolution; the guard
band should be at least twice the PSF sigma. Measured on synthetic GUVs whose
true lumen signal is zero, the default 0.47 um guard band leaves 0.00% residual
membrane bleed at a PSF sigma of 0.5 px, 0.05% at 1.0 px and 2.18% at 1.5 px; a
diffraction-limited confocal at 561 nm / NA 1.4 is sigma ~0.37 px at 0.233 um/px.
Removing the guard band entirely costs 33% of the lumen value at sigma 1.5 px.

**Known limitation: enrichment is biased low for small vesicles.** On identical
synthetic composition the profile enrichment reads ~6.4 below about 7 um diameter
and 7.1-7.4 above about 11 um. The spread is 15% across 4.7-28 um but only 5%
among vesicles above 11 um, and reducing `--profile-extent-um` does not remove it.
Plot `equivalent_diameter_um` against enrichment and check for a residual slope
before comparing conditions whose size distributions differ.

### Two membrane estimates, always both written

**Radial profile (default).** At every contour point an intensity profile is
sampled along the outward normal. The peak (sub-pixel refined) and the
background-corrected integral are reported. The integral is the closest
available proxy for membrane content per unit length, because convolution with
the point-spread function preserves an integral.

**Band mean.** The v3-style mean over the membrane band, kept for comparison.

**What the profile actually buys you, measured.** Its real advantage is
insensitivity to the sampling width you choose: across membrane half-widths of
0.35-0.93 um the profile integral's enrichment varies 2.7%, while a band mean
dilutes as the band widens by construction. It also preserves an integral under
PSF convolution, which a mean does not.

It is *not* a fix for size dependence. On synthetic GUVs of identical
composition and diameter 11.6-28 um, profile and band mean are equally stable
(4.9% vs 4.7% at PSF sigma 0.5 px; 3.5% vs 3.7% at sigma 1.5 px). Below about
7 um both read ~13% low - see the known limitation above. Report
`equivalent_diameter_um` alongside enrichment and check for a residual size
correlation before comparing conditions.

### Two reference levels, used for different purposes

**`local_background`** — the median of this vesicle's own annulus. Subtracted
when asking how much material sits on or in *this* vesicle above its
surroundings. The detector pedestal cancels in every such difference, so
`membrane_enrichment_ratio`, the `*_excess_over_outside` and `*_contrast_snr`
columns are valid whether or not you know the pedestal.

**`camera_offset`** — the additive detector pedestal. Needed only for the
`*_to_outside_ratio` columns, which are concentration ratios against the external
solution. It **cannot** be estimated from an image whose medium carries
fluorophore, so it comes from `--camera-offset`, from dark frames via the
flat-field manifest, or from `--estimate-camera-offset` when the medium is
dye-free. With none of those it is taken as zero and every row records
`camera_offset_known = False`.

### Quality control is enforced

Step 4 flags edge contact, fragmentation, insufficient compartments, an
obstructed annulus or membrane, an unreliable profile, low circularity, high
aspect ratio, clipping, and low lumen SNR. **Step 6 excludes flagged vesicles by
default** and reports how many it removed. v3 computed all of these flags and
never read them.

**Step 5 and Step 6 use the same review decisions.** On the main review image, use the status legend to distinguish Ready, Excluded, Warning, Failed, Validated, Accepted and Pending. In Advanced review the green/red outlines refer to the chosen numerical threshold, blue to enforced QC and yellow to unavailable values. You can tolerate ordinary QC flags in Advanced review. A purple × Excluded object stays excluded even with general QC filtering off; use its individual Validate action to restore it. A missing measurement stays missing.

### Statistics

The experimental unit is the replicate, not the vesicle. Step 6 reports a
per-replicate mean with SEM, overlays the individual replicate values on the
bars, and gives every pooled proportion a Wilson confidence interval. It also
writes a per-image CSV and, by default, a cumulative-distribution figure —
dichotomising a continuous metric at one cut discards most of its information.

`--control-condition` sets the threshold from a percentile of the negative
control, so the cut is not chosen by eye on the same data it scores.

### Figures

Two are written per run, plus an opt-in third.

**Bar chart** - percentage crossing the threshold. Colour identifies the
datapoint series against a legend, conditions sit on the x axis, every bar is
directly labelled, and individual replicate values ride on top of the bar.

**Distribution** - violin (shape) + box (median and quartiles) + one point per
vesicle, on **exactly the columns of the bar chart**, in the same order with the
same label table and the same colours. This is the figure that shows whether a
difference in percentage comes from a shifted distribution, a longer tail, or a
single replicate carrying the result.

It has its own box in Step 6 and its own live preview: the *Preview* dropdown
above the figure switches the panel between the bar chart and the distribution,
both drawn by the same code that writes the files. Its own controls are

* **Y axis label** and an explicit **Y range** (either end may be left on auto).
  Without a fixed range, one long-tailed column decides the scale for all of
  them and the differences worth presenting compress into a sliver.
* **Log scale**, for ratio metrics with a long upper tail. Zero and negative
  values cannot be drawn on a log axis and are left out; a y limit that is not
  positive is ignored rather than blanking the panel.
* **Which elements to draw**: violin, box, vesicle points, threshold line.
* **Violin width and opacity, box width, point size, point opacity**, and a
  **cap on points per column** - a populous column drawn in full is a solid
  block, so above the cap a random sample is drawn while the violin and box
  still use every vesicle. The sample and the jitter are seeded, so the preview
  and the saved file are identical.

All of it is stored in the figure config, so a saved figure redraws exactly.
On the command line, `--distribution-log-scale`, `--distribution-y-min` and
`--distribution-y-max` override what a `--plot-config` carries.

**ECDF** (`--plot-ecdf`) - the cumulative distribution, no binning.

**The numbers behind the distribution.** *Distribution statistics CSV* writes one
row per plotted column: n, mean, SD, the pooled-vesicle SEM, geometric mean and
geometric SD, min/max, p5/p10/Q1/median/Q3/p90/p95, the IQR, the box-plot
whisker ends and the count of points beyond them. The whisker columns follow
matplotlib's own convention exactly (the most extreme point still inside
Q1-1.5*IQR .. Q3+1.5*IQR), so the box can be reconstructed from the CSV alone.
Statistics are computed from exactly the vesicles the violin and box were drawn
from, including the log-axis exclusion of non-positive values, which is counted
in `n_excluded_non_positive`. Geometric statistics are left blank when any value
is at or below zero rather than being computed over the positive subset.

`sem_vesicles` is named to be unmistakable: it is the standard error of the
pooled vesicles and describes how precisely this sample was measured, not how
reproducible the biology is. The replicate-level error that belongs on a figure
is `replicate_sem` in the summary CSV.

*Per-vesicle values CSV* (off by default, since it is one row per vesicle)
writes the plotted values in long format with their column, label-table values,
replicate and image - enough to re-plot the distribution elsewhere without
re-running Step 4. It joins the statistics table on `column`.

**Bar chart with a label table** - the Step 6 default. One bar per combination
of the chosen hierarchy levels, named by a merged table beneath the axis instead
of a legend. See the figure builder below.

Bar and group order is set in Step 6, or on the command line by
`--condition-order` and `--datapoint-order`, which override it. Names you leave
out follow in natural order, so adding a condition never drops it from a figure.

**Layout.** Figure geometry is computed in inches: the plotting area gets a
guaranteed size and the legend widens the figure rather than eating into it, so
long condition names never squeeze the chart into a sliver. Category labels wrap
to their slot and rotate when they still will not fit, and the condition is
named only where it changes rather than repeated on every tick.

`--bar-layout` chooses between two bar arrangements. `grouped` nests datapoints
inside conditions and suits a full condition x datapoint grid. `flat` gives every
combination that has data its own slot, which is right when the grid is sparse -
eight arms spread over a 2x8 grid is three-quarters empty in grouped form and the
bars end up hairlines. `auto` (default) picks by how full the grid is and says
which it chose.

The categorical palette is fixed, assigned in order and never cycled, and is
validated for colour-vision deficiency on a light surface (worst adjacent pair
dE 9.1, normal-vision floor 19.6). Overlapping scatter needs every pair
separable rather than just neighbours, which caps the replicate colours at four;
marker shape carries identity alongside colour, and a fifth replicate folds into
one neutral "other" entry rather than reusing a hue.

---

## The experiment hierarchy

Images carry eight ordered levels:

    Condition -> Condition 2 -> Time-point -> Sub-condition -> sub_2 -> sub_3 -> Replicate -> Image

### Step 1 - where each level comes from

**Subfolder layers.** Up to three layers of folders may sit between your data
folder and the images, and each layer carries one level. Choosing a data folder
detects the depth automatically; the *Subfolder layers* box overrides it. Each
layer gets its own picker offering **Condition 1**, **Condition 2** and
**Time-point**, and the three pickers always hold distinct roles — which is what
caps the scheme at two condition layers. So with two layers,
`<data>/CAPS_deltaCCS-SBP/2hr` reads `CAPS_deltaCCS-SBP` as the layer-1 role and
`2hr` as the layer-2 role.

Roles are read from the data folder **inward**, so an image sitting one layer
shallower than its neighbours keeps the layers it does have and leaves the rest
unfilled, rather than shifting every role along. Folders deeper than the
configured layer count are ignored.

Any role no layer supplies takes one shared value that applies to every image in
the session; its box appears only while that role is uncovered. Left blank, the
level falls back to `No condition`, `No condition 2` or `No time-point`. Condition
1 is the only one the copy step insists on, since every later grouping keys on it.

The filename supplies the rest:

* a terminal wavelength token - `405`, `488`, `561`, `640` or `DIC`, optionally
  preceded by a `w<digit>` channel index;
* one to three integers before it, separated by `.`, `_` or `-`. One integer is
  the image number; two are `sub_2` and the image; three assign two **unique**
  roles from {Replicate, sub_2, sub_3} to the first two, with the last always the
  image. An unselected Replicate defaults to 1; an unselected sub-level is absent;
* whatever text precedes the identifiers is the sub-condition. It may contain
  dots, so `Post.3.24hr_5_w2640.tif` keeps `Post.3.24hr` intact.

Files are renamed to
`Condition[_Condition 2][_Time-point][_Sub-condition][_sub_2][_sub_3]_rep<n>_<image>`, with
every component made safe for Windows, macOS and Linux (including reserved device
names). A time-point that is the single shared constant is left out, since a
constant cannot distinguish two files. So `EXP/3.3-5_w1561.tif` becomes
`EXP_3_rep3_5.tif`.

**Name your levels.** `Condition 2`, `sub_2` and `sub_3` are placeholders. Typing
real names for them in Step 1 - "Batch", "Donor", "Salt" - carries those names into the Step 4
table headers, the Step 6 x-axis picker, and the figure legend heading, so nothing
downstream says "sub_2".

**Nothing is copied until every check passes.** Files are copied, never moved, and
the copy is refused if two source images would land on the same saved name (the
message names the offending files), or if the segmentation channel and any
selected signal channel do not resolve to an identical set of images. Output goes
to a sibling `<input>_quantification/` holding `Segmentation/`, `Signal/<channel>/`,
`Masks/`, `Results/` and `experiment_manifest.json`.

**A single odd filename no longer blocks the import.** Unparseable names appear in
the preview table in red. Type values straight into their cells to correct them - a
wavelength and an image number are enough to rescue a file - or continue and leave
them out. Corrections apply per file, are stored in the manifest, and never rename
anything on disk. *Clear Manual Corrections* discards them. For wholly different
notation, a custom regex with named groups (`sub_2`, `replicate`, `image_number`,
...) replaces the built-in grammar, and *Allow letters in sub-levels* accepts `A`,
`B` or `2x` where the strict grammar wants digits.

### Step 1 - two naming systems: Confocal and Cytation 5

The *Naming System* box at the top of Step 1 chooses how file names are read.
The two systems are fully separate - each has its own parser, channel names,
level names and settings, and switching back restores the other exactly as it
was left. Everything described above is the **Confocal** system.

**Cytation 5 (Gen5)** reads the names Gen5 writes automatically:

    B4_01_1_12_RFP_001.tif
    B4   well           01   read step (which imaging step of the protocol)
    1    channel number 12   image number (field of view within the well)
    RFP  channel name   001  time point (kinetic read index; 001 for an end-point read)

Gen5 documents this under Help -> "Image File Naming Convention"; it is not in
the public instrument manuals. Each field is parsed into its own slot.

*Channel names* default to DAPI, GFP, RFP and CY5 and can be added to or renamed
in Step 1, since Gen5 lets each protocol name its channels. Matching ignores
case, spaces and underscores, so `Cy5` in a file lands in the `CY5` folder.

*Condition and replicate come from a plate map*, because a well ID says where an
image came from, not what it is. Type or paste it into the 384-well (or 96-well)
grid in Step 1 - Ctrl/Cmd+V takes a block copied straight from Excel - or import
the Excel template (`New Excel Template...` writes a fresh one; `plate_template.py`
does the same from the command line) or a CSV of `Well, Condition, Condition 2,
Replicate`. Wells with images but no mapping are shown in red in the grid and in
the preview, and are skipped unless fixed.

Wells with the same condition and **different** replicate numbers are
independent replicates. Wells with the same condition **and** the same
replicate number are pooled as one replicate - use that for technical wells of a
single preparation.

*What reaches Steps 2-6.* Records fill the same fields the confocal system fills,
so no later step knows or cares which system produced them:

| Hierarchy slot | Cytation 5 source |
|---|---|
| Condition, Condition 2 | plate map |
| Replicate | plate map |
| Time point | Gen5 time point, only when it varies across the folder |
| Read step (`sub_2`) | Gen5 read step, only when it varies across the folder |
| Well (`sub_3`) | only when *Also keep Well as a grouping level* is ticked |
| Image | Gen5 image number |
| Wavelength | Gen5 channel name |

A read step or time point that is the same on every image carries no information
and is left out rather than adding a constant level everywhere. The well is
**always** in the saved file name (`CAPS_B4_rep1_12.tif`), so every measurement
row traces back to its well whether or not the well is a grouping level. Keep
the well-as-level box off for statistics; turn it on to look at a plate well by
well for edge or position effects.

Gen5 exports are one flat folder per experiment, so subfolder layers belong to
the confocal system only.

**If you image with one channel only.** Choosing the same channel for
segmentation and signal works, but segmentation is then no longer independent
of the signal being measured - worth stating in a methods section, which
otherwise often claims the opposite.

### Timelapse mode (confocal): following the same vesicles over time

Tick **Timelapse mode** at the top of the Confocal panel in Step 1. Nothing else
in the app changes unless it is ticked; with it ticked, two extra steps appear -
**4b. Track Vesicles** after Step 4 and **7. Time Course** after Step 6.

**Lay the data out as one folder per time point**, with the same file name for the
same field of view in every folder:

    Raw data/
      0min/    SubA_1_w1488.tif  SubA_1_w2561.tif  SubB_1_w1488.tif ...
      5min/    SubA_1_w1488.tif  SubA_1_w2561.tif  SubB_1_w1488.tif ...
      10min/   ...

Each folder name becomes the Time-point level (natural order, so `5min` comes
before `10min`), the file names are read exactly as in normal confocal mode, and
the condition for the session is typed once under *Shared condition 1*. Step 1
reports how many fields of view it found and names any field that is missing
from a time point, or any image sitting outside a time-point folder, before it
copies anything.

**Steps 2 to 6 run unchanged** on every time point. Step 6's population figures
(all vesicles at each time point) are made the usual way, with Time-point as one
of the figure levels.

**Step 4b - matching.** For each field of view, the masks at consecutive time
points are matched:

1. Whole-field drift between time points is measured (image phase correlation of
   the segmentation images, or the median shift of nearest vesicles - whichever
   explains the positions better, and only if it beats "no drift").
2. Every vesicle is paired with at most one vesicle at the next time point by an
   optimal one-to-one assignment on drift-corrected distance, with a small
   penalty for area change. Pairs further apart than *Largest move between time
   points* (default 5 µm) are never paired.
3. A vesicle that disappears can be picked up again up to *Time points a vesicle
   may be missing* later (default 1), so one missed segmentation does not split a
   track in two.

Each track is flagged for review when a link skipped a time point (`gap`), moved
more than half a radius after drift correction (`large_jump`), changed area by
more than 25 % (`size_change`), barely overlapped (`low_overlap`), or nearly tied
with another candidate (`ambiguous`), and when the vesicle is missing from some
time point (`incomplete`).

**Reviewing.** Two screens, both saving after every click:

- *Filmstrip per vesicle* - one row per track, flagged tracks first, a crop at
  every time point (green border: confident; orange: a warning; dashed circle:
  where a missing vesicle was expected). Click a crop to open that time point and
  click the right vesicle. *Follow the clicked vesicle from this time point on*
  swaps the two tracks' later time points - one click fixes a swapped pair;
  *Use the clicked vesicle at this time point only* changes one time point.
  *No match at this time point* and *End the track before this time point* are
  there too. Accept or Exclude each track; *Accept All Unflagged* clears the
  confident ones at once. *Undo* steps back through every change.
- *Two time points side by side* - matched vesicles share a colour and number.
  Click a vesicle on the left, then its true partner on the right.

The review is kept in `Tracking/tracking_review.json` (the automatic result plus
every correction and a log of them); *Save Review and Continue* also writes
`vesicle_tracks.csv` (one row per vesicle per time point) and `frame_drift.csv`.
Matching again asks first and keeps a backup of the old review.

**Step 7 - time courses.** Joins each tracked vesicle to its Step 4 row (by image
and mask label; nothing is measured again) and draws, per sub-condition (or
condition 2, replicate, field, ...):

- a **trace plot** - a thin line per vesicle with the mean ± SEM on top;
- a **heatmap** - one row per vesicle, one column per time point;

with adjustable axis limits, log scale, colour limits and row order. *Export*
writes both figures as PNG, SVG and PDF (text stays editable in Illustrator),
plus a **long table** (every Step 4 column for each vesicle and time point), a
**wide table** for the chosen metric (one row per vesicle, one column per time
point) and a **summary table** (n, mean, SD, SEM, median, quartiles per time
point). By default only *accepted* tracks are used and measurements that failed
Step 4 QC are left as gaps. Nothing is written into the Step 4 results folder.

Headless equivalents: `python vesicle_tracking.py --manifest ... --mask-dir ...
--image-dir ... --out-dir Tracking` and `python vesicle_timecourse.py
--tracking-dir Tracking --results-dir Results --out-dir Tracking/time_course`.

*For a methods section:* "Vesicles were followed across time points within each
field of view. Whole-field drift between consecutive time points was estimated
by phase correlation of the segmentation channel (or from vesicle positions) and
removed; masks at consecutive time points were then matched one-to-one by
optimal assignment (Hungarian algorithm) on drift-corrected centroid distance,
with a maximum displacement of 5 µm and gap closing over one missing time point.
Tracks were then reviewed and corrected by hand; only accepted tracks were
analysed." Adjust the numbers to the settings you used, and consider reporting
how many tracks were corrected or excluded (`edit_log` in the review file).

### Step 4 - merging, relabelling and excluding

One row per unique `(condition, time-point, sub-condition, sub_2, sub_3, replicate)`
branch, with an Include checkbox and five editable Output columns. Giving several
rows the same Output values merges them; unchecking Include drops them.

Renaming here never destroys provenance: every CSV row carries both the original
values and the `analysis_*` output values.

### Step 6 - the figure builder

The controls scroll independently of the figure, so the panel can grow without
squeezing the preview.

**X-axis label table.** Instead of a legend doing all the work, the columns are
named by a table beneath the axis, with repeated values merged into a single
spanning cell:

```
Shock level:  | Initial | None | Low | High |   | Initial | Low | High |
Condition:    |            Control          |   |        MscL         |
```

Choose how many rows the table has (1-6), which hierarchy level each row shows,
and what that row is called on the figure - so a row reading `sub_2` in the data
prints as "Shock level". **Row 1 is the innermost level**: it varies fastest
across the bars and also sets the bar colours, so the same shock level is the
same colour under every condition. A gap opens automatically wherever an outer
row changes.

**Value names, order and colours.** Pick a level, drag its values into the order
you want, and double-click any value to type the name that should appear on the
figure. Ordering is natural throughout, so `5min` precedes `10min` and `rep2`
precedes `rep10`. Colours are set on the row-1 values.

**Figure text.** Title, x-axis label and y-axis label are all editable. The y
axis can show a percentage (0-100) or a ratio (0-1), auto-scales its headroom
rather than always running to 100, and accepts an explicit maximum. The legend is
a toggle - off by default, since the label table already names every column.

**Figure style.** Plot size in inches, bar width, and toggles for value labels,
error bars and replicate points.

Font size is set per element - title, axis numbers, x and y axis labels, table
text, table row names, bar value labels and legend - each either `auto` (a fixed
multiple of the base font, so one control moves everything) or an explicit point
size. Table text is also measured and shrunk to fit its cell when it would
otherwise spill into the neighbouring one, and labels wrap at hyphens rather than
through the middle of a word, so `Unbound CAPS-deltaCPP` breaks after `CAPS-`.

**Replicate** is available as a hierarchy level alongside the others, so
replicates can be a table row, sit side by side as their own bars, or drive the
colours.

**Preview, then save.** The preview redraws automatically a moment after you
change anything, drawing with the same code that writes the file, so what you see
is what you get. It never touches the disk; only *Graph and Save* writes, and only
what you have ticked: PNG at a chosen DPI, vector PDF and SVG, the summary and
per-image CSVs, and the figure config. *Reload Data* is the only thing that
re-reads the CSVs, which keeps the preview quick on large datasets.

The preview is drawn at screen resolution and keeps the figure's true aspect
ratio: *Fit* scales the whole figure to the panel, *100%* shows it at its printed
size, and *+* / *-* or Ctrl + scroll wheel zoom in and out. A fitted preview
re-fits when you resize the window. The export DPI applies only to the saved
file - it never affects what you see on screen.

Nothing here touches the measurement CSVs; it is figure presentation only. The
result is saved as `step6_plot_hierarchy.json` and replayed with `--plot-config`
(add `--formats png,pdf,svg`), so a figure can be regenerated exactly from the
command line. **Names and colours are keyed on the original hierarchy values, not
the Step 4 output labels**, so relabelling a group in Step 4 changes what the
figure says without discarding the colours and ordering you chose.

---

## Flat-field correction (optional, non-destructive)

```bash
python preprocess_flatfield.py --input-dir Signal --output-dir Signal_flatfield \
    --reference-dir FluoresceinReferences --micron-per-pixel 0.233 --camera-offset 100
```

Use a separate folder of uniform fluorescein images taken with the same image geometry and optics as your specimens. Keep intensities below detector clipping. The program subtracts the dark image or specified detector pedestal, takes the per-pixel median of the reference set, smooths it and normalizes the field to its median. It divides fluorescence by this relative field: a pixel at 80% of the reference brightness is scaled by 1/0.8 after offset subtraction. No specimen image contributes to the field. A shared fluorescein field corrects illumination structure common to the channels; it does not calibrate their relative brightness or wavelength-specific shading. DIC images remain unchanged.

- Corrected copies are written as **float32** to a parallel folder. The
  originals are never touched, and Step 4 lets you measure either version — run
  it both ways to confirm the correction did not create your effect.
- Regions where the field is too small to invert are written as **NaN**, not 0,
  and the measurement code drops non-finite pixels and reports the affected
  fraction.
- Additive and multiplicative shading cannot be separated from specimen images
  alone. Supply `--dark-frame-dir` (best) or `--camera-offset`; without either,
  the correction is multiplicative only and says so.
- The sidecar `flatfield_manifest.json` records the exact pedestal, which
  `measure_vesicles.py --flatfield-manifest` then uses.
- When measuring corrected images, pass `--saturation-reference-dir` pointing at
  the originals: division by the field and the float conversion both destroy the
  evidence that a pixel was clipped.

---

## Files

| File | Role |
|---|---|
| `vesicle_analysis_gui.py` | Six-step GUI (eight in timelapse mode) |
| `run_pipeline.py` | Headless driver from one JSON config |
| `preprocess_flatfield.py` | Shared reference illumination correction |
| `measure_vesicles.py` | Per-vesicle measurement, CSV schema, CLI |
| `compute_ratio_summary.py` | Thresholding, replicate statistics, figures |
| `vesicle_regions.py` | Compartment geometry, radial profiles, morphology |
| `vesicle_stats.py` | Robust estimators, Wilson intervals |
| `vesicle_io.py` | Image and mask loading, pairing, saturation inference |
| `experiment_metadata.py` | Filename parsing and the Step 1 manifest |
| `vesicle_tracking.py` | Timelapse: matching vesicles across time points, corrections, CLI |
| `vesicle_timecourse.py` | Timelapse: per-vesicle tables, trace plots and heatmaps, CLI |
| `tracking_render.py` | Timelapse: pictures for the review screens |
| `timelapse_gui.py` | Timelapse: the Track Vesicles and Time Course steps |
| `*.bat` | Windows setup, launchers and test runner |
| `tests/` | Regression tests on synthetic GUVs with known ground truth |

## Tests

```bash
python -m unittest discover -s tests -v
```

`tests/test_windows_compatibility.py` runs on every platform and catches
Windows-only defects from a Mac: bare LF line endings in a batch file, a path
separator leaking into a session name, a Windows reserved device name or an
illegal character reaching a filename, non-ASCII in console output, and a
subprocess launch that would flash a console window.

`tests/test_v5_regression.py` builds synthetic GUVs whose true membrane content,
lumen level and background are known, and asserts the properties the audit found
missing: enrichment independent of vesicle size and band width, offset-invariant
contrast metrics, 8-connectivity, largest-component morphology, exact mask/signal pairing, NaN-safe
measurement, and a recovered illumination field. Run these before trusting a
change.

---

## Output

- `Results/<Condition>_<Datapoint>[__<channel>].csv` — one row per vesicle,
  including provenance columns naming every geometry setting used
- `Results/measurement_provenance.json` — the complete settings for the run
- `Results/analysis_summary_<metric>_<direction>_<threshold>[_<channel>].csv`
  plus `_per_image.csv`, `.png`, `_ecdf.png` and `.provenance.json`

## Cellpose

Cellpose 4.2.1.1+ provides `cpsam_v2`, `cpdino`, `cpdino-vitb` and `cpsam`. None
is GUV-specific. Start with `cpsam_v2`, then benchmark on a locked, manually
corrected set of your own images (30–50 fields, 200–500 annotated GUVs, spanning
crisp and dim membranes, crowded and deformed vesicles, and your size extremes).
Score boundary accuracy and enrichment error against manual masks, not just
whole-mask IoU: membrane fluorescence is sensitive to a one- or two-pixel contour
shift. Select on a held-out experiment.

## Citation

Stringer, C., Wang, T., Michaelos, M. et al. Cellpose: a generalist algorithm for
cellular segmentation. *Nat Methods* **18**, 100–106 (2021).

---

**Version**: 7.0.8 · Research use.
