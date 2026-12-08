# v7.0.8 — Editable log-axis mean bars

Fixes oversized hidden bar geometry in SVG and PDF exports from Step 6 mean bars,
including the replicate-table importer. Previously, bars began at zero. On a
logarithmic axis the plotting transform mapped zero to an extremely distant
coordinate; the axes clipping path hid that portion on screen but vector editors
still encountered the entire path when selecting or moving it.

After final axis limits are resolved, the drawing geometry is now bounded to the
visible log-axis range. Bars with no visible positive portion are hidden. Error
stems are trimmed to the visible range, out-of-range error caps are omitted rather
than moved, and out-of-range replicate markers are masked. Data, arithmetic means,
SD/SEM, pairing, p-values and autoscaling are computed before this display-only
operation. Linear-axis plots are unchanged. The lower plotted limit is not a
new baseline for the measurements.

Install/open v7.0.8 and re-export the affected plots. Previously exported SVG/PDF
files are not modified. Experimental Results, Step 5 drafts and prior releases
are untouched. Both Windows and Mac launchers are included.

Validation: 46 focused tests passed, including the new geometry tests and existing
mean-bar, SuperPlot, normalization and replicate-import regression tests. Tested
automatic and fixed log limits, truncated means, nonpositive replicate values,
error intervals crossing zero, SVG bounds and PDF generation. The reproduction
changed a maximum bar-path coordinate of 110,977.2 points to 356.4 points on a
509.5-point-high page. Synthetic PNG output was visually inspected. Illustrator
and macOS execution were not available for direct testing.
