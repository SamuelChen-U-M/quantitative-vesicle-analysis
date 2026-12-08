# Methods — Image analysis and quantification

> Methods template for Quantitative Vesicle Analysis. Report the version and settings actually used, including any flat-field reference, manual mask edits, edge overrides and selected replicates. The [v7 guide](README.md) describes these options.

> Values in **[SQUARE BRACKETS]** must be confirmed or supplied before
> submission. Everything else is a verified description of what the software
> does at the settings specified (defaults, with a 2.5 µm background annulus and
> a supplied detector offset).

---

## Image segmentation

Giant unilamellar vesicles were segmented on the **[membrane-label / 488 nm]**
channel using Cellpose **[VERSION — confirm with `pip show cellpose`]** with the
`cpsam_v2` pretrained model, automatic diameter estimation, a flow threshold of
0.4, a cell-probability threshold of 0.0, a minimum mask size of 15 pixels and
automatic dynamics iterations. Segmentation used the structural channel alone;
the quantified channel (**[561 nm]**) never contributed to object definition, so
vesicle identification was independent of the signal being measured. Every
segmentation was inspected against its source image, and masks that merged
adjacent vesicles, split a single vesicle, or missed an object in focus were
corrected manually before measurement. **[State whether this review was
performed blind to condition.]**

## Compartment definition

Measurements were made with custom Python software (NumPy, SciPy,
scikit-image) at a pixel calibration of **[0.233]** µm px⁻¹. For each segmented
object, Euclidean distance transforms of the mask interior and exterior were
computed, and three compartments defined by thresholds on those transforms. All
widths are specified in micrometres and converted to pixels using the pixel
calibration, so the same physical band is sampled regardless of magnification.

| Compartment | Definition |
|---|---|
| Lumen | interior pixels whose distance to the nearest exterior pixel exceeds 0.94 µm (0.47 µm membrane half-width + 0.47 µm guard band) |
| Membrane band | pixels within 0.47 µm of the opposite phase on either side of the mask boundary |
| Local background (annulus) | exterior pixels between 0.94 µm and 3.44 µm from the nearest interior pixel (0.47 µm gap + 2.5 µm width) |

The distance transform measures to the nearest pixel centre of the opposite
phase, so the realised boundaries lie within approximately half a pixel
(**[0.12]** µm here) of these nominal values; the separation between
compartments, which is what protects them from one another, is set by the
difference between two thresholds on the same distance field and is therefore
insensitive to that offset (measured guard band **[0.41]** µm on a synthetic
disc at this calibration).

The guard band between the membrane band and the lumen prevents
point-spread-function bleed from the membrane from entering the lumen. The
annulus and the outward half of the membrane band additionally excluded every
pixel belonging to another segmented object and every pixel within 0.70 µm of
one, so that neither a neighbouring vesicle nor its diffraction skirt was
sampled as background. Non-finite pixels were also excluded. The surviving
fraction of each compartment was recorded per vesicle and used for quality
control. The local background of a vesicle is the **median** of its surviving
annulus pixels — a median rather than a mean because residual contamination by
out-of-focus material is one-sided.

## Membrane intensity

Membrane intensity was measured from radial intensity profiles rather than from
the mean of the membrane band, because a band mean is diluted by the choice of
band width. The longest mask boundary was extracted by marching squares and
resampled to approximately one-pixel arc-length spacing (maximum 720 points). At
each contour point, intensity was sampled by bilinear interpolation along the
outward normal from −1.2 µm to +1.2 µm in 0.05 µm steps. The profile maximum was
refined to sub-pixel accuracy by a three-point parabolic fit, and the membrane
intensity of a vesicle is the mean of these refined peaks over all valid contour
points. Profiles that left the image, crossed a neighbouring object, or
encountered a non-finite pixel were discarded, and the fraction retained was
recorded.

## Reference levels and derived ratios

An additive detector pedestal of **[VALUE]** counts, **[measured from dark
frames / taken from the manufacturer's specification]**, was subtracted from
every intensity entering a concentration ratio. This correction is necessary
because a ratio of pedestal-inclusive intensities is not a ratio of
concentrations and is compressed towards unity by whatever offset the detector
carries.

Two per-vesicle ratios were used as primary readouts:

- **Lumen-to-external ratio** (`lumen_to_outside_ratio`) = (mean lumen intensity
  − offset) / (median annulus intensity − offset), comparing the encapsulated
  concentration with the surrounding medium.
- **Lumen-to-membrane ratio** (`lumen_to_membrane_ratio`) = (mean lumen intensity
  − offset) / (mean membrane profile peak − offset), comparing the encapsulated
  concentration with the concentration at the bilayer.

Because both are multiplicative quantities with asymmetric distributions, they
were summarised as **[medians with interquartile ranges / log₂-transformed
before averaging]** rather than by arithmetic means of the raw ratios. Full
per-vesicle distributions are shown in **[Figure X]**.

## Quality control

A vesicle was excluded from every analysis if any of the following applied:

- the mask touched the image border, or comprised more than one 8-connected
  component;
- the lumen, membrane band or annulus contained fewer than 20 valid pixels;
- shape descriptors could not be computed, circularity (4π·area/perimeter²,
  Crofton perimeter, computed on the largest connected component) was below
  0.70, or the major-to-minor axis ratio exceeded 2.0;
- less than 70% of the annulus, or less than 80% of the membrane band or of the
  radial profiles, survived exclusion of neighbouring objects, non-finite
  pixels, and — for the profiles — sampling lines leaving the image;
- the annulus median was unusable, so that the field-level background had to be
  substituted;
- the background-corrected lumen intensity was not at least three times the
  robust noise level of that vesicle's own annulus (median absolute deviation
  scaled by 1.4826 to a normal-equivalent σ), or either quantity was
  non-finite;
- **[any pixel within the membrane band or lumen reached the detector clipping
  level. RETAIN ONLY IF APPLICABLE — see note below.]**

The clipping criterion is active only when the measured images are integer-typed
and at least one pixel in the dataset attains an exact bit-depth ceiling;
otherwise the software sets the level above the observed maximum and the
criterion excludes nothing. **[Confirm from `saturation` in
measurement_provenance.json; if its source reads "assumed N-bit (no clipping
observed)" or "unavailable", delete the bullet above.]**

Criteria were applied identically to every condition. The number of vesicles
raising each flag is reported in **[Supplementary Table X]**; a vesicle may
raise more than one, so these counts do not sum to the number excluded, which is
tabulated separately.

## Statistics

For threshold-based summaries, a vesicle was scored as positive when
**[metric]** strictly exceeded **[threshold]**; the threshold was **[set from
the [control] distribution at the 95th percentile / chosen a priori as …]**.

The independent experimental unit was the vesicle preparation, not the
individual vesicle. The percentage of positive vesicles was computed within each
replicate preparation and these replicate values averaged: bars show the mean
over **[n]** independent preparations, error bars the standard error of that
mean, and overlaid points the individual replicate values. Where only one
preparation contributed, the bar instead shows the proportion pooled over
vesicles, with an error bar whose half-width is the lower arm of the 95% Wilson
score interval; this describes the precision with which that single preparation
was measured rather than biological reproducibility, and is identified as such
in the legend. The full, asymmetric Wilson interval is tabulated in
**[Supplementary Table X]**.

## Data and code availability

Analysis software, including the exact parameter set used here, is available at
**[REPOSITORY / DOI]**. Each measurement file records the output schema version,
every compartment width, the pixel calibration, and the detector offset together
with its source; a machine-readable record of the measurement parameters
accompanies every analysis run.
