"""Segmentation-only counts and morphology, once per acquisition, not channel."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from skimage.measure import regionprops
from vesicle_io import list_masks, load_mask, standardized_stem_from_mask
from vesicle_regions import compute_morphology
from experiment_metadata import load_manifest, record_lookup
from vesicle_version import __version__, SCHEMA_VERSION


def write_table(path, rows, fields=None):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def measure_fast(mask_dir, out_dir, options):
    from measure_vesicles import (load_analysis_plan, analysis_rule_lookup,
        metadata_grouping, plan_key, guess_condition, guess_datapoint)
    pixel_only = getattr(options, "pixel_units_only", False)
    if pixel_only and options.min_diameter_um:
        raise ValueError("A physical size filter requires a known pixel calibration")
    scale = 1.0 if pixel_only else options.micron_per_pixel
    paths = list_masks(mask_dir)
    if not paths:
        raise ValueError('No segmentation masks found')
    stems = [standardized_stem_from_mask(p.name).casefold() for p in paths]
    if len(stems) != len(set(stems)):
        raise ValueError('Multiple masks identify the same acquisition')
    metadata, rules, pool = None, None, True
    if options.metadata_manifest:
        metadata = record_lookup(load_manifest(Path(options.metadata_manifest)))
        if not options.analysis_plan:
            raise ValueError('An analysis plan is required with an experiment manifest')
        plan = load_analysis_plan(Path(options.analysis_plan))
        rules, pool = analysis_rule_lookup(plan), plan.get('pool_replicates', True)
    rows, images, inputs = [], [], []
    for path, stem in zip(paths, stems):
        record = metadata.get(stem) if metadata is not None else {}
        if record is None:
            raise ValueError(f'No metadata for {path.name}')
        if metadata is not None:
            rule = rules.get(plan_key(record))
            if rule is None:
                raise ValueError(f'No analysis rule for {path.name}')
            if not rule.get('include', True):
                continue
            condition, datapoint = metadata_grouping(record, rule, pool)
        else:
            condition, datapoint = guess_condition(path.name), guess_datapoint(path.name)
        labels = load_mask(path)
        inputs.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        identity = dict(condition=condition, datapoint=datapoint,
                        replicate=record.get('replicate', ''), mask_file=path.name,
                        image_file=stem, object_type=options.object_type,
                        measurement_mode='segmentation', software_version=__version__,
                        schema_version=SCHEMA_VERSION, micron_per_pixel=None if pixel_only else scale)
        total = kept = flagged = 0
        # regionprops locates each object's bounding box once; expensive shape
        # measurements operate on small cropped masks, not the whole field.
        for prop in regionprops(labels):
            total += 1
            y0, x0, y1, x1 = prop.bbox
            shape = compute_morphology(np.pad(prop.image, 1), scale)
            shape['centroid_x_px'] += x0 - 1
            shape['centroid_y_px'] += y0 - 1
            shape['touches_image_edge'] = y0 == 0 or x0 == 0 or y1 == labels.shape[0] or x1 == labels.shape[1]
            flags = []
            if shape['touches_image_edge']: flags.append('touches_image_edge')
            if shape['component_count'] > 1: flags.append('fragmented_mask')
            if shape['circularity'] < options.min_circularity: flags.append('low_circularity')
            if shape['aspect_ratio'] > options.max_aspect_ratio: flags.append('high_aspect_ratio')
            size_ok = not options.min_diameter_um or 2 * np.sqrt(shape['area_um2']/np.pi) >= options.min_diameter_um
            if pixel_only:
                for name in shape:
                    if name.endswith(('_um', '_um2')): shape[name] = None
            kept += int(size_ok)
            flagged += int(size_ok and bool(flags))
            rows.append({**identity, 'vesicle_id': int(prop.label), **shape,
                         'size_filter_pass': bool(size_ok), 'qc_pass': not flags,
                         'qc_flags': ';'.join(flags)})
        images.append({**record, **identity, 'n_segmented': total, 'n_size_retained': kept,
                       'n_morphology_flagged': flagged, 'n_shape_qc_pass': kept - flagged})
    if not images:
        raise ValueError('No acquisitions included by the analysis plan')
    counts = defaultdict(lambda: dict(n_images=0, n_segmented=0, n_size_retained=0,
                                     n_morphology_flagged=0, n_shape_qc_pass=0))
    for row in images:
        count = counts[(row['condition'], row['datapoint'])]
        count['n_images'] += 1
        for name in ('n_segmented', 'n_size_retained', 'n_morphology_flagged', 'n_shape_qc_pass'):
            count[name] += row[name]
    summaries = [dict(condition=c, datapoint=d, **v) for (c,d), v in sorted(counts.items())]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    object_fields = list(identity) + ['vesicle_id'] + list(compute_morphology(np.zeros((1,1),bool), scale)) + ['size_filter_pass','qc_pass','qc_flags']
    write_table(out/'segmentation_objects.csv', rows, object_fields)
    write_table(out/'segmentation_counts_per_image.csv', images)
    write_table(out/'segmentation_counts_by_condition.csv', summaries)
    provenance = dict(software_version=__version__, measurement_mode='segmentation',
                      run_status='complete', inputs=inputs, settings=vars(options),
                      note='Counts are segmentation labels, not verified biological GUV identities. No fluorescence quantified.')
    (out/'measurement_provenance.json').write_text(json.dumps(provenance, indent=2, default=str))
    for row in summaries:
        print(f"{row['condition']} / {row['datapoint']}: {row['n_segmented']} segmented objects; "
              f"{row['n_size_retained']} size-retained; {row['n_shape_qc_pass']} shape-QC pass; {row['n_images']} images", flush=True)
    manifest = dict(manifest_version=1, software_version=__version__, measurement_mode='segmentation',
        files=[dict(name='segmentation_objects.csv', sha256=hashlib.sha256((out/'segmentation_objects.csv').read_bytes()).hexdigest())],
        geometry_files=[dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                        for p in (out/'segmentation_counts_per_image.csv', out/'segmentation_counts_by_condition.csv')])
    (out/'current_measurements.json').write_text(json.dumps(manifest, indent=2))
    return provenance
