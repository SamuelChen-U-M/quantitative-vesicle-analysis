"""Read already summarized replicate measurements without image/QC semantics.

The wide table's row identifier is the biological pairing key. Blank cells are
missing observations, never zero. This module never opens a Results directory.
"""
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path

from vesicle_comparisons import normalise_experiment_id


def read_table(path, sheet=None):
    """Read CSV or one XLSX sheet; require literal numbers to avoid stale caches."""
    path = Path(path)
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.reader(stream))
        sheet = None
    elif path.suffix.lower() == '.xlsx':
        from openpyxl import load_workbook
        workbook = load_workbook(path, read_only=True, data_only=False)
        try:
            if sheet is None:
                if len(workbook.sheetnames) != 1:
                    raise ValueError('Select a worksheet before importing this workbook.')
                sheet = workbook.sheetnames[0]
            rows = list(workbook[sheet].values)
        finally:
            workbook.close()
    else:
        raise ValueError('Choose an .xlsx workbook or a UTF-8 .csv table.')
    table = parse_rows(rows)
    table.update(source=str(path.resolve()), sheet=sheet,
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return table


def parse_rows(rows):
    """Validate the wide table before passing any values to shared statistics."""
    blank = lambda value: value is None or (isinstance(value, str) and not value.strip())
    rows = [list(row) for row in rows]
    while rows and all(blank(v) for v in rows[-1]):
        rows.pop()
    if not rows:
        raise ValueError('The table is empty.')
    # Ignore spreadsheet formatting in otherwise empty trailing columns only.
    width = max((i + 1 for row in rows for i, v in enumerate(row) if not blank(v)), default=0)
    rows = [row[:width] + [None] * max(0, width - len(row)) for row in rows]
    headers = [str(v).strip() if not blank(v) else '' for v in rows[0]]
    if width < 2 or headers[0].casefold() != 'replicate':
        raise ValueError('First row must be: Replicate, followed by condition names.')
    conditions = headers[1:]
    if any(not name or '\x1f' in name for name in conditions) or len(set(headers)) != width:
        raise ValueError('Condition names must be nonempty and unique, and cannot be Replicate.')
    entries, identities, missing = [], [], []
    for number, row in enumerate(rows[1:], 2):
        if all(blank(v) for v in row):
            continue
        raw_id = row[0]
        if isinstance(raw_id, float) and raw_id.is_integer():
            raw_id = int(raw_id)
        identity = normalise_experiment_id(raw_id)
        if not identity or isinstance(raw_id, bool) or str(raw_id).startswith('='):
            raise ValueError(f'Row {number}: provide a nonempty replicate identifier.')
        if identity in identities:
            raise ValueError(f'Row {number}: duplicate replicate identifier {identity}.')
        identities.append(identity)
        for condition, value in zip(conditions, row[1:]):
            if blank(value):
                missing.append(dict(replicate=identity, condition=condition))
                continue
            try:
                if isinstance(value, bool) or str(value).startswith('='):
                    raise ValueError
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError
            except (ValueError, TypeError):
                raise ValueError(f'Row {number}, {condition}: enter a finite number or leave blank. '
                                 'For Excel formulas, paste calculated values first.') from None
            entries.append(dict(condition=condition, replicate=identity, value=value,
                                observation_kind='replicate_measurement'))
    if not entries:
        raise ValueError('No numeric measurements were found.')
    empty = [name for name in conditions if not any(e['condition'] == name for e in entries)]
    if empty:
        raise ValueError('Each condition needs at least one measurement: ' + ', '.join(empty))
    return dict(conditions=conditions, replicates=identities, values=entries, missing=missing)


def plot_config(table, style=None):
    """Borrow appearance only: never inherit image filters, references or tests."""
    style = style or {}
    bars = deepcopy(style.get('experiment_bars') or {})
    bars.update(color_level='condition', normalization=dict(enabled=False, level='', reference=''),
                show_threshold=False, title='', x_label='', y_label='Measurement',
                y_min=None, y_max=None, tick_step=None, log_scale=False)
    return dict(plot_config_version=8, observation_kind='replicate_measurement',
                tiers=[dict(level='condition', display_name='Condition')],
                levels=dict(condition=dict(order=table['conditions'], aliases={})),
                figure=deepcopy(style.get('figure') or {}), experiment_bars=bars,
                statistics=dict(enabled=True, method='paired', correction='holm',
                                scale='raw', annotation='pvalue', comparisons=[]))


def write_template(path):
    """An Excel-compatible template containing identifiers but no invented data."""
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Replicate', 'Condition A', 'Condition B', 'Condition C'])
        writer.writerows([[i, '', '', ''] for i in range(1, 8)])


def export_bundle(folder, table, config, figure, layout):
    """Create a new, self-contained folder; never overwrite an existing analysis."""
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    def csv_table(name, rows):
        if not rows:
            return
        with (folder / name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    try:
        for extension in ('svg', 'pdf', 'png'):
            figure.savefig(folder / f'mean_bars.{extension}', dpi=300)
        csv_table('replicate_values.csv', [{k: e[k] for k in ('condition', 'replicate', 'value')}
                                          for e in table['values']])
        csv_table('bar_statistics.csv', [{k: v for k, v in r.items() if k != 'n_objects'}
                                         for r in layout['bar_statistics']])
        csv_table('paired_comparisons.csv', [{k: v for k, v in r.items() if not k.startswith('unassigned_objects')}
                                           for r in layout['comparisons']])
        from vesicle_version import __version__
        (folder / 'analysis.json').write_text(json.dumps(clean(dict(
            schema_version=1, software_version=__version__, input=table, plot_config=config,
            comparisons=layout['comparisons'],
            interpretation='One input value per independent replicate and condition. '
                           'Matched replicate identifiers define pairs; blanks are not imputed.'
        )), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    except Exception:
        # Leave partial exports visible for diagnosis; the caller reports failure.
        (folder / 'EXPORT_INCOMPLETE.txt').write_text('Export failed. Do not use this bundle.', encoding='utf-8')
        raise
