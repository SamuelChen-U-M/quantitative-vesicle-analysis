"""Persistent, input-bound review decisions and batch publication.

Measurement values and original QC flags are never changed by accepting a
warning. Explicit Include and Exclude apply to every metric in the channel.
Conditional soft-warning acceptance remains scoped to its reviewed metric.
"""
from pathlib import Path
from datetime import datetime, timezone
import copy
import csv
import hashlib
import json
import math
import shutil
import uuid
import re
from vesicle_artifacts import geometry_entries, is_system_metadata, relative_artifact_path

SOFT_FLAGS = frozenset({'aggregate_contact', 'bead_merged_or_irregular',
                        'low_circularity', 'high_aspect_ratio'})
COLUMN = 'review_decisions'


def now():
    return datetime.now(timezone.utc).isoformat()


def identity(row):
    return json.dumps([str(row.get('mask_file', '')).replace('\\', '/').split('/')[-1].casefold(),
                       str(row.get('signal_channel', '')).casefold(),
                       int(float(row['vesicle_id']))], separators=(',', ':'))


def records(row):
    value = row.get(COLUMN) or '{}'
    data = json.loads(value) if isinstance(value, str) else value
    if not isinstance(data, dict) or any(not isinstance(v, dict) for v in data.values()):
        raise ValueError('Invalid object review record')
    for metric, record in data.items():
        if not isinstance(metric, str) or record.get('action') not in ('accept', 'exclude', 'defer','include'):
            raise ValueError('Invalid object review action')
        if record.get('action') in ('accept','include'):
            flags = record.get('flags')
            if not isinstance(flags, list) or any(not isinstance(flag, str) for flag in flags):
                raise ValueError('Invalid accepted review flags')
    return data


def edge_default(row, decisions=None):
    """Unreviewed vesicles: one native or aligned edge pixel suffices."""
    if decisions is None:
        decisions = records(row)
    if any(r.get('source') != 'edge_default' for r in decisions.values()):
        return False
    if str(row.get('object_type') or 'guv').strip().lower() == 'bead':
        return False
    from vesicle_metrics import as_bool
    flags = {v.strip() for v in str(row.get('qc_flags') or '').replace(',', ';').split(';')}
    return as_bool(row.get('touches_image_edge')) or bool(
        flags & {'touches_image_edge', 'alignment_touches_image_edge', 'reference_touches_image_edge'})


def excluded(row):
    try:
        decisions = records(row)
        mark = decisions.get('*', {})
        return (mark.get('action') == 'exclude' and mark.get('source') != 'edge_default') or edge_default(row, decisions)
    except (ValueError, TypeError):
        return True  # Malformed review metadata must not silently restore an object.


def included(row):
    """Treat legacy metric-keyed Include records as object-wide membership too."""
    try:
        decisions = records(row)
    except (ValueError, TypeError):
        return False
    return (decisions.get('*', {}).get('action') != 'exclude'
            and any(r.get('action') == 'include' for r in decisions.values()))


def placement_remeasurement_needed(row):
    return (included(row) and row.get('alignment_status') in
            ('alignment_unverified', 'alignment_reference_missing')
            and str(row.get('object_placement_reviewed', '')).lower() not in ('true', '1'))


def write_placement_approvals(directory, rows, source, additional_ids=()):
    """Bind object approvals to the same hashed inputs as their saved geometry.

    Approval never accepts a shift for other objects in the field. Publication
    rebuilds this list from current decisions, so explicit exclusions win.
    """
    grouped = {}
    for row in rows:
        artifact = row.get('correction_artifact')
        if artifact:
            grouped.setdefault(artifact, []).append(row)
    for artifact, field in grouped.items():
        if Path(artifact).name != artifact or not artifact.endswith('.json'):
            raise ValueError('Invalid correction artifact for reviewed placement.')
        path = Path(directory) / artifact
        ids = sorted({int(float(r['vesicle_id'])) for r in field
                      if included(r) or int(float(r['vesicle_id'])) in additional_ids})
        if not ids and not path.exists():
            continue
        geometry = json.loads((Path(source) / 'Corrections' / artifact).read_text())
        config = json.loads(path.read_text()) if path.exists() else {'input_hashes': geometry['input_hashes']}
        if config.get('input_hashes') != geometry['input_hashes']:
            raise ValueError('Reviewed placement belongs to another acquisition.')
        config['reviewed_object_ids'] = ids
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2, allow_nan=False), encoding='utf-8')


def apply_policy(row, metric, flags):
    try:
        decisions = records(row)
    except (ValueError, TypeError):
        return list(dict.fromkeys([*flags, 'invalid_review_decision']))
    # Published per-metric columns can contain a previous review exclusion.
    # Membership comes from the effective decision, not that cached flag.
    flags = [flag for flag in flags if flag != 'review_excluded']
    if excluded(row):
        return list(dict.fromkeys([*flags, 'review_excluded']))
    record = decisions.get(metric, {})
    if included(row) and finite(row,metric):
        # Explicit membership follows the object. The original flag list in the
        # decision is an audit snapshot, not a whitelist for future measurements.
        flags = [f for f in flags if f in {'invalid_review_decision','review_excluded','review_recalculation_pending'}]
    if record.get('action') == 'accept':
        tolerated = set(record.get('flags', []))
        if tolerated <= SOFT_FLAGS:
            flags = [flag for flag in flags if flag not in tolerated]
    if row.get('_review_pending'):
        flags = [*flags, 'review_recalculation_pending']
    return list(dict.fromkeys(flags))


def unreviewed_flags(row, metric):
    from vesicle_metrics import metric_qc_flags
    basis = dict(row)
    if basis.get('_review_deferred'):
        basis.pop('_review_pending', None)
    return [flag for flag in metric_qc_flags({**basis, COLUMN: '{}'}, metric) if flag != 'review_excluded']


def finite(row, metric):
    try:
        return math.isfinite(float(row.get(metric, 'nan')))
    except (TypeError, ValueError):
        return False


def preview_token(pending):
    """A saved-only bundle has overrides; its previous preview is kept separately."""
    return pending.get('preview_bundle') if pending.get('deferred') else pending.get('bundle')


def field_revision(pending):
    """Only a field-wide edit starts a new generation for conditional approvals.

    Older drafts used the preview bundle itself as the field generation.
    """
    return pending.get('field_revision', pending.get('bundle'))


def keep_decision(record, pending):
    if record.get('action') != 'accept' or not pending:
        return True
    revision = field_revision(pending)
    return bool(pending.get('bundle')) and (revision is None or record.get('basis') == revision)


def kept_record(action, flags, pending, reason):
    record = dict(action=action, flags=flags, reason=reason, utc=now(), basis=field_revision(pending))
    if action == 'include':
        record['scope'] = 'all_metrics_in_channel'
    return record


class ReviewSession:
    def __init__(self, directory, rows):
        self.directory = Path(directory).resolve()
        manifest = self.directory / 'current_measurements.json'
        if not manifest.is_file():
            raise ValueError('Publish a Step 4 run before saving object reviews.')
        self.fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
        legacy=self.directory.with_name(self.directory.name + '.review-' + self.fingerprint[:10])
        draft_id=hashlib.sha256((self.directory.name+'\n'+self.fingerprint).encode()).hexdigest()[:16]
        self.path=legacy if (legacy/'session.json').is_file() else self.directory.with_name('.rv-'+draft_id)
        self.rows = {identity(r): dict(r) for r in rows}
        self.needs_initial_publication = any(
            placement_remeasurement_needed(r) or (not records(r) and edge_default(r, {}))
            for r in self.rows.values())
        self.previews = {}
        if len(self.rows) != len(rows):
            raise ValueError('Duplicate mask/channel/object identities prevent unambiguous review.')
        self.data = dict(schema_version=1, source_sha256=self.fingerprint,
                         decisions={}, pending={}, history=[], updated_utc=now())
        if (self.path / 'session.json').exists():
            self.data = json.loads((self.path / 'session.json').read_text())
            if not isinstance(self.data,dict) or self.data.get('schema_version') not in (1,2) or self.data.get('source_sha256') != self.fingerprint:
                raise ValueError('Review draft does not match this measurement run.')
            if (not isinstance(self.data.get('decisions'),dict) or not isinstance(self.data.get('pending'),dict)
                    or not isinstance(self.data.get('history'),list)
                    or not all(isinstance(value,dict) for value in self.data['pending'].values())):
                raise ValueError('Invalid review draft. Check the saved session before continuing.')
            for artifact, pending in self.data['pending'].items():
                token = preview_token(pending)
                if token:
                    self.load_preview(artifact, token)

    def bundle_path(self, token):
        if not isinstance(token,str) or not re.fullmatch(r'[0-9a-f]{12}|[0-9a-f]{32}',token):
            raise ValueError('Invalid review field cache.')
        return self.path/'Fields'/token

    def load_preview(self, artifact, token):
        directory=self.bundle_path(token)
        rows=json.loads((directory/'rows.json').read_text(encoding='utf-8'))
        expected={k for k,r in self.rows.items() if r.get('correction_artifact')==artifact}
        if (not expected or not isinstance(rows,list) or len(rows)!=len(expected)
                or any(not isinstance(r,dict) or r.get('correction_artifact')!=artifact for r in rows)):
            raise ValueError('Field preview rows do not match this run.')
        try:
            preview={identity(r):r for r in rows}
        except (KeyError,TypeError,ValueError,OverflowError) as exc:
            raise ValueError('Invalid object identity in the saved field preview.') from exc
        if preview.keys()!=expected:
            raise ValueError('Field preview rows do not match this run.')
        self.previews[artifact]=preview

    def commit_field(self, artifact, token, *, edited_row=None, metric=None, include_edited=True, deferred=False):
        """Commit saved geometry and the object decision together; optionally defer measurement."""
        prior_data=self.data
        prior_preview=self.previews.get(artifact)
        prior_pending=self.data['pending'].get(artifact,{})
        edited=set(prior_pending.get('edited_ids',[]))
        revision=token
        if edited_row is not None:
            edited.add(int(float(edited_row['vesicle_id'])))
            revision=field_revision(prior_pending)
            if prior_pending and not prior_pending.get('bundle'):
                # A previously queued whole-field correction is being applied too.
                revision=token
        pending=dict(bundle=token,field_revision=revision,edited_ids=sorted(edited))
        if deferred:
            pending.update(deferred=True, preview_bundle=preview_token(prior_pending))
        try:
            if not deferred:
                self.load_preview(artifact,token)
            self.data={**prior_data,'pending':{**prior_data['pending'],artifact:pending},
                       'history':list(prior_data['history']), 'decisions':dict(prior_data['decisions'])}
            if deferred:self.data['schema_version']=2
            if edited_row is not None and include_edited and metric:
                result=self.effective(edited_row)
                choices=copy.deepcopy(records(result))
                choices.pop('*',None)
                choices[metric]=kept_record('include',unreviewed_flags(result,metric),pending,
                                            'Included after saving an object edit')
                self._remember()
                self.data['decisions'][identity(edited_row)]=choices
            self.save()
        except BaseException:
            self.data=prior_data
            if prior_preview is None:
                self.previews.pop(artifact,None)
            else:
                self.previews[artifact]=prior_preview
            raise

    @property
    def dirty(self):
        return bool(self.data['decisions'] or self.data['pending'] or
                    self.needs_initial_publication)

    @property
    def overrides(self):
        return self.path / 'Overrides'

    def save(self):
        self.path.mkdir(parents=True, exist_ok=True)
        stamp = now()
        temp = self.path / ('session-' + uuid.uuid4().hex + '.tmp')
        try:
            temp.write_text(json.dumps({**self.data,'updated_utc':stamp}, indent=2), encoding='utf-8')
            temp.replace(self.path / 'session.json')
        finally:
            try:temp.unlink(missing_ok=True)
            except OSError:pass  # Preserve the original write error on a disconnected drive.
        self.data['updated_utc'] = stamp

    def _save_decisions(self, decisions, history):
        old = self.data
        self.data = {**old, 'decisions':decisions, 'history':history}
        try:
            self.save()
        except BaseException:
            self.data = old
            raise

    def _remember(self):
        self.data['history'].append(copy.deepcopy(self.data['decisions']))
        self.data['history'] = self.data['history'][-100:]

    def undo(self):
        if self.data['history']:
            history = self.data['history']
            self._save_decisions(history[-1], history[:-1])

    def effective(self, row):
        result = dict(row)
        key=identity(row)
        artifact=row.get('correction_artifact')
        pending=self.data['pending'].get(artifact)
        decisions=self.data['decisions'].get(key)
        if pending and pending.get('bundle'):
            if preview_token(pending):
                result.update(self.previews[artifact][key])
            if pending.get('deferred'):
                result['_review_pending'] = True
                result['_review_deferred'] = True
            decisions=copy.deepcopy(records(row) if decisions is None else decisions)
            decisions={k:v for k,v in decisions.items() if keep_decision(v,pending)}
        elif pending:
            result['_review_pending'] = True
        if decisions is not None:
            result[COLUMN]=json.dumps(decisions)
        return result

    def image_choice(self,row,metric):
        result=self.effective(row)
        decisions=records(result)
        if excluded(result) or included(result) or decisions.get(metric,{}).get('action') == 'accept':
            return None
        if result.get('_review_pending') and not result.get('_review_deferred'):
            raise ValueError('Recalculate pending geometry before approving this image.')
        flags=unreviewed_flags(result,metric)
        if not flags and finite(result,metric):
            return None
        if finite(result,metric) and set(flags)<=SOFT_FLAGS:
            return 'accept'
        if any(v.get('action')=='include' for v in decisions.values()):
            return None
        return 'exclude'

    def decide(self, selected_rows, metric, action, reason=''):
        if action not in ('accept', 'exclude', 'defer', 'clear','include','image','validate_remaining'):
            raise ValueError('Unknown review action')
        prepared = {}
        for row in selected_rows:
            key = identity(row)
            if key not in self.rows:
                raise ValueError('Object is not in this run')
            result=self.effective(row)
            decisions = copy.deepcopy(records(result))
            original = unreviewed_flags(result, metric)
            pending=self.data['pending'].get(row.get('correction_artifact'),{})
            choice=action
            if choice=='validate_remaining':
                # Use the same object-wide decision as V, without reinstating
                # exclusions or replacing earlier validation records.
                if excluded(result) or included(result):continue
                choice='include'
            if choice=='image':
                choice=self.image_choice(row,metric)
                if choice is None:continue
            if choice in ('accept','include'):
                if result.get('_review_pending') and not result.get('_review_deferred'):
                    raise ValueError('Recalculate this field before accepting its values.')
                if choice=='accept' and (not finite(result, metric) or not set(original) <= SOFT_FLAGS):
                    raise ValueError('This value requires correction/recalculation, not a QC override.')
                decisions.pop('*', None)
                decisions[metric] = kept_record(choice,original,pending,reason or 'Reviewer decision')
            elif choice == 'clear':
                decisions.pop('*', None)
                decisions.pop(metric, None)
                decisions = {k: v for k, v in decisions.items() if v.get('action') != 'include'}
            else:
                target = '*' if choice == 'exclude' else metric
                decisions[target] = dict(action=choice, reason=reason or 'Reviewer decision', utc=now())
            prepared[key] = decisions
        if not prepared:
            return
        previous = self.data['decisions']
        self._save_decisions({**previous, **prepared},
                             (self.data['history'] + [previous])[-100:])

    def prepare_overrides(self):
        self.overrides.mkdir(parents=True, exist_ok=True)
        # Preserve previously published field corrections when starting a new draft.
        if not (self.path / 'overrides-initialized').exists():
            data = json.loads((self.directory / 'measurement_provenance.json').read_text())
            old = data.get('settings', {}).get('correction_overrides')
            if old:
                source = Path(old)
                if not source.is_dir():
                    source = self.directory / str(old).replace('\\', '/').split('/')[-1]
                if source.is_dir():
                    shutil.copytree(source, self.overrides, dirs_exist_ok=True)
            (self.path / 'overrides-initialized').write_text('1')
        for artifact, pending in self.data['pending'].items():
            if pending.get('bundle'):
                bundle=self.bundle_path(pending['bundle'])/'Override'
                shutil.copytree(bundle,self.overrides,dirs_exist_ok=True)
        return self.overrides

    def mark_pending(self, artifact):
        self.data['pending'][artifact] = dict(utc=now())
        self.save()

    def discard_pending(self, artifact):
        if artifact not in self.data['pending']:
            return
        settings=json.loads((self.directory/'measurement_provenance.json').read_text()).get('settings',{})
        old=settings.get('correction_overrides')
        source=Path(old) if old else None
        if source is not None and not source.is_dir():
            source=self.directory/str(old).replace('\\','/').split('/')[-1]
        for suffix in ('.json','.npz'):
            target=(self.overrides/artifact).with_suffix(suffix)
            previous=(source/artifact).with_suffix(suffix) if source is not None else None
            if previous is not None and previous.is_file():shutil.copy2(previous,target)
            else:target.unlink(missing_ok=True)
        del self.data['pending'][artifact]
        self.save()


def queue_items(rows, metric, session):
    from vesicle_metrics import metric_qc_flags
    items = []
    alignment = {}
    for original in rows:
        row = session.effective(original)
        decision = records(row)
        flags = metric_qc_flags(row, metric)
        if excluded(row):
            kind = 'excluded'
        elif row.get('_review_pending'):
            field_key = ('pending',row.get('mask_file'),row.get('signal_channel'))
            alignment.setdefault(field_key,[]).append(original)
            continue
        elif included(row):
            kind = 'included'
        elif 'alignment_unverified' in flags or 'alignment_reference_missing' in flags:
            kind='deferred' if decision.get(metric,{}).get('action')=='defer' else 'alignment'
            field_key = (kind,row.get('mask_file'), row.get('signal_channel'))
            alignment.setdefault(field_key, []).append(original)
            continue
        elif decision.get(metric, {}).get('action') == 'defer':
            kind = 'deferred'
        elif not finite(row, metric) or set(flags) - SOFT_FLAGS:
            kind = 'correction'
        elif flags:
            kind = 'warning'
        elif decision.get(metric, {}).get('action') == 'accept':
            kind = 'accepted'
        else:
            kind = 'ready'
        items.append(dict(kind=kind, rows=[original], key=identity(row), flags=flags))
    for (kind,mask, channel), group in alignment.items():
        items.append(dict(kind=kind, rows=group, key=json.dumps([mask, channel, 'field']),
                          flags=['review_recalculation_pending' if kind=='pending' else 'alignment_unverified'],field=True))
    order = {'alignment':0, 'warning':1, 'correction':2, 'deferred':3, 'pending':4,
             'ready':5, 'accepted':6, 'included':6, 'excluded':7}
    return sorted(items, key=lambda i:(order[i['kind']],str(i['rows'][0].get('image_file','')),i['key']))


def publish_session(session, mask_dir, signal_dir, destination, progress=None):
    """Publish decisions and remeasure edits or newly approved object placements."""
    from compute_ratio_summary import read_measurement_rows
    from vesicle_run import publish_run, _relocate_artifacts
    from vesicle_metrics import metric_qc_flags
    from vesicle_version import __version__
    source = session.directory
    if hashlib.sha256((source/'current_measurements.json').read_bytes()).hexdigest() != session.fingerprint:
        raise ValueError('Source run changed; reload it before publishing reviews.')
    source_rows, _ = read_measurement_rows(source)  # Verify all input run hashes.
    original_reviews = {identity(r):records(r) for r in source_rows}
    destination = Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError('Reviewed results require a new folder outside the source Results.')
    snapshot = copy.deepcopy(session.data)
    effective_rows = [session.effective(r) for r in source_rows]
    approval_recheck = any(placement_remeasurement_needed(r) for r in effective_rows)

    def operation(stage):
        if snapshot['pending'] or approval_recheck:
            from vesicle_corrections import rerun_review
            if progress: progress('Remeasuring saved edits and included objects using their reviewed geometry…')
            overrides = stage / 'approvals'
            shutil.copytree(session.prepare_overrides(), overrides)
            write_placement_approvals(overrides, effective_rows, source)
            temporary = stage/'r'
            rerun_review(source, mask_dir, signal_dir, overrides, temporary, progress)
            revised, _ = read_measurement_rows(temporary)
            if {identity(r) for r in revised} != {identity(r) for r in source_rows}:
                raise ValueError('Saved corrections would lose an object or change its identity. '
                                 'Your draft is retained; inspect the edited outlines before publishing again.')
            for path in list(temporary.iterdir()):
                shutil.move(str(path), stage/path.name)
            temporary.rmdir()
            shutil.rmtree(overrides)
            _relocate_artifacts(stage, temporary, stage)
        else:
            if progress: progress('Publishing review decisions; measurement values are unchanged…')
            # Use the sealed measurement inputs. Step 6 exports reflect decisions
            # from their own source run and must be regenerated on the new rows.
            current=json.loads((source/'current_measurements.json').read_text(encoding='utf-8'))
            names={r['name'] for r in current['files']+geometry_entries(current)}
            names.update(('current_measurements.json','measurement_provenance.json'))
            names.update(n for n in ('experiment_manifest.json','analysis_plan.json','channel_calibration.json') if (source/n).is_file())
            for name in names:
                relative=relative_artifact_path(name)
                target=stage/relative;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source/relative,target)
            if (source/'Review_overrides').is_dir():
                shutil.copytree(source/'Review_overrides',stage/'Review_overrides',dirs_exist_ok=True)
            _relocate_artifacts(stage, source, stage)
        if (source/'step6_plot_hierarchy.json').is_file():
            shutil.copy2(source/'step6_plot_hierarchy.json',stage/'step6_plot_hierarchy.json')
        manifest = json.loads((stage/'current_measurements.json').read_text())
        invalidated = []
        automatic_edges = []
        for entry in manifest['files']:
            file = stage/entry['name']
            with file.open(newline='', encoding='utf-8-sig') as handle:
                reader = csv.DictReader(handle); names = list(reader.fieldnames); data = list(reader)
            if COLUMN not in names: names.append(COLUMN)
            for row in data:
                key = identity(row)
                decisions = copy.deepcopy(snapshot['decisions'].get(key,original_reviews.get(key,{})))
                if row.get('correction_artifact') in snapshot['pending']:
                    for metric in list(decisions):
                        record=decisions[metric]
                        if record.get('action') != 'accept':
                            continue
                        pending=snapshot['pending'][row['correction_artifact']]
                        preview=session.previews.get(row['correction_artifact'],{}).get(key,{})
                        if pending.get('deferred') and not preview:
                            preview=session.rows.get(key,{})
                        same_basis=(keep_decision(record,pending) and bool(preview)
                                    and preview.get(metric)==row.get(metric)
                                    and unreviewed_flags(preview,metric)==unreviewed_flags(row,metric))
                        if not same_basis:
                            invalidated.append(dict(object=key, metric=metric))
                            del decisions[metric]
                if decisions.get('*', {}).get('source') == 'edge_default':
                    decisions.pop('*')
                if edge_default(row, decisions):
                    automatic_edges.append(key)
                    decisions['*'] = dict(action='exclude', source='edge_default',
                                          reason='QC: mask touches image border')
                # New or changed hard flags always remain enforced by apply_policy.
                row[COLUMN] = json.dumps(decisions, separators=(',', ':'))
                for name in names:
                    if name.endswith('_qc_eligible'):
                        metric = name[:-12]; reasons = metric_qc_flags(row, metric)
                        row[name] = not reasons and finite(row, metric)
                        if metric+'_qc_flags' in names: row[metric+'_qc_flags'] = ';'.join(reasons)
            with file.open('w',newline='',encoding='utf-8') as handle:
                writer = csv.DictWriter(handle,fieldnames=names);writer.writeheader();writer.writerows(data)
        audit = dict(schema_version=1, software_version=__version__, source_run_sha256=session.fingerprint,
                     reviewed_utc=now(), decisions=snapshot['decisions'], pending_fields=snapshot['pending'],
                     invalidated_acceptances=invalidated, automatic_edge_exclusions=automatic_edges,
                     policy='Unreviewed vesicles touching the native or aligned image border default to Exclude. Explicit Include applies to all metrics for this object in its signal channel, including legacy metric-keyed Include records. Exclude takes precedence. Included placements can be remeasured despite unresolved automatic field alignment, without certifying other objects. Missing or undefined metrics remain missing. Original QC flags are retained.')
        (stage/'review_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
        manifest['geometry_files'] = [r for r in geometry_entries(manifest) if r['name']!='review_audit.json']
        manifest['geometry_files'].append(dict(name='review_audit.json',sha256='sealed_by_publish_run'))
        listed={r['name'] for r in manifest['geometry_files']}
        for artifact in sorted((stage/'Review_overrides').glob('*')):
            name=artifact.relative_to(stage).as_posix()
            if artifact.is_file() and not is_system_metadata(artifact) and name not in listed:
                manifest['geometry_files'].append({'name':name,'sha256':'sealed_by_publish_run'})
        manifest['review_software_version'] = __version__
        (stage/'current_measurements.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        provenance = json.loads((stage/'measurement_provenance.json').read_text())
        provenance['review'] = audit
        (stage/'measurement_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    publish_run(destination, operation, review=True)
    return str(destination)


def next_revision(source):
    source=Path(source)
    base=re.sub(r'(?:_reviewed_\d{8}_\d{6}_\d{6}|_r\d{2,})+$','',source.name)
    for i in range(1,100000):
        path=source.with_name(f'{base[:36]}_r{i:02d}')
        if not path.exists() and not path.with_name(path.name+'.lock').exists():
            return path
    raise ValueError('No unused review revision name available.')


def recover_review(session, staged, destination, progress=None):
    """Publish a verified complete stage again, without remeasuring or changing it."""
    from vesicle_run import publish_run, _relocate_artifacts
    staged=Path(staged).resolve()
    manifest=json.loads((staged/'current_measurements.json').read_text(encoding='utf-8'))
    if manifest.get('publication_status')!='pending' or manifest.get('run_status')!='complete':
        raise ValueError('Select a complete retained pending review folder.')
    entries=manifest['files']+geometry_entries(manifest)
    if not any(r['name']=='review_audit.json' for r in entries):
        raise ValueError('The staged review has no sealed review audit.')
    for entry in entries:
        path=(staged/relative_artifact_path(entry['name'])).resolve()
        if not path.is_relative_to(staged) or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
            raise ValueError('Staged file failed verification: '+entry['name'])
    audit=json.loads((staged/'review_audit.json').read_text(encoding='utf-8'))
    fingerprint=hashlib.sha256((session.directory/'current_measurements.json').read_bytes()).hexdigest()
    if (fingerprint!=session.fingerprint or audit.get('source_run_sha256')!=fingerprint
        or audit.get('decisions')!=session.data['decisions'] or audit.get('pending_fields')!=session.data['pending']):
        raise ValueError('The retained files do not match the current source and review decisions.')
    if Path(destination).resolve().is_relative_to(staged):
        raise ValueError('Select a new sibling destination.')
    def operation(directory):
        shutil.copytree(staged,directory,dirs_exist_ok=True)
        _relocate_artifacts(directory,staged,directory)
    publish_run(destination,operation,review=True)
    return str(destination)
