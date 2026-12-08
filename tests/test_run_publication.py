"""Fault-injection coverage for Windows output publication and lock recovery."""
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import tempfile
import unittest
from unittest.mock import patch
import vesicle_run as vr
from compute_ratio_summary import read_measurement_rows


def windows_error(code=32):
    error = PermissionError('simulated Windows sharing/access failure')
    error.winerror = code
    return error


def write_run(stage):
    geometry = stage / 'Measurement_geometry'
    geometry.mkdir()
    (geometry / 'mask.tif').write_bytes(b'fixture geometry bytes')
    (geometry / 'geometry.json').write_text(json.dumps(dict(mask=str(geometry / 'mask.tif'))))
    with (stage / 'objects.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['vesicle_id', 'geometry_mask_file'])
        writer.writerow([1, str(geometry / 'mask.tif')])
    (stage / 'measurement_provenance.json').write_text(json.dumps(dict(geometry=str(geometry / 'mask.tif'))))
    def entry(name):
        return dict(name=name, sha256=hashlib.sha256((stage / name).read_bytes()).hexdigest())
    (stage / 'current_measurements.json').write_text(json.dumps(dict(manifest_version=1,
        run_status='complete', files=[entry('objects.csv')],
        geometry_files=[entry('Measurement_geometry/mask.tif'), entry('Measurement_geometry/geometry.json')])))


def verify_retained(stage):
    manifest = json.loads((stage / 'current_measurements.json').read_text())
    assert manifest['publication_status'] == 'pending'
    for entry in manifest['files'] + manifest.get('geometry_files', []):
        assert hashlib.sha256((stage / entry['name']).read_bytes()).hexdigest() == entry['sha256']
    assert json.loads((stage / 'measurement_provenance.json').read_text())['geometry'] == str(stage / 'Measurement_geometry/mask.tif')
    with (stage / 'objects.csv').open() as handle:
        assert next(csv.DictReader(handle))['geometry_mask_file'] == str(stage / 'Measurement_geometry/mask.tif')


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.out = self.root / 'Results'
        self.lock = self.root / 'Results.lock'
        self.output = io.StringIO()
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(self.output))
        self.sleep = self.stack.enter_context(patch.object(vr.time, 'sleep'))

    def test_transient_windows_rename_failures_retry_and_publish(self):
        original = Path.rename
        for code in (5,32,33):
            with self.subTest(winerror=code):
                calls=[]
                def rename(source,target):
                    if '.pending-' in source.name:
                        calls.append(source)
                        if len(calls) <= 2: raise windows_error(code)
                    return original(source,target)
                with patch.object(Path,'rename',rename): vr.publish_run(self.out,write_run)
                self.assertEqual(len(calls),3)
                rows,_=read_measurement_rows(self.out)
                self.assertEqual(rows[0]['geometry_mask_file'],str(self.out/'Measurement_geometry/mask.tif'))
                self.assertFalse(self.lock.exists())
                self.assertFalse(list(self.root.glob('Results.pending-*')))

    def test_persistent_rename_failure_restores_old_and_retains_new(self):
        self.out.mkdir();(self.out/'old.csv').write_bytes(b'unchanged old results')
        original=Path.rename
        def rename(source,target):
            if '.pending-' in source.name: raise windows_error()
            return original(source,target)
        with patch.object(Path,'rename',rename), self.assertRaisesRegex(RuntimeError,'Staged files were retained'):
            vr.publish_run(self.out,write_run)
        self.assertEqual((self.out/'old.csv').read_bytes(),b'unchanged old results')
        stage,=self.root.glob('Results.pending-*')
        verify_retained(stage)
        self.assertFalse(self.lock.exists())
        self.assertFalse(list(self.root.glob('Results.previous-*')))
        with self.assertRaisesRegex(ValueError,'not published'): read_measurement_rows(stage)

    def test_locked_old_output_is_untouched_and_completed_work_retained(self):
        self.out.mkdir();(self.out/'old.csv').write_bytes(b'original')
        original=Path.rename
        def rename(source,target):
            if source==self.out: raise windows_error(5)
            return original(source,target)
        with patch.object(Path,'rename',rename), self.assertRaises(RuntimeError):
            vr.publish_run(self.out,write_run)
        self.assertEqual((self.out/'old.csv').read_bytes(),b'original')
        stage,=self.root.glob('Results.pending-*');verify_retained(stage)
        self.assertFalse(self.lock.exists())

    def test_failed_rollback_keeps_both_sets_and_reports_backup(self):
        self.out.mkdir();(self.out/'old.csv').write_bytes(b'original')
        original=Path.rename
        def rename(source,target):
            if '.pending-' in source.name or '.previous-' in source.name: raise windows_error()
            return original(source,target)
        with patch.object(Path,'rename',rename), self.assertRaisesRegex(RuntimeError,'Previous results remain'):
            vr.publish_run(self.out,write_run)
        backup,=self.root.glob('Results.previous-*')
        self.assertEqual((backup/'old.csv').read_bytes(),b'original')
        stage,=self.root.glob('Results.pending-*');verify_retained(stage)
        self.assertFalse(self.lock.exists())

    def test_cleanup_failure_preserves_original_error_and_releases_lock(self):
        def fail(stage):
            (stage/'partial.txt').write_text('incomplete')
            raise ValueError('invalid image')
        with patch.object(vr.shutil,'rmtree',side_effect=windows_error()), self.assertRaisesRegex(ValueError,'invalid image'):
            vr.publish_run(self.out,fail)
        self.assertFalse(self.lock.exists())
        self.assertEqual(len(list(self.root.glob('Results.pending-*'))),1)
        self.assertIn('Incomplete staged files remain',self.output.getvalue())

    def test_lock_release_failure_does_not_hide_original_error(self):
        original=Path.unlink
        def unlink(path,*args,**kwargs):
            if path==self.lock: raise windows_error()
            return original(path,*args,**kwargs)
        def fail(stage): raise ValueError('invalid image')
        with patch.object(Path,'unlink',unlink), self.assertRaisesRegex(ValueError,'invalid image'):
            vr.publish_run(self.out,fail)
        self.assertTrue(self.lock.exists())
        self.assertIn('Could not release',self.output.getvalue())

    def test_staging_creation_failure_releases_lock(self):
        with patch.object(vr.tempfile,'mkdtemp',side_effect=OSError('no space')), self.assertRaisesRegex(OSError,'no space'):
            vr.publish_run(self.out,write_run)
        self.assertFalse(self.lock.exists())

    def test_existing_legacy_or_owned_locks_are_never_removed(self):
        for contents in ('',json.dumps(dict(pid=123,host='lab-pc',started_utc='test'))):
            self.lock.write_text(contents)
            with patch.object(vr.tempfile,'mkdtemp') as stage, self.assertRaisesRegex(RuntimeError,'Output is locked'):
                vr.publish_run(self.out,write_run)
            stage.assert_not_called()
            self.assertEqual(self.lock.read_text(),contents)

    def test_lock_records_host_process_and_run_identity(self):
        captured={}
        def operation(stage):
            captured.update(json.loads(self.lock.read_text()))
            write_run(stage)
        vr.publish_run(self.out,operation)
        self.assertEqual(captured['pid'],os.getpid())
        self.assertTrue(captured['host'])
        manifest=json.loads((self.out/'current_measurements.json').read_text())
        self.assertEqual(captured['run_id'],manifest['run_id'])

    def test_changed_lock_owner_is_preserved(self):
        def operation(stage):
            self.lock.write_text(json.dumps(dict(run_id='another-owner')))
            write_run(stage)
        vr.publish_run(self.out,operation)
        self.assertEqual(json.loads(self.lock.read_text())['run_id'],'another-owner')
        self.assertIn('ownership changed',self.output.getvalue())

    def test_non_windows_permission_error_is_not_retried(self):
        with patch.object(Path,'rename',side_effect=PermissionError('real permission denied')) as rename:
            with self.assertRaises(RuntimeError): vr.publish_run(self.out,write_run)
        self.assertEqual(rename.call_count,1)
        self.sleep.assert_not_called()
        stage,=self.root.glob('Results.pending-*');verify_retained(stage)

    def test_windows_json_and_csv_paths_are_relocated_after_decoding(self):
        source=PureWindowsPath(r'C:\Data folder\Results.pending-test')
        target=PureWindowsPath(r'C:\Data folder\Results')
        payload=dict(path=str(source/'Measurement_geometry'/'mask.tif'),
                     nested=[dict(path=str(source/'objects.csv'))],
                     unchanged=str(source)+'-different\\mask.tif')
        path=self.root/'paths.json';path.write_text(json.dumps(payload))
        with (self.root/'paths.csv').open('w',newline='') as handle:
            csv.writer(handle).writerows([['geometry','description'],[payload['path'],'unchanged, comma']])
        vr._relocate_artifacts(self.root,source,target)
        updated=json.loads(path.read_text())
        self.assertEqual(updated['path'],str(target/'Measurement_geometry'/'mask.tif'))
        self.assertEqual(updated['nested'][0]['path'],str(target/'objects.csv'))
        self.assertEqual(updated['unchanged'],payload['unchanged'])
        with (self.root/'paths.csv').open() as handle:
            rows=list(csv.reader(handle))
        self.assertEqual(rows[1],[updated['path'],'unchanged, comma'])
