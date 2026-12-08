"""Cross-platform publication seals must ignore only OS sidecars."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from compute_ratio_summary import read_measurement_rows
from test_review_session import full_run, minimal_run, METRIC
from validation.v6_3_7.synthetic_runs import make_source, corrections
from vesicle_artifacts import geometry_entries, is_system_metadata, relative_artifact_path
from vesicle_combine import inspect_source, save_project
from vesicle_review_session import ReviewSession, publish_session, recover_review
from vesicle_run import _relocate_artifacts, _seal_manifest


def read_manifest(root):
    return json.loads((root / 'current_measurements.json').read_text(encoding='utf-8'))


def write_manifest(root, manifest):
    (root / 'current_measurements.json').write_text(json.dumps(manifest), encoding='utf-8')


def add_entry(root, name, contents=b'original artifact', present=True, changed=False):
    manifest = read_manifest(root)
    manifest['geometry_files'].append(dict(name=name, sha256=hashlib.sha256(contents).hexdigest()))
    write_manifest(root, manifest)
    if present:
        path = root / relative_artifact_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'changed' if changed else contents)


def inventory(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


class SystemMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / 'Results'
        self.rows = minimal_run(self.run)

    def test_only_known_system_sidecars_are_ignored(self):
        for name in ('Corrections/desktop.ini', 'Review_overrides/DESKTOP.INI', 'Thumbs.db',
                     'Measurement_geometry/.DS_Store', 'Corrections/._outline.json',
                     r'Corrections\desktop.ini'):
            with self.subTest(name=name):
                self.assertTrue(is_system_metadata(name))
        for name in ('outline.json', '.outline.json', 'desktop.ini.json', 'desktop.ini.tif',
                     'field.desktop.ini', 'geometry.npz', 'review_audit.json', 'data.csv'):
            with self.subTest(name=name):
                self.assertFalse(is_system_metadata(name))

    def test_old_manifest_missing_changed_and_added_sidecars_are_read_only(self):
        for name in ('Corrections/desktop.ini', 'Review_overrides/desktop.ini',
                     'Measurement_geometry/.DS_Store', 'Corrections/Thumbs.db',
                     'Corrections/._outline.json'):
            add_entry(self.run, name, present=False)
        add_entry(self.run, 'Corrections/DESKTOP.INI', changed=True)
        (self.run / '._data.csv').write_bytes(b'\x00AppleDouble, not CSV')
        before = inventory(self.run)
        self.assertEqual(read_measurement_rows(self.run)[0], self.rows)
        self.assertEqual(inventory(self.run), before)

    def test_missing_or_changed_scientific_artifacts_still_fail(self):
        for name in ('Corrections/outline.json', 'Review_overrides/edit.npz',
                     'Measurement_geometry/mask.tif', 'review_audit.json',
                     'Corrections/.unknown.json', 'Corrections/desktop.ini.json'):
            for present in (False, True):
                with self.subTest(name=name, present=present):
                    manifest = read_manifest(self.run)
                    manifest['geometry_files'] = []
                    write_manifest(self.run, manifest)
                    add_entry(self.run, name, present=present, changed=True)
                    with self.assertRaisesRegex(ValueError, 'Geometry artifact is missing or changed'):
                        read_measurement_rows(self.run)

    def test_measurement_seal_still_fails_even_with_ignored_metadata(self):
        add_entry(self.run, 'Corrections/desktop.ini', present=False)
        with (self.run / 'data.csv').open('ab') as handle:
            handle.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'Current measurement file is missing or changed'):
            read_measurement_rows(self.run)

    def test_paths_are_validated_before_metadata_is_ignored_on_either_os(self):
        for name in ('../desktop.ini', '/desktop.ini', r'..\desktop.ini',
                     r'C:\desktop.ini', r'C:desktop.ini', r'\desktop.ini',
                     r'\\server\share\desktop.ini', 'Corrections/../desktop.ini', '', '.'):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, 'Invalid geometry artifact path'):
                    geometry_entries({'geometry_files': [{'name': name}]})
        self.assertEqual(relative_artifact_path(r'Corrections\outline.json'), Path('Corrections/outline.json'))

    def test_sealing_strips_old_metadata_but_retains_real_hashes(self):
        add_entry(self.run, 'Corrections/desktop.ini', present=False)
        add_entry(self.run, 'Corrections/._outline.json', contents=b'\x00binary sidecar')
        add_entry(self.run, 'Corrections/outline.json', contents=b'{}')
        manifest = _seal_manifest(self.run, 'new-run', 'published')
        self.assertEqual([e['name'] for e in manifest['geometry_files']], ['Corrections/outline.json'])
        self.assertEqual(read_measurement_rows(self.run)[0], self.rows)
        # Relocating a publication must never parse binary AppleDouble JSON/CSV files.
        (self.run / '._data.csv').write_bytes(b'\xff\x00')
        before = inventory(self.run)
        _relocate_artifacts(self.run, '/old', '/new')
        self.assertEqual(inventory(self.run), before)

    def test_republishing_legacy_review_keeps_source_and_draft_unchanged(self):
        add_entry(self.run, 'Corrections/desktop.ini', present=False)
        add_entry(self.run, 'Review_overrides/.DS_Store', changed=True)
        add_entry(self.run, 'Review_overrides/._outline.json', contents=b'\x00binary sidecar')
        add_entry(self.run, 'Corrections/outline.json', contents=b'{}')
        session = ReviewSession(self.run, self.rows)
        session.decide([self.rows[-1]], METRIC, 'exclude')
        before = inventory(self.root)
        reviewed = self.root / 'Results_r01'
        publish_session(session, None, None, reviewed)
        after = {n: h for n, h in inventory(self.root).items() if not n.startswith('Results_r01/')}
        self.assertEqual(after, before)
        manifest = read_manifest(reviewed)
        self.assertFalse(any(is_system_metadata(e['name']) for e in manifest['geometry_files']))
        self.assertIn('review_audit.json', [e['name'] for e in manifest['geometry_files']])
        self.assertEqual(len(read_measurement_rows(reviewed)[0]), len(self.rows))

    def test_new_step4_measurements_do_not_seal_folder_metadata(self):
        import measure_vesicles
        process_full = measure_vesicles._process_full

        def seed_folder_metadata(mask_dir, signal_dir, out_dir, options):
            folder = out_dir / 'Corrections'
            folder.mkdir(exist_ok=True)
            for name in ('desktop.ini', '.DS_Store', 'Thumbs.db', '._outline.json'):
                (folder / name).write_bytes(b'\x00binary OS metadata')
            result = process_full(mask_dir, signal_dir, out_dir, options)
            # Check the measurement manifest before the publication seal, too.
            entries = read_manifest(out_dir)['geometry_files']
            self.assertTrue(entries)
            self.assertFalse(any(is_system_metadata(e['name']) for e in entries))
            return result

        with patch.object(measure_vesicles, '_process_full', side_effect=seed_folder_metadata):
            rows = full_run(self.root / 'measured', images=1)
        self.assertTrue(rows)
        self.assertFalse(any(is_system_metadata(e['name']) for e in
                             read_manifest(self.root / 'measured/Results')['geometry_files']))

    def test_recovering_legacy_stage_ignores_metadata_but_checks_real_seals(self):
        session = ReviewSession(self.run, self.rows)
        session.decide([self.rows[-1]], METRIC, 'exclude')
        staged = self.root / 'retained-stage'
        publish_session(session, None, None, staged)
        manifest = read_manifest(staged)
        manifest['publication_status'] = 'pending'
        write_manifest(staged, manifest)
        add_entry(staged, 'Corrections/desktop.ini', present=False)
        before = inventory(staged)
        recovered = self.root / 'recovered'
        recover_review(session, staged, recovered)
        self.assertEqual(inventory(staged), before)
        self.assertEqual(len(read_measurement_rows(recovered)[0]), len(self.rows))
        with (staged / 'data.csv').open('ab') as handle:
            handle.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'Staged file failed verification'):
            recover_review(session, staged, self.root / 'must-not-exist')
        self.assertFalse((self.root / 'must-not-exist').exists())

    def test_two_to_five_sources_keep_measurements_decisions_and_original_manifests(self):
        paths = [make_source(self.root, i) for i in range(1, 6)]
        for i, path in enumerate(paths):
            add_entry(path, 'Corrections/desktop.ini', present=i % 2 == 0, changed=True)
        before = {str(p): inventory(p.parent) for p in paths}
        sources = [inspect_source(p) for p in paths]
        for n in range(2, 6):
            with self.subTest(sources=n):
                project = save_project(self.root / f'combined-{n}', sources[:n], corrections(n))
                rows, _ = read_measurement_rows(project.parent)
                self.assertEqual(len(rows), sum(len(s.rows) for s in sources[:n]))
                for i, source in enumerate(sources[:n], 1):
                    projected = [r for r in rows if r['_combined_source'] == f'S{i}']
                    for old, new in zip(source.rows, projected):
                        for column in (METRIC, 'review_decisions', 'qc_flags', 'vesicle_id'):
                            self.assertEqual(new[column], old[column])
        self.assertEqual({str(p): inventory(p.parent) for p in paths}, before)


if __name__ == '__main__':
    unittest.main()
