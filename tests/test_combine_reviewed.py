import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication, QMessageBox
import compute_ratio_summary as stats
import vesicle_combine as mesh
from validation.v6_3_7.synthetic_runs import METRIC, corrections, make_source, write_json
from vesicle_combine_gui import CombineDialog
from vesicle_analysis_gui import AnalysisSummaryTab
from vesicle_review_session import ReviewSession


def inventory(paths):
    return {str(p):mesh.digest(p) for folder in paths for p in folder.rglob("*") if p.is_file()}


class CombinedProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.paths = [make_source(cls.root,i) for i in range(1,6)]
        cls.before = inventory([p.parent for p in cls.paths])
        cls.sources = [mesh.inspect_source(p) for p in cls.paths]

    @classmethod
    def tearDownClass(cls):
        try:
            if cls.before != inventory([p.parent for p in cls.paths]):
                raise AssertionError("One or more original Results, review drafts or Step 5 publications changed.")
        finally:
            cls.temp.cleanup()

    def test_reviewed_rows_and_run_wide_numeric_corrections(self):
        for count in range(2,6):
            with self.subTest(count=count):
                sources = self.sources[:count]
                rules = corrections(count)
                rules[-1].update(review_codes=True)
                rules[-1]["values"].update(sub_2={"1":"2","2":"1"},sub_3={"1":"4.5"})
                result = mesh.save_project(self.root/f"project{count}",sources,rules)
                rows,_ = stats.read_measurement_rows(result.parent)
                audit = mesh.get_json(result)
                self.assertEqual(len(audit["sources"]),count)
                self.assertEqual(len(rows),sum(len(s.rows) for s in sources))
                for i,src in enumerate(sources,1):
                    proj = [r for r in rows if r["_combined_source"]==f"S{i}"]
                    for old,new in zip(src.rows,proj):
                        for col in ("review_decisions","qc_flags",METRIC,"image_file","mask_file","vesicle_id","signal_channel"):
                            self.assertEqual(new[col],old[col])
                        self.assertEqual(new["replicate"],old["replicate"] if i==1 else str(i+1))
                        self.assertEqual(new["subsubcondition"],({"1":"2","2":"1"}[old["subsubcondition"]]
                                         if i==count else old["subsubcondition"]))
                        self.assertEqual(new["subsubsubcondition"],"4.5" if i==count and old["subsubsubcondition"]=="1" else old["subsubsubcondition"])
                item=audit["sources"][-1]
                rep=item["value_mappings"]["replicate"][0]
                self.assertEqual(rep["affected_images"],4)
                self.assertEqual(rep["affected_measurement_rows"],6)
                self.assertEqual(item["identifier_roles"],["Replicate","sub_2"])
                self.assertEqual(len({stats.image_stem(r) for r in rows}),8+4*(count-1))
                for qc in (True,False):
                    vals=stats.collect_values(rows,METRIC,qc,[],[],"561")
                    self.assertEqual(len(vals),14+(count-1)*5)

    def test_duplicates_numeric_validation_and_shared_replicates(self):
        with self.assertRaisesRegex(ValueError,"two to five"):
            mesh.check_sources(self.sources[:1])
        with self.assertRaisesRegex(ValueError,"two to five"):
            mesh.check_sources(self.sources+[self.sources[0]])
        with self.assertRaisesRegex(ValueError,"overlap"):
            mesh.check_sources([self.sources[0]]*2)
        with self.assertRaisesRegex(ValueError,"reused"):
            mesh.build(self.sources[:2],[{},{}])
        rows,a = mesh.build(self.sources[:2],[{},{"shared_replicates":["1"]}])
        self.assertEqual({r["replicate"] for r in rows},{"1","2"})
        self.assertEqual(a["sources"][1]["confirmed_same_biological_replicates"],["1"])
        for level,val,flag in (("sub_3","Lot B",True),("sub_2","Low",True),("sub_2","2",False),("replicate","1.2",False)):
            rules=corrections(2)
            rules[1].update(review_codes=flag)
            rules[1]["values"][level]={"1":val}
            with self.assertRaises(ValueError):
                mesh.build(self.sources[:2],rules)

    def test_review_lineage_overlap_guards_and_unpublished_changes(self):
        other = self.root/"copied";shutil.copytree(self.paths[0],other)
        with self.assertRaisesRegex(ValueError,"overlap"):
            mesh.check_sources([self.sources[0],mesh.inspect_source(other)])
        # A new publication and parent fingerprint but overlapping acquired files.
        current=mesh.get_json(other/"current_measurements.json")
        current["run_id"]="independently-reprocessed"
        audit=mesh.get_json(other/"review_audit.json");audit["source_run_sha256"]="0"*64
        write_json(other/"review_audit.json",audit)
        next(e for e in current["geometry_files"] if e["name"]=="review_audit.json")["sha256"]=mesh.digest(other/"review_audit.json")
        write_json(other/"current_measurements.json",current)
        with self.assertRaisesRegex(ValueError,"overlap"):
            mesh.check_sources([self.sources[0],mesh.inspect_source(other)])
        editable=mesh.inspect_source(other)
        session=ReviewSession(other,editable.rows)
        session.decide([editable.rows[0]],METRIC,"exclude")
        with self.assertRaisesRegex(ValueError,"unpublished"):
            mesh.inspect_source(other)
        base=self.root/"no_changes"
        shutil.copytree(self.paths[0].parent/"Results",base)
        with self.assertRaises(mesh.UnrecordedReview):
            mesh.inspect_source(base)
        self.assertIn("confirmed",mesh.inspect_source(base,True).info["review_status"])

    def test_output_is_separate_snapshot_is_standalone_and_checked(self):
        src,rules=self.sources[:2],corrections(2)
        for dest in (src[0].path,src[1].path/"nested"):
            with self.assertRaises(ValueError):
                mesh.save_project(dest,src,rules)
        project=mesh.save_project(self.root/"standalone",src,rules)
        with self.assertRaises(ValueError):
            mesh.save_project(project.parent,src,rules)
        with tempfile.TemporaryDirectory() as relocated:
            dest=Path(relocated)
            for name in (mesh.SNAPSHOT,mesh.PROJECT):
                shutil.copy2(project.parent/name,dest/name)
            (dest/"unrelated.csv").write_text("image_file,replicate\nwrong,9\n")
            self.assertEqual(len(stats.read_measurement_rows(dest)[0]),22)
            with (dest/mesh.SNAPSHOT).open("ab") as f:f.write(b"\n")
            with self.assertRaisesRegex(ValueError,"changed"):
                stats.read_measurement_rows(dest)

    def test_changed_source_since_preview_refused(self):
        folder=self.root/"changed"
        shutil.copytree(self.paths[1],folder)
        src=mesh.inspect_source(folder)
        with (folder/"experiment_manifest.json").open("ab") as f:f.write(b" ")
        with self.assertRaisesRegex(ValueError,"changed after preview"):
            mesh.save_project(self.root/"changed-project",[self.sources[0],src],corrections(2))

    def test_measured_tiffs_to_published_reviews_to_combined_plot_rows(self):
        import tifffile
        from scipy import ndimage as ndi
        from measure_vesicles import main
        from test_beads import fixture
        from vesicle_review_session import publish_session
        sources = []
        for day in (1,2):
            root = self.root/f"acquired day {day}"
            labels, signal, _ = fixture(seed=day)
            for name in ("Masks","Signal/561","Segmentation"):
                (root/name).mkdir(parents=True)
            tifffile.imwrite(root/"Masks/a_cp_masks.tif",labels)
            tifffile.imwrite(root/"Signal/561/a.tif",signal)
            tifffile.imwrite(root/"Segmentation/a.tif",ndi.sobel((labels>0).astype(float)))
            raw=dict(condition="Beads",condition_2="No condition 2",timepoint="30 min",subcondition="Sample",
                     subsubcondition="1",subsubsubcondition="0",replicate=1)
            manifest=root/"experiment_manifest.json"
            write_json(manifest,dict(manifest_version=4,source_root=str(root),identifier_roles=["sub_2","Replicate"],
                       segmentation_reference_kind="dic",segmentation_reference_dir="Segmentation",
                       records=[dict(raw,standardized_stem="a",image_number=1,wavelength="561",source_relative="Signal/561/a.tif")]))
            plan=root/"plan.json"
            write_json(plan,dict(plan_version=4,pool_replicates=True,rules=[dict(raw,include=True,
                       output_condition="Study beads",output_subcondition=f"Label on day {day}")]))
            base=root/"Results"
            self.assertEqual(main(["--mask-dir",str(root/"Masks"),"--signal-dir",str(root/"Signal"),"--out-dir",str(base),
                    "--micron-per-pixel",".23","--object-type","bead","--metadata-manifest",str(manifest),
                    "--analysis-plan",str(plan),"--camera-offset","100","--saturation-level","65535"]),0)
            rows,_=stats.read_measurement_rows(base)
            session=ReviewSession(base,rows)
            session.decide([rows[-1]],METRIC,"exclude")
            reviewed=root/"Results_r01"
            publish_session(session,None,None,reviewed)
            sources.append(mesh.inspect_source(reviewed))
        paths=[s.path.parent for s in sources]
        before=inventory(paths)
        result=mesh.save_project(self.root/"combined actual TIFFs",sources,[{},{"values":{"replicate":{"1":"2"}}}])
        rows,_=stats.read_measurement_rows(result.parent)
        self.assertEqual({r["analysis_subcondition"] for r in rows},{"Label on day 1"})
        detail=mesh.get_json(result)["sources"][1]
        self.assertIn("acquisition_sha256",detail["images"][0])
        label=detail["value_mappings"]["subcondition"][0]
        self.assertEqual(label["source_display_labels_by_row"],{"Label on day 2":len(sources[1].rows)})
        self.assertEqual(label["project_display_label"],"Label on day 1")
        self.assertEqual(sum(mesh.excluded(r) for r in rows),2)
        self.assertEqual(inventory(paths),before)

    def test_gui_preview_actual_step6_exports_and_reopen(self):
        wizard=CombineDialog(metrics=[METRIC],preferred=METRIC,channel="561")
        for src in self.sources:
            wizard.add_source(src)
        self.assertFalse(wizard.add_button.isEnabled())
        wizard.advance()
        self.assertEqual(wizard.tabs.count(),5)
        for i,(_,edits) in enumerate(wizard.editors[1:],3):
            edits["replicate","1"][0].setText(str(i))
            edits["subcondition","No pert"][0].setCurrentText("No perturbation")
        wizard.advance()
        self.assertEqual(wizard.stack.currentIndex(),2)
        self.assertEqual(wizard.numbers.rowCount(),2)
        wizard.close()
        w=CombineDialog(metrics=[METRIC],preferred=METRIC,channel="561")
        for s in self.sources[:2]:w.add_source(s)
        w.advance()
        code,edits=w.editors[1]
        edits["subcondition","No pert"][0].setCurrentText("No perturbation")
        edits["replicate","1"][0].setText("3")
        w.advance()
        vals={w.numbers.item(i,0).text():float(w.numbers.item(i,3).text()) for i in range(w.numbers.rowCount())}
        self.assertAlmostEqual(vals["No perturbation"],(104+98+115)/3,places=2)
        self.assertAlmostEqual(vals["CAPS"],(146+139+168)/3,places=2)
        with patch("vesicle_combine_gui.QFileDialog.getExistingDirectory",return_value=str(self.root)), \
             patch("PyQt6.QtWidgets.QInputDialog.getText",return_value=("wizard project",True)):
            w.advance()
        self.assertTrue(w.project.is_file())
        t=AnalysisSummaryTab()
        with patch.object(QMessageBox,"warning",side_effect=AssertionError), \
             patch.object(QMessageBox,"critical",side_effect=AssertionError),patch.object(QMessageBox,"information"):
            t.open_combined_project(w.project,"subcondition",METRIC,"561")
            self.assertEqual(t._current_metric(),METRIC)
            self.assertEqual(t.preview_target(),"experiment_bars")
            t.save_bar_figure.setChecked(True)
            t.plot_distribution.setChecked(True)
            t.plot_experiment_bars.setChecked(True)
            t.save_config.setChecked(True)
            t.save_csvs.setChecked(True)
            t.format_checks["png"].setChecked(True)
            t.run_analysis()
            self.assertIn("Saved ",t.log_text.toPlainText())
            folder=w.project.parent
            threshold_csv=next(p for p in folder.glob("analysis_summary*.csv") if p.stem.endswith("_561"))
            with threshold_csv.open(encoding="utf-8-sig",newline="") as f:
                self.assertEqual([int(r["n_replicates"]) for r in csv.DictReader(f)], [3,3])
            png=list(folder.glob("*.png"))
            self.assertTrue(any("experiment_bars" in p.name for p in png))
            self.assertTrue(any("distribution" in p.name for p in png))
            self.assertTrue(any("experiment_bars" not in p.name and "distribution" not in p.name for p in png))
            aggregate=list(folder.glob("*experiment_bars*csv"))
            outputs=[]
            for path in aggregate:
                with path.open(encoding="utf-8-sig",newline="") as f:outputs.extend(csv.DictReader(f))
            means={r["column"]:float(r["mean"]) for r in outputs if "n_experiments" in r and r.get("mean")}
            self.assertAlmostEqual(means["No perturbation"],317/3)
            self.assertAlmostEqual(means["CAPS"],151)
            t.open_combined_project(w.project)
            self.assertEqual(t.preview_target(),"experiment_bars")
            self.assertEqual(len(t._load_rows()[0]),22)
        t._preview_timer.stop()
        t.close()
        w.close()

