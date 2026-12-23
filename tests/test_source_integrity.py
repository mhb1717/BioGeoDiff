"""Static checks; no fabricated biological data or model weights."""
import ast, csv, hashlib, json, pathlib, unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
class ReleaseChecks(unittest.TestCase):
    def test_all_python_parses(self):
        for p in ROOT.rglob("*.py"):
            compile(p.read_bytes(),str(p),"exec")
    def test_manifest(self):
        for row in json.loads((ROOT/"docs/source_manifest.json").read_text()):
            self.assertEqual(hashlib.sha256((ROOT/row["path"]).read_bytes()).hexdigest(),row["release_sha256"],row["path"])
    def test_geometry_source(self):
        v=json.loads((ROOT/"reported_results/provenance.json").read_text())
        self.assertEqual(hashlib.sha256((ROOT/"models/geometry_core.py").read_bytes()).hexdigest(),v["extracted_base_source_sha256"])
    def test_integrated_classes(self):
        def classes(path):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse((ROOT/path).read_text()).body if isinstance(n,ast.ClassDef)}
        c=classes("models/integrated.py")
        self.assertEqual(set(c),{"GeometryBranch","Fusion","Reconstruct"})
        for file in ("pipeline/training/train.py","pipeline/validation/test.py","pipeline/generation/generate.py"):
            found=classes(file)
            self.assertEqual({n:found[n] for n in c},c)
    def test_reported_metrics(self):
        with (ROOT/"reported_results/heldout_inverse_folding.csv").open() as f:
            rows={r["protocol"]:r for r in csv.DictReader(f)}
        self.assertEqual(len(rows),8)
        self.assertGreater(float(rows["integrated_reconstructed"]["accuracy"]),float(rows["esm_reconstructed"]["accuracy"]))
        self.assertLess(float(rows["integrated_native"]["accuracy"]),float(rows["esm_native"]["accuracy"]))
    def test_catalog(self):
        for row in json.loads((ROOT/"docs/stages.json").read_text()).values():
            self.assertTrue((ROOT/row["path"]).is_file())
    def test_checkpoint_manifest(self):
        prov=json.loads((ROOT/"reported_results/provenance.json").read_text())
        ck=json.loads((ROOT/"checkpoints/manifest.json").read_text())
        self.assertEqual(ck["files"][0]["sha256"],prov["checkpoint_sha256"])
        self.assertEqual(len(ck["files"]),3)
if __name__=="__main__": unittest.main()
