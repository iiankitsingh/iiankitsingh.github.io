"""Offline provenance checking (no external requests or project code execution)."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from verify_research_snapshots import MANIFEST,CATALOG,validate,verify


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.catalog=json.loads(CATALOG.read_text(encoding="utf-8"))

    def test_exact_catalog_membership_and_complete_metadata(self):
        projects=validate(self.manifest,self.catalog)
        self.assertEqual(len(projects),9)
        self.assertEqual(sum(len(p["artifacts"]) for p in projects.values()),27)
        self.assertTrue(all(p["artifacts"][0]["path"]=="README.md" for p in projects.values()))

    def test_invalid_manifest_fields_rejected(self):
        for edit in (
            lambda m: m["projects"].pop(),
            lambda m: m["projects"].append(copy.deepcopy(m["projects"][0])),
            lambda m: m["projects"][0].update(commit="main"),
            lambda m: m["projects"][0].update(tree=m["projects"][0]["commit"]),
            lambda m: m["projects"][0]["artifacts"][0].update(sha256="not-a-hash"),
            lambda m: m["projects"][0]["artifacts"][0].update(bytes=True),
            lambda m: m["projects"][0]["artifacts"][1].update(path="README.md"),
            lambda m: m["projects"][0]["artifacts"][1].update(role="methods-readme"),
            lambda m: m.update(observed_date_ist="not-a-date"),
        ):
            bad=copy.deepcopy(self.manifest);edit(bad)
            with self.assertRaises(ValueError):
                validate(bad,self.catalog)

    def test_offline_exact_byte_mismatch_and_missing(self):
        # Fictional local byte fixture; actual public artifact verification is
        # performed independently against all 27 fetched pinned files.
        projects=validate(self.manifest,self.catalog)
        slug=next(iter(projects));project=copy.deepcopy(projects[slug])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for index,artifact in enumerate(project["artifacts"]):
                data=f"fictional sample {index}\n".encode()
                artifact.update(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                                git_blob_sha1=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest())
                target=root/slug/artifact["path"]
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
            records=verify(root,{slug:project})
            self.assertEqual([r["status"] for r in records],["match"]*3)
            changed=root/slug/project["artifacts"][0]["path"]
            changed.write_bytes(changed.read_bytes().replace(b"fictional",b"Fictional"))
            (root/slug/project["artifacts"][1]["path"]).unlink()
            records=verify(root,{slug:project})
            self.assertEqual([r["status"] for r in records],["mismatch","missing_or_unreadable","match"])

    def test_actual_cli_missing_files_and_unknown_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=[sys.executable,str(ROOT/"tools/verify_research_snapshots.py"),tmp,"--project"]
            first=self.manifest["projects"][0]["slug"]
            result=subprocess.run([*args,first],capture_output=True)
            self.assertEqual(result.returncode,1)
            self.assertIn(b"0/3 selected files match",result.stdout)
            result=subprocess.run([*args,"not-listed"],capture_output=True)
            self.assertEqual(result.returncode,2)
            self.assertIn(b"Project is not in the catalog",result.stderr)


if __name__=="__main__":
    unittest.main()
