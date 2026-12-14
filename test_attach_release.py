#!/usr/bin/env python3
"""Tests for scripts/attach_release.sh against a fake `gh`: what it uploads, publishes and refuses."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "scripts" / "attach_release.sh"
sys.path.insert(0, str(ROOT / "scripts"))
import package  # noqa: E402

# Serves $FAKE_GH/release.json for `release view` and records every other call in $FAKE_GH/calls.
FAKE_GH = """#!/usr/bin/env bash
case "$1 $2" in
  "release view") [ -f "$FAKE_GH/release.json" ] && cat "$FAKE_GH/release.json" ;;
  *) echo "$*" >> "$FAKE_GH/calls" ;;
esac
"""
BOT = {"login": "kindling-release-bot[bot]"}


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq") and os.name != "nt", "needs bash and jq")
class AttachReleaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tmp = Path(self.tmp.name)
        self.fake = tmp / "fake"
        self.fake.mkdir()
        (self.fake / "gh").write_text(FAKE_GH, encoding="utf-8")
        (self.fake / "gh").chmod(0o755)
        src = tmp / "src"
        src.mkdir()
        (src / ".release-please-manifest.json").write_text('{".":"1.2.3"}', encoding="utf-8")
        for name in package.FILES:
            (src / name).write_bytes((ROOT / name).read_bytes())
        self.dist = tmp / "dist"
        self.archive = package.build("1.2.3", self.dist, src)
        self.digests = {p.name: "sha256:" + package.sha256(p.read_bytes()) for p in self.dist.iterdir()}

    def tearDown(self):
        self.tmp.cleanup()

    def release(self, draft=True, assets=(), author=BOT):
        data = {"isDraft": draft, "author": author,
                "assets": [{"name": n, "digest": d} for n, d in assets]}
        (self.fake / "release.json").write_text(json.dumps(data), encoding="utf-8")

    def run_script(self):
        env = {**os.environ, "PATH": f"{self.fake}{os.pathsep}{os.environ['PATH']}", "FAKE_GH": str(self.fake),
               "TAG": "v1.2.3", "VERSION": "1.2.3", "DIST": str(self.dist),
               "RELEASE_WAIT_TRIES": "2", "RELEASE_WAIT_SECONDS": "0"}
        proc = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
        calls = (self.fake / "calls").read_text(encoding="utf-8").splitlines() if (self.fake / "calls").exists() else []
        return proc, calls

    def test_a_draft_gets_both_assets_then_becomes_a_non_latest_prerelease(self):
        self.release()
        proc, calls = self.run_script()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(calls, [
            f"release upload v1.2.3 {self.dist / 'realmark_1.2.3_any.tar.gz'}",
            f"release upload v1.2.3 {self.dist / 'SHA256SUMS'}",
            "release edit v1.2.3 --draft=false --prerelease --latest=false",
        ])

    def test_a_retry_uploads_only_what_is_missing(self):
        self.release(assets=[("realmark_1.2.3_any.tar.gz", self.digests["realmark_1.2.3_any.tar.gz"])])
        proc, calls = self.run_script()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual([c.split()[1] for c in calls], ["upload", "edit"])
        self.assertIn("SHA256SUMS", calls[0])

    def test_a_different_asset_is_never_replaced(self):
        self.release(assets=[("SHA256SUMS", "sha256:" + "0" * 64)])
        proc, calls = self.run_script()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("refusing to replace", proc.stderr)
        self.assertEqual(calls, [])

    def test_a_published_release_is_only_checked(self):
        self.release(draft=False, assets=list(self.digests.items()))
        proc, calls = self.run_script()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(calls, [])

    def test_a_published_release_missing_an_asset_fails(self):
        self.release(draft=False, assets=[("SHA256SUMS", self.digests["SHA256SUMS"])])
        proc, calls = self.run_script()
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(calls, [])

    def test_a_draft_from_someone_else_is_refused(self):
        self.release(author={"login": "someone"})
        proc, calls = self.run_script()
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(calls, [])

    def test_a_missing_release_fails(self):
        proc, calls = self.run_script()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no release for v1.2.3", proc.stderr)


if __name__ == "__main__":
    unittest.main()
