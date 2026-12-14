#!/usr/bin/env python3
"""Tests for the release package: its layout, its Python floor and its pinned requirements."""

import ast
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import package  # noqa: E402


def rewrite(source, dest, change):
    """Copies a tar.gz, letting `change(members)` edit the (TarInfo, bytes) list first."""
    with tarfile.open(source, "r:gz") as tar:
        members = [(m, tar.extractfile(m).read()) for m in tar]
    change(members)
    with tarfile.open(dest, "w:gz") as tar:
        for info, data in members:
            if info.isreg():
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                info.size = 0
                tar.addfile(info)


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.src = self.dir / "src"
        self.src.mkdir()
        (self.src / ".release-please-manifest.json").write_text('{".":"1.2.3"}', encoding="utf-8")
        for name in package.FILES:
            (self.src / name).write_bytes((ROOT / name).read_bytes())
        self.archive = package.build("1.2.3", self.dir / "dist", self.src)

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_is_reproducible_and_exact(self):
        again = package.build("1.2.3", self.dir / "again", self.src)
        self.assertEqual(self.archive.read_bytes(), again.read_bytes())
        self.assertEqual(self.archive.name, "realmark_1.2.3_any.tar.gz")
        files = package.check(self.archive, self.dir / "out")
        self.assertEqual(sorted(files), ["ripal.py", "ripal_sim.py"])
        self.assertEqual((self.dir / "out" / "ripal.py").read_bytes(), (ROOT / "ripal.py").read_bytes())
        package.verify(self.dir / "dist")

    def test_build_rejects_a_version_that_is_not_the_release(self):
        with self.assertRaises(SystemExit):
            package.build("v1.2.3", self.dir / "bad", self.src)

    def test_build_rejects_a_version_that_disagrees_with_the_manifest(self):
        with self.assertRaisesRegex(SystemExit, "says 1.2.3, not 1.2.4"):
            package.build("1.2.4", self.dir / "bad", self.src)

    def test_check_rejects_a_changed_layout(self):
        def extra(members):
            info = tarfile.TarInfo("README.md")
            info.mode = 0o755
            members.append((info, b"x"))

        def nested(members):
            members[0][0].name = "realmark/ripal.py"

        def not_executable(members):
            members[0][0].mode = 0o644

        def link(members):
            members[1][0].type = tarfile.SYMTYPE
            members[1][0].linkname = "ripal.py"

        def missing(members):
            del members[1]

        def broken(members):
            members[0] = (members[0][0], b"def (:\n")

        for change in (extra, nested, not_executable, link, missing, broken):
            with self.subTest(change.__name__):
                bad = self.dir / f"{change.__name__}.tar.gz"
                rewrite(self.archive, bad, change)
                with self.assertRaises((SystemExit, SyntaxError)):
                    package.check(bad)

    def test_verify_rejects_changed_bytes(self):
        self.archive.write_bytes(self.archive.read_bytes() + b"\0")
        with self.assertRaises(SystemExit):
            package.verify(self.dir / "dist")


class RuntimeTests(unittest.TestCase):
    def test_old_python_gets_a_message_not_a_traceback(self):
        code = ("import runpy, sys; sys.version_info = (3, 9, 6); "
                f"runpy.run_path({str(ROOT / 'ripal.py')!r}, run_name='__main__')")
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("RealMark needs Python 3.10 or newer", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_cards_render_on_a_legacy_locale(self):
        # Windows pipes and files default to cp1252, which cannot hold the card's box characters.
        env = {k: v for k, v in os.environ.items() if k != "PYTHONIOENCODING"}
        env.update(PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", LC_ALL="C", LANG="C")
        with tempfile.TemporaryDirectory() as tmp:
            card = Path(tmp) / "card.txt"
            proc = subprocess.run([sys.executable, str(ROOT / "ripal.py"), "--render",
                                   str(ROOT / "examples/realmark-glm-5.3-flash.json"), "--color", "never",
                                   "--card-output", str(card)], capture_output=True, env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
            self.assertIn("RIPAL Score", card.read_text(encoding="utf-8"))
            self.assertIn("╭".encode("utf-8"), proc.stdout)

    def test_the_package_needs_nothing_but_the_standard_library(self):
        allowed = sys.stdlib_module_names | {Path(name).stem for name in package.FILES}  # ripal_sim imports ripal
        for name in package.FILES:
            tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                modules = ([a.name for a in node.names] if isinstance(node, ast.Import)
                           else [node.module] if isinstance(node, ast.ImportFrom) and not node.level else [])
                for module in modules:
                    self.assertIn(module.split(".")[0], allowed, f"{name} imports {module}")

    def test_render_requirements_are_pinned_with_hashes(self):
        text = (ROOT / "skills/realmark/scripts/requirements.txt").read_text(encoding="utf-8")
        requirements = re.findall(r"^([A-Za-z0-9_.-]+)==\S+ \\\n(?:    --hash=sha256:[0-9a-f]{64}(?: \\)?\n)+",
                                  text, re.M)
        self.assertIn("playwright", requirements)
        self.assertEqual(len(requirements), len(re.findall(r"^[A-Za-z0-9_.-]+==", text, re.M)))


if __name__ == "__main__":
    unittest.main()
