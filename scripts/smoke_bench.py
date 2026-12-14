#!/usr/bin/env python3
"""Run `kindling bench` against an unpacked RealMark package and a package-local simulator.

This is the CLI's own invocation: `kindling bench --url ... --realmark <package>/ripal.py`, run with the default
interpreter name the CLI uses (`python3`, or `python` on Windows). It checks the machine-readable report, the telemetry
file and the rendered card, then repeats with --probe-only.

  smoke_bench.py --package-dir DIR --expect-cli 0.4.7 --expect-python 3.10 -- node path/to/kindling.js
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MODEL = "virtual-model"  # what ripal_sim.py serves
DEFAULT_PYTHON = "python" if os.name == "nt" else "python3"  # the CLI's DEFAULT_PYTHON_BIN


def strict_json(text):
    def reject(value):
        raise AssertionError(f"non-standard JSON constant: {value}")

    return json.loads(text, parse_constant=reject)


def run(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, encoding="utf-8", timeout=600, **kwargs)


def bench(kindling, url, ripal, work, name, *extra):
    out, telemetry, card = (work / f"{name}{suffix}" for suffix in (".json", ".telemetry.json", ".card.txt"))
    cmd = [*kindling, "bench", "--url", url, "--model", MODEL, "--state-dir", str(work / "state"),
           "--realmark", str(ripal), "--json", "--out", str(out), "--telemetry-out", str(telemetry),
           "--card-out", str(card), *extra]
    env = {**os.environ, "KINDLING_OFFLINE": "1"}
    env.pop("KINDLING_REALMARK_BIN", None)
    proc = run(cmd, env=env, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, f"{name}: exit {proc.returncode}\nstderr={proc.stderr}\nstdout={proc.stdout}"
    report = strict_json(proc.stdout)
    assert report == strict_json(out.read_text(encoding="utf-8")), f"{name}: --out differs from stdout"
    assert report["schema"] == "kindling-bench-v1", report["schema"]
    assert report["status"] == "ok" and not report.get("error"), f"{name}: {report.get('error')}"
    assert report["target"]["mode"] == "endpoint" and report["target"]["model"] == MODEL
    return report, telemetry, card


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--expect-cli", required=True, help="exact `kindling --version` number")
    parser.add_argument("--expect-python", required=True, help="major.minor the default interpreter must be")
    parser.add_argument("kindling", nargs=argparse.REMAINDER, help="after --: the kindling command")
    args = parser.parse_args()
    kindling = args.kindling[1:] if args.kindling[:1] == ["--"] else args.kindling
    assert kindling, "pass the kindling command after --"
    package = args.package_dir.resolve()
    ripal, sim = package / "ripal.py", package / "ripal_sim.py"
    assert ripal.is_file() and sim.is_file(), f"{package} lacks ripal.py or ripal_sim.py"

    version = run([*kindling, "--version"]).stdout.strip()
    assert version == f"kindling {args.expect_cli}", f"expected kindling {args.expect_cli}, got {version!r}"
    interpreter = run([DEFAULT_PYTHON, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"]).stdout.strip()
    assert interpreter == args.expect_python, f"{DEFAULT_PYTHON} is {interpreter}, expected {args.expect_python}"
    benchmark_version = re.search(r'^VERSION = "([^"]+)"', ripal.read_text(encoding="utf-8"), re.M).group(1)

    server = subprocess.Popen([DEFAULT_PYTHON, str(sim), "--port", "0"], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)
    try:
        banner = server.stdout.readline()
        match = re.search(r"(http://\S+/v1)", banner)
        assert match, f"simulator did not start: {server.stderr.read().strip() or 'no output'}"
        url = match.group(1)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            report, telemetry, card = bench(kindling, url, ripal, work, "bench", "--lanes", "1", "--tasks", "2",
                                            "--warmup-tasks", "1", "--history-words", "0")
            summary = report["realmark"]
            assert report["environment"]["realmark_version"] == benchmark_version, report["environment"]
            assert summary["mode"] == "benchmark" and summary["status"] == "ok" and summary["suite_complete"]
            assert summary["benchmark_version"] == benchmark_version
            assert summary["geometric_mean_score"] > 0, summary["geometric_mean_score"]
            assert report["artifacts"]["telemetry_path"] == str(telemetry)
            assert report["artifacts"]["card_path"] == str(card)
            assert strict_json(telemetry.read_text(encoding="utf-8")), "empty telemetry"
            assert "RIPAL Score" in card.read_text(encoding="utf-8"), "card lacks the score line"

            report, _, _ = bench(kindling, url, ripal, work, "probe", "--probe-only", "--lanes", "1")
            summary = report["realmark"]
            assert summary["mode"] == "probe_only" and summary["suite_complete"], summary["mode"]
            assert summary["probe"]["errors"] == [], summary["probe"]["errors"]
    finally:
        server.terminate()
        server.wait(timeout=30)
    print(f"ok  kindling {args.expect_cli} bench on python {interpreter} ({sys.platform}): {benchmark_version}")


if __name__ == "__main__":
    main()
