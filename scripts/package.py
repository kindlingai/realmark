#!/usr/bin/env python3
"""Build, verify and unpack the RealMark component archive that `kindling bench` installs.

The archive is `realmark_<version>_any.tar.gz`: a flat, reproducible tarball holding exactly the files the CLI
component manifest lists (`ripal.py`, `ripal_sim.py`), next to a SHA256SUMS file. Python standard library only.

  package.py build   --version X.Y.Z --out dist     package the release manifest version and write SHA256SUMS
  package.py check   ARCHIVE [--extract DIR]        reject anything but the exact layout
  package.py verify  DIR                            check every SHA256SUMS line against its file
  package.py digest  FILE                           print the file's sha256
"""

import argparse
import gzip
import hashlib
import io
import json
import re
import stat
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ("ripal.py", "ripal_sim.py")  # the CLI runs the first; --simulator starts the second beside it
VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
MAX_FILE_BYTES = 4 * 1024 * 1024


def archive_name(version):
    return f"realmark_{version}_any.tar.gz"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def build(version, out, root=ROOT):
    """Writes the archive and SHA256SUMS to `out`. The same sources always give the same bytes."""
    if not VERSION.fullmatch(version):
        raise SystemExit(f"not a release version: {version!r}")
    manifest = root / ".release-please-manifest.json"
    expected = json.loads(manifest.read_text(encoding="utf-8"))["."]
    if expected != version:
        raise SystemExit(f"{manifest.name} says {expected}, not {version}")
    raw = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name in FILES:
                data = (root / name).read_bytes()
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = len(data), 0o755, 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                tar.addfile(info, io.BytesIO(data))
    out.mkdir(parents=True, exist_ok=True)
    archive = out / archive_name(version)
    archive.write_bytes(raw.getvalue())
    (out / "SHA256SUMS").write_text(f"{sha256(raw.getvalue())}  {archive.name}\n", encoding="utf-8")
    return archive


def check(archive, extract=None):
    """Raises SystemExit unless the archive holds exactly FILES as plain executable files. Returns their bytes."""
    found = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.name not in FILES:
                raise SystemExit(f"{archive.name}: unexpected entry {member.name!r}; expected only {', '.join(FILES)}")
            if not member.isreg():
                raise SystemExit(f"{archive.name}: {member.name} is not a regular file")
            if member.name in found:
                raise SystemExit(f"{archive.name}: duplicate entry {member.name}")
            if stat.S_IMODE(member.mode) != 0o755 or member.uid or member.gid or member.mtime:
                raise SystemExit(f"{archive.name}: {member.name} is not mode 0755, owner 0, mtime 0")
            if member.size > MAX_FILE_BYTES:
                raise SystemExit(f"{archive.name}: {member.name} is larger than {MAX_FILE_BYTES} bytes")
            found[member.name] = tar.extractfile(member).read()
    missing = [name for name in FILES if name not in found]
    if missing:
        raise SystemExit(f"{archive.name}: missing {', '.join(missing)}")
    for name, data in found.items():
        compile(data, name, "exec")
    if extract is not None:
        extract.mkdir(parents=True, exist_ok=True)
        for name, data in found.items():
            target = extract / name
            target.write_bytes(data)
            target.chmod(0o755)
    return found


def verify(directory):
    """Raises SystemExit unless SHA256SUMS lists at least one file and every listed file matches."""
    lines = (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if not lines:
        raise SystemExit(f"{directory}/SHA256SUMS is empty")
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9._-]+)", line)
        if not match:
            raise SystemExit(f"bad SHA256SUMS line: {line!r}")
        digest, name = match.groups()
        actual = sha256((directory / name).read_bytes())
        if actual != digest:
            raise SystemExit(f"{name}: sha256 {actual} does not match SHA256SUMS {digest}")
        print(f"ok  {name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("--version", required=True)
    p.add_argument("--out", type=Path, default=Path("dist"))
    p = sub.add_parser("check")
    p.add_argument("archive", type=Path)
    p.add_argument("--extract", type=Path)
    p = sub.add_parser("verify")
    p.add_argument("directory", type=Path)
    p = sub.add_parser("digest")
    p.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    if args.command == "digest":
        print(sha256(args.file.read_bytes()))
    elif args.command == "build":
        print(build(args.version, args.out))
    elif args.command == "check":
        check(args.archive, args.extract)
        print(f"ok  {args.archive.name}: {', '.join(FILES)}")
    else:
        verify(args.directory)


if __name__ == "__main__":
    sys.exit(main())
