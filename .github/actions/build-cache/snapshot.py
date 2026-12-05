"""CI-only Cargo target snapshots. GNU tar's pax format preserves fingerprint mtimes."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

TEMP = Path(os.environ["RUNNER_TEMP"])
BASE = TEMP / "cargo-base"
OVERLAY = TEMP / "cargo-overlay"
STATE = TEMP / "cargo-build-state"
ARCHIVE = "build.tar.zst"
ROOTS = ("target/debug", "target/doc", "target/llvm-cov-target/debug")


def output(*cmd):
    return subprocess.check_output(cmd)


def index():
    entries = {}
    for line in output("git", "ls-files", "--stage", "-z").split(b"\0")[:-1]:
        entry, path = line.split(b"\t", 1)
        entries[os.fsdecode(path)] = entry.decode()
    return entries


def keys():
    inputs = index()
    if any(not value.startswith(("100644 ", "100755 ")) for value in inputs.values()):
        return  # A symlink or submodule can have inputs outside the checkout.
    if any(Path(p).name == "build.rs" for p in inputs):
        return  # Workspace build scripts may consume undeclared files or tools.
    subprocess.run(["git", "diff", "--quiet"], check=True)
    metadata = output("cargo", "metadata", "--locked", "--no-deps", "--format-version=1")
    if any(t["kind"] == ["custom-build"] for pkg in json.loads(metadata)["packages"]
           for t in pkg["targets"]):
        return
    # A different set of paths may change auto-discovered targets or macro inputs.
    # Never overlay an old binary layout onto it: llvm-cov scans the entire directory.
    config = {p: entry for p, entry in inputs.items() if
              p.endswith(".toml") or p.startswith((".github/", ".cargo/")) or p == "Cargo.lock"
              or (os.environ["GITHUB_JOB"] == "doc-comments" and not p.endswith(".rs"))}
    environment = {k: v for k, v in os.environ.items() if
                   k.startswith(("CARGO_PROFILE_", "CARGO_BUILD_", "CARGO_TARGET_"))
                   or k in ("GITHUB_JOB", "GITHUB_WORKSPACE", "ImageVersion", "RUNNER_ARCH",
                            "RUSTFLAGS", "RUSTDOCFLAGS", "CARGO_INCREMENTAL")}
    digest = hashlib.sha256(metadata + output("rustc", "-vV"))
    digest.update(json.dumps([sorted(inputs), config, environment], sort_keys=True).encode())
    print("base=cargo-base-" + digest.hexdigest())
    print("tree=" + output("git", "rev-parse", "HEAD^{tree}").decode().strip())


def products():
    files = {}
    for root in ROOTS:
        for directory, _, names in os.walk(root):
            for name in names:
                if name.endswith((".profraw", ".profdata")):
                    continue
                path = Path(directory, name)
                stat = path.lstat()
                files[str(path)] = [stat.st_mtime_ns, stat.st_size, stat.st_mode]
    return files


def unpack(layer):
    subprocess.run(["tar", "-I", "zstd --long=28", "-xf", layer / ARCHIVE], check=True)
    return json.loads((layer / "inputs.json").read_text())


def restore():
    if Path("target").exists():
        raise RuntimeError("build snapshots require a fresh target directory")
    baseline = {}
    if BASE.exists():
        previous = unpack(BASE)
        baseline = products()
        if OVERLAY.exists():
            for path in json.loads((OVERLAY / "deleted.json").read_text()):
                Path(path).unlink()
            previous = unpack(OVERLAY)
        current = index()
        if previous.keys() != current.keys():
            raise RuntimeError("incompatible build snapshot")
        now = time.time_ns()
        if any(stamp >= now for stamp, _, _ in products().values()):
            raise RuntimeError("runner clock precedes cached Cargo fingerprint")
        # Cargo tracks include! inputs and affected dependents via dep-info.
        # Only byte- and mode-identical inputs may predate the restored build.
        for path, entry in current.items():
            stamp = 1_000_000_000 if previous[path] == entry else now
            os.utime(path, ns=(stamp, stamp))
        print(f"Restored build; {sum(current[p] != previous[p] for p in current)} changed inputs")
    STATE.write_text(json.dumps(baseline))


def save():
    if not STATE.exists():
        return
    subprocess.run(["git", "diff", "--quiet"], check=True)
    current = index()
    if BASE.exists() and json.loads((BASE / "inputs.json").read_text()) == current:
        # Do not publish yesterday's overlay under today's exact-match key.
        shutil.rmtree(OVERLAY, ignore_errors=True)
        return
    if OVERLAY.exists() and json.loads((OVERLAY / "inputs.json").read_text()) == current:
        return
    layer = OVERLAY if BASE.exists() else BASE
    baseline = json.loads(STATE.read_text())
    files = products()
    changed = sorted((p for p in files if files[p] != baseline.get(p)),
                     key=lambda p: (Path(p).suffix, files[p][1], p))
    layer.mkdir(exist_ok=True)
    (layer / "deleted.json").write_text(json.dumps(sorted(baseline.keys() - files.keys())))
    (layer / "inputs.json").write_text(json.dumps(current))
    if layer == BASE:
        (layer / "id").write_text(uuid.uuid4().hex)
    # Linked test executables share large sections. Group by size and give zstd
    # enough history to reference the previous binary rather than storing it again.
    subprocess.run(["tar", "--format=posix", "-I", "zstd -T2 -3 --long=28", "-cf",
                    layer / ARCHIVE, "--null", "-T", "-"],
                   input=b"".join(os.fsencode(p) + b"\0" for p in changed), check=True)
    size = (layer / ARCHIVE).stat().st_size
    print(f"{layer.name}: {len(changed)} products, {size:,} compressed bytes")
    limit = (3 * 1024 if layer == BASE else 512) * 1024**2
    if size > limit:
        shutil.rmtree(layer)
        print("::warning::Snapshot exceeds its cache budget; not saving")


if __name__ == "__main__":
    {"keys": keys, "restore": restore, "save": save}[sys.argv[1]]()
