"""Build a fresh release set or verify it against a separately retained manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib  # Python 3.10
    except ModuleNotFoundError:
        import toml as tomllib

ROOT = Path(__file__).resolve().parents[1]
GUESTS = ("minimal", "minimal-blake3", "rv64im-isa", "io-and-windows", "hash",
          "bigint", "curves", "patched-crates", "batch-settlement", "tendermint")
TARGET = "riscv64im-antchain-zkvm-elf"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata(name, directory):
    elf = directory / name
    sidecar = directory / (name + ".zkdtvm-build.toml")
    build = tomllib.loads(sidecar.read_text())
    workspace = ROOT / "tests/guests"
    package = name.removesuffix("-blake3")
    if name in ("batch-settlement", "tendermint"):
        workspace = ROOT / "examples" / name / "program"
        package += "-program"
    expected = {
        "manifest_version": 2, "profile": "production", "locked": True,
        "target": TARGET, "target_name": package, "elf_file": name,
        "target_spec_sha256": digest(ROOT / f"crates/tooling/build/targets/{TARGET}.json"),
        "workspace_lock_sha256": digest(workspace / "Cargo.lock"),
        "workspace_manifest_sha256": digest(workspace / "Cargo.toml"),
        "elf_sha256": digest(elf), "elf_bytes": elf.stat().st_size,
    }
    for field, value in expected.items():
        if build.get(field) != value:
            raise SystemExit(f"{name}: incorrect {field}")
    for field in ("toolchain", "rustc_version", "cargo_version", "clang_version",
                  "llvm_ar_version", "rustflags"):
        if not build.get(field):
            raise SystemExit(f"{name}: missing {field}")
    args = build["program_build_args"]
    blake3 = name == "minimal-blake3"
    if ("blake3" in args) != blake3 or "--locked" not in args or "--release" not in args:
        raise SystemExit(f"{name}: inconsistent guest options")
    output_hash = "blake3" if blake3 else "sha256"
    key = subprocess.check_output(
        ["zkdtvm", "key", "--elf", elf, "--output-hash", output_hash], text=True
    ).strip()
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise SystemExit(f"{name}: invalid Seal key")
    return {"build": build, "output_hash": output_hash, "seal_key": key}


def manifest(directory, tree):
    if not re.fullmatch("[0-9a-f]{40}", tree):
        raise SystemExit("expected a full Git tree ID")
    files = {name + suffix for name in GUESTS for suffix in ("", ".zkdtvm-build.toml")}
    if {path.name for path in directory.iterdir()} != files:
        raise SystemExit("incomplete or unexpected release guest files")
    if any(path.is_symlink() or not path.is_file() for path in directory.iterdir()):
        raise SystemExit("guest artifacts must be regular files")
    abi = (ROOT / "crates/foundation/abi/src/lib.rs").read_text()
    version = re.search(r"pub const GUEST_ABI_VERSION: u32 = ([0-9]+);", abi)
    # The root lockfile pins the WHIR Git revision.
    locks = ["Cargo.lock", "tests/e2e/Cargo.lock", "tests/guests/Cargo.lock",
             "examples/batch-settlement/program/Cargo.lock", "examples/tendermint/program/Cargo.lock"]
    return {
        "tree": tree,
        "guest_abi": int(version[1]),
        "catalog_sha256": digest(ROOT / "crates/verifier/seal/seal-air.deflate"),
        "locks": {name: digest(ROOT / name) for name in locks},
        "guests": {name: metadata(name, directory) for name in GUESTS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "verify"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--tree", required=True, help="tree ID from the trusted release checkout")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.manifest.resolve().is_relative_to(directory):
        parser.error("keep the manifest outside the guest directory")
    if args.action == "build":
        if args.manifest.exists():
            parser.error("refusing to replace a trusted release manifest")
        directory.mkdir()
        env = os.environ.copy()
        env.pop("ZKDTVM_PREBUILT_ELF_DIR", None)
        subprocess.run(["cargo", "xtask", "build-guests", "--output", directory],
                       cwd=ROOT, env=env, check=True)
        data = manifest(directory, args.tree)
        with args.manifest.open("x") as output:
            json.dump(data, output, sort_keys=True, indent=2)
            output.write("\n")
    else:
        expected = json.loads(args.manifest.read_text())
        if expected != manifest(directory, args.tree):
            raise SystemExit("release guest manifest mismatch")
        print(f"Verified {len(GUESTS)} guests for tree {args.tree}")


if __name__ == "__main__":
    main()
