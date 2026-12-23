#!/usr/bin/env bash
# Print the release tree ID and optionally archive that exact tree.
set -euo pipefail
output=${1:?usage: release-source.sh OUTPUT.tar | --tree}
root=$(git rev-parse --show-toplevel)
revision=$(git rev-parse HEAD)
sources=(
    .cargo .clang-format .github .gitignore
    CHANGELOG.md CONTRIBUTING.md Cargo.lock Cargo.toml Dockerfile Dockerfile.dockerignore
    LICENSE-APACHE LICENSE-MIT README.md SECURITY.md rust-toolchain.toml rustfmt.toml
    benches crates docs examples paper scripts tests xtask
)
tree=$(git -C "$root" ls-tree -z "$revision" -- "${sources[@]}" | git -C "$root" mktree -z)
required=(
    Cargo.toml Cargo.lock .cargo/config.toml crates/runtime/rv64/Cargo.toml
    LICENSE-APACHE LICENSE-MIT .github/workflows/release-check.yml
    scripts/release-guests.py tests/e2e/Cargo.lock tests/guests/Cargo.lock
    examples/batch-settlement/program/Cargo.lock examples/tendermint/program/Cargo.lock
)
for path in "${required[@]}"; do
    git -C "$root" cat-file -e "$tree:$path"
done
if [[ "$output" != --tree ]]; then
    git -C "$root" archive --format=tar "$tree" > "$output"
fi
printf '%s\n' "$tree"
