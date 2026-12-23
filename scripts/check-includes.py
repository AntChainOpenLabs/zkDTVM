"""Check hand-written Rust fragments which cargo fmt does not traverse."""
from pathlib import Path
import re
import subprocess

sources = set()
for parent in Path("crates").rglob("*.rs"):
    if "target" in parent.parts:
        continue
    for name in re.findall(r'^\s*include!\s*\(\s*"([^"]+\.rs)"\s*\)', parent.read_text(), re.M):
        source = parent.parent / name
        if source != Path("crates/foundation/protocol/src/k1_comb_table.rs"):
            sources.add(source)
if not sources:
    raise SystemExit("no Rust include files found")
print(f"Checking {len(sources)} included Rust files", flush=True)
subprocess.run(["rustfmt", "--edition", "2021", "--check", "--config", "skip_children=true",
                *sorted(sources)], check=True)
