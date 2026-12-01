#!/usr/bin/env python3
"""The ASCII gate: every text file the repository tracks is ASCII, except vendored upstream files.

The one character allowed beyond ASCII is the section sign, in section references.

    python scripts/check-ascii.py

Exits non-zero and names each offending line. Run by CI; the rationale is grep-ability, terminal
and log safety, and clean diffs.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECTION_SIGN = "§"
# Upstream files stay byte-identical to their release (third_party/*/PROVENANCE.md is ours and is
# checked), and compiled kernels are binary.
SKIP_PREFIXES = ("third_party/nvcodec/include/", "third_party/nvcodec/README")
SKIP_SUFFIXES = (".spv",)


def tracked_files():
    # Tracked and not-yet-tracked files alike, minus what .gitignore excludes.
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout
    return sorted(set(line for line in out.splitlines() if line))


def main():
    failures = 0
    for rel in tracked_files():
        if rel.startswith(SKIP_PREFIXES) or rel.endswith(SKIP_SUFFIXES):
            continue
        path = ROOT / rel
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue  # binary
        text = data.decode("utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            bad = sorted({c for c in line if ord(c) > 127 and c != SECTION_SIGN})
            if bad:
                failures += 1
                shown = " ".join("U+%04X" % ord(c) for c in bad)
                print("%s:%d: non-ASCII %s" % (rel, number, shown))
    if failures:
        print("check-ascii: %d line(s) outside ASCII" % failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
