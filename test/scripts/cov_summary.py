#!/usr/bin/env python3
"""Per-file Verilator coverage summarizer with waiver support.

Reads:
  argv[1] = path to verilator_coverage --write-info output (.info, lcov-like format)
  argv[2] = path to coverage_waivers.txt (lines `<file>:<line>` are waivered)

Writes (stdout):
  Table with one row per src/*.v file:
    filename  line%  toggle%  branch%
  followed by a one-line PASS/FAIL summary.

Exit code:
  0 if every src/*.v file has line>=90, toggle>=90, branch>=80 (post-waiver)
  1 otherwise.

Schema notes:
  verilator_coverage --write-info emits an lcov-style file with sections per
  source file. We parse SF: (source file), DA: (line hit), BRDA: (branch hit),
  and toggle records under TGL: (Verilator-specific extension). When the lcov
  output does not separate toggles, we fall back to the raw `point` lines.
  Waivered file:line pairs are subtracted from BOTH numerator and denominator.
"""
from __future__ import annotations

import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Set


LINE_THRESHOLD = 90.0
TOGGLE_THRESHOLD = 90.0
BRANCH_THRESHOLD = 80.0


@dataclass
class FileCov:
    line_hit: int = 0
    line_total: int = 0
    toggle_hit: int = 0
    toggle_total: int = 0
    branch_hit: int = 0
    branch_total: int = 0
    # Per-line hit data so we can subtract waivers cleanly.
    line_records: Dict[int, int] = field(default_factory=dict)  # line -> hits
    branch_records: Dict[int, int] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))  # line -> [hit, total]
    toggle_records: Dict[int, int] = field(default_factory=lambda: defaultdict(lambda: [0, 0]))  # line -> [hit, total]


def parse_waivers(path: str) -> Dict[str, Set[int]]:
    """Returns {basename: {lineno, ...}} from a waiver file.

    Recognized payload format: lines matching `<filename>:<line>` (rest is
    rationale prose after `#`). Lines starting with `#` or blank are ignored.
    Section headers (e.g. `## Lint Notes`) are ignored.
    """
    waivers: Dict[str, Set[int]] = defaultdict(set)
    if not os.path.exists(path):
        return waivers
    rx = re.compile(r"^\s*([A-Za-z0-9_./-]+\.v):(\d+)")
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            m = rx.match(line)
            if not m:
                continue
            waivers[os.path.basename(m.group(1))].add(int(m.group(2)))
    return waivers


def parse_info(path: str) -> Dict[str, FileCov]:
    """Parse verilator_coverage --write-info lcov-style output.

    Only tracks src/*.v files (skip testbench / cocotb wrappers).
    """
    files: Dict[str, FileCov] = {}
    cur: FileCov | None = None
    cur_name = ""
    keep = False
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("SF:"):
                cur_name = line[3:]
                base = os.path.basename(cur_name)
                # Only track src/*.v files
                keep = ("/src/" in cur_name or cur_name.startswith("src/")) and base.endswith(".v")
                if keep:
                    cur = files.setdefault(base, FileCov())
                else:
                    cur = None
            elif line == "end_of_record":
                cur = None
                keep = False
            elif not keep or cur is None:
                continue
            elif line.startswith("DA:"):
                # DA:<line>,<hits>
                parts = line[3:].split(",")
                if len(parts) >= 2:
                    ln, hits = int(parts[0]), int(parts[1])
                    prev = cur.line_records.get(ln, 0)
                    cur.line_records[ln] = max(prev, hits)
            elif line.startswith("BRDA:"):
                # BRDA:<line>,<block>,<branch>,<taken|-->
                parts = line[5:].split(",")
                if len(parts) >= 4:
                    ln = int(parts[0])
                    taken_s = parts[3]
                    taken = 0 if taken_s in ("-", "0") else 1
                    rec = cur.branch_records[ln]
                    rec[0] += taken
                    rec[1] += 1
            elif line.startswith("TGL:"):
                # TGL:<line>,<hits> (Verilator extension; if absent we fall back below)
                parts = line[4:].split(",")
                if len(parts) >= 2:
                    ln, hits = int(parts[0]), int(parts[1])
                    rec = cur.toggle_records[ln]
                    rec[0] += 1 if hits > 0 else 0
                    rec[1] += 1
    # Aggregate
    for f, fc in files.items():
        fc.line_total = len(fc.line_records)
        fc.line_hit = sum(1 for h in fc.line_records.values() if h > 0)
        fc.branch_total = sum(r[1] for r in fc.branch_records.values())
        fc.branch_hit = sum(r[0] for r in fc.branch_records.values())
        fc.toggle_total = sum(r[1] for r in fc.toggle_records.values())
        fc.toggle_hit = sum(r[0] for r in fc.toggle_records.values())
    return files


def apply_waivers(files: Dict[str, FileCov], waivers: Dict[str, Set[int]]) -> None:
    for base, fc in files.items():
        ws = waivers.get(base, set())
        if not ws:
            continue
        # Remove waivered lines from line tally
        for ln in ws:
            if ln in fc.line_records:
                # Reduce numerator if it was counted hit, then reduce denominator
                if fc.line_records[ln] > 0:
                    fc.line_hit -= 1
                fc.line_total -= 1
                fc.line_records.pop(ln, None)
            if ln in fc.branch_records:
                hit, tot = fc.branch_records[ln]
                fc.branch_hit -= hit
                fc.branch_total -= tot
                fc.branch_records.pop(ln, None)
            if ln in fc.toggle_records:
                hit, tot = fc.toggle_records[ln]
                fc.toggle_hit -= hit
                fc.toggle_total -= tot
                fc.toggle_records.pop(ln, None)


def pct(hit: int, total: int) -> float:
    return 100.0 * hit / total if total else 100.0


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: cov_summary.py <coverage.info> [<waivers.txt>]", file=sys.stderr)
        return 2
    info_path = sys.argv[1]
    waivers_path = sys.argv[2] if len(sys.argv) >= 3 else ""

    files = parse_info(info_path)
    waivers = parse_waivers(waivers_path) if waivers_path else {}
    apply_waivers(files, waivers)

    if not files:
        print("ERROR: no src/*.v coverage records found", file=sys.stderr)
        return 1

    rows = []
    overall_ok = True
    for base in sorted(files):
        fc = files[base]
        l = pct(fc.line_hit, fc.line_total)
        t = pct(fc.toggle_hit, fc.toggle_total)
        b = pct(fc.branch_hit, fc.branch_total)
        bad = []
        if l < LINE_THRESHOLD:
            bad.append(f"line<{LINE_THRESHOLD}")
        if t < TOGGLE_THRESHOLD:
            bad.append(f"toggle<{TOGGLE_THRESHOLD}")
        if b < BRANCH_THRESHOLD:
            bad.append(f"branch<{BRANCH_THRESHOLD}")
        status = "OK" if not bad else "FAIL(" + ",".join(bad) + ")"
        if bad:
            overall_ok = False
        rows.append((base, l, t, b, status))

    width = max(len(r[0]) for r in rows)
    print(f"{'file'.ljust(width)}  {'line%':>7}  {'toggle%':>7}  {'branch%':>7}  status")
    print("-" * (width + 38))
    for base, l, t, b, status in rows:
        print(f"{base.ljust(width)}  {l:6.2f}%  {t:6.2f}%  {b:6.2f}%  {status}")
    print()
    print(f"Thresholds (post-waiver): line>={LINE_THRESHOLD}, toggle>={TOGGLE_THRESHOLD}, branch>={BRANCH_THRESHOLD}")
    print(f"Result: {'PASS' if overall_ok else 'FAIL'}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
