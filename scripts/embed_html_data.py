#!/usr/bin/env python3
"""
Independently verify all sequences in labs_results.json (N = 10..81) AND
labs_open_results.json (open even & odd frontier N = 72..105) in pure Python O(N^2),
checking exact C_k, E(s), F(s), and E(s) == floor(N/2) (mod 4),
then embed the showcase suite (N = 13..105) into index.html for standalone GitHub Pages.
"""

import json
import os
import re
import sys

TARGET_HTML_NS = [13, 25, 31, 41, 51, 61, 67, 71, 72, 74, 75, 81, 84, 95, 101, 105, 121, 122, 124, 144, 154]


def verify_sequence(row):
    s = [1 if ch == "+" else -1 for ch in row["spins_pm"]]
    N = row["N"]
    assert len(s) == N, f"Length mismatch for N={N}"
    C = []
    E = 0
    for k in range(1, N):
        ck = sum(s[i] * s[i + k] for i in range(N - k))
        C.append(ck)
        E += ck * ck
    assert E == row["energy"], f"Energy mismatch for N={N}: {E} != {row['energy']}"
    assert C == row["autocorrelations"], f"Autocorrelation mismatch for N={N}"
    assert E % 4 == (N // 2) % 4, f"Mod-4 invariant failed for N={N}"
    F = (N * N) / (2.0 * E)
    assert abs(F - row["merit_factor"]) < 1e-4, f"Merit factor mismatch for N={N}"


def main():
    with open("labs_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    by_n = {}
    verified_cnt = 0
    for row in data["exact_certified"]:
        verify_sequence(row)
        by_n[row["N"]] = row
        verified_cnt += 1
    for row in data["memetic_tabu"]:
        verify_sequence(row)
        by_n[row["N"]] = row
        verified_cnt += 1

    if os.path.exists("labs_open_results.json"):
        with open("labs_open_results.json", "r", encoding="utf-8") as f:
            open_data = json.load(f)
        for row in open_data["open_frontier"]:
            verify_sequence(row)
            verified_cnt += 1
            if row["N"] not in by_n or row["energy"] <= by_n[row["N"]]["energy"]:
                by_n[row["N"]] = row

    print(f"Independent Python O(N^2) verification PASSED for all {verified_cnt} sequence records ({len(by_n)} distinct N, up to N={max(by_n)})!")

    selected = []
    for n in TARGET_HTML_NS:
        if n not in by_n:
            continue
        r = by_n[n]
        selected.append({
            "N": r["N"],
            "energy": r["energy"],
            "merit_factor": round(r["merit_factor"], 6),
            "certified_exact": r["certified_exact"],
            "open_frontier": r.get("open_frontier", n >= 72),
            "skew_symmetric": r["skew_symmetric"],
            "spins_pm": r["spins_pm"],
        })

    payload = json.dumps(selected, indent=2)

    with open("index.html", "r", encoding="utf-8") as f:
        html = f.read()

    pattern = r"const VERIFIED_SEQUENCES = (?:/\*__LABS_DATA_PLACEHOLDER__\*/)?\[.*?\];"
    replacement = f"const VERIFIED_SEQUENCES = /*__LABS_DATA_PLACEHOLDER__*/{payload};"
    new_html, count = re.subn(pattern, replacement, html, count=1, flags=re.DOTALL)
    if count != 1:
        print("ERROR: Could not locate VERIFIED_SEQUENCES placeholder in index.html!", file=sys.stderr)
        sys.exit(1)

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(new_html)
    print(f"Embedded {len(selected)} verified sequences (N = {selected[0]['N']}..{selected[-1]['N']}) into index.html.")


if __name__ == "__main__":
    main()
