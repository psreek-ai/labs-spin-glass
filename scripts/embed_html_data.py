#!/usr/bin/env python3
"""
Independently verify all sequences in labs_results.json in pure Python
and embed the selected showcase sequences (N = 13, 25, 31, 41, 51, 61, 67, 71, 75, 81)
into index.html for 100% standalone GitHub Pages operation.
"""

import json
import re
import sys

TARGET_HTML_NS = [13, 25, 31, 41, 51, 61, 67, 71, 75, 81]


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
    for row in data["exact_certified"]:
        verify_sequence(row)
        by_n[row["N"]] = row
    for row in data["memetic_tabu"]:
        verify_sequence(row)
        by_n[row["N"]] = row

    print(f"Independent Python O(N^2) verification PASSED for all {len(by_n)} sequences!")

    selected = []
    for n in TARGET_HTML_NS:
        r = by_n[n]
        selected.append({
            "N": r["N"],
            "energy": r["energy"],
            "merit_factor": round(r["merit_factor"], 6),
            "certified_exact": r["certified_exact"],
            "open_frontier": r.get("open_frontier", False),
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
    print(f"Embedded {len(selected)} verified sequences into index.html.")


if __name__ == "__main__":
    main()
