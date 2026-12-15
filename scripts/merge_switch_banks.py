"""Merge walk -> stand switch banks (scripts/eval_switch.py --bank) into one bank with fixed shares.

The stand env draws bank rows uniformly (env.switch_bank_file), so the shares of the merged file are the shares of the
training starts. Rows are drawn without replacement from each bank as far as it goes, then with replacement.

    python scripts/merge_switch_banks.py --out olaf_switch_bank_walk17_mix.npz \
        olaf_switch_bank_walk17_td.npz:0.7 olaf_switch_bank_walk17_imm.npz:0.3 [--rows 4000] [--seed 0]

A file name without a directory is read from / written to assets/reference.
"""

import argparse
import os

import numpy as np

REF_DIR = os.path.join(os.path.dirname(__file__), "..", "source", "humanoid_sim", "humanoid_sim", "assets", "reference")
KEYS = ("pose", "vel", "q", "qd", "tilt", "wait_s")


def _path(f):
    return f if os.path.dirname(f) else os.path.join(REF_DIR, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banks", nargs="+", help="<bank.npz>:<share>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=None, help="rows of the merged bank (default: the largest input)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    items = []
    for spec in args.banks:
        f, share = spec.rsplit(":", 1)
        items.append((f, np.load(_path(f), allow_pickle=True), float(share)))
    total = sum(s for _, _, s in items)
    rows = args.rows or max(len(b["q"]) for _, b, _ in items)
    names = [str(x) for x in items[0][1]["joint_names"]]
    out = {k: [] for k in KEYS}
    src = []
    for f, b, share in items:
        if [str(x) for x in b["joint_names"]] != names:
            raise SystemExit(f"{f}: joint order differs from {items[0][0]}")
        m, k = len(b["q"]), int(round(rows * share / total))
        idx = rng.permutation(m)[:k] if k <= m else np.concatenate([rng.permutation(m), rng.integers(0, m, k - m)])
        for key in KEYS:
            out[key].append(b[key][idx])
        src.append(f"{f} ({k} of {m} rows, share {share / total:.2f}, walk {b['walk_ckpt']})")
    np.savez(_path(args.out), joint_names=np.array(names), walk_ckpt=np.array("; ".join(src)),
             **{k: np.concatenate(v) for k, v in out.items()})
    print(f"[merge] {_path(args.out)}: " + " + ".join(src))


if __name__ == "__main__":
    main()
