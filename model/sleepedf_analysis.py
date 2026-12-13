"""
Sleep-EDF: preregistered test of the ordering of the integration proxy across
states in BQI Table 4 (D. Q. Vu, PCI: wake 0.567 > REM 0.498 > NREM N3 0.213).

Per subject: median of each feature over the clean epochs of W, R and N3
(subjects with >= 10 epochs in all three). Tests (predictions_sleepedf.md):
  S-H1  lzc (raw multivariate LZc):  Page trend test N3 < R < W, p < 0.05, and
        both adjacent one-sided Wilcoxon tests (W > R, R > N3) Holm p < 0.05
  S-H2  lzc_si (spectrally controlled): the same tests
  descriptive: ratios of the group means R / W and N3 / W of lzc against the
        BQI ratios 0.878 and 0.376; the same for N1 and N2; per-channel LZc.
"""
from __future__ import annotations

import json
import os

import numpy as np

from eeg.loaders import sleepedf as DS
from model import config as CFG

C = CFG.SLEEPEDF
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, C.results_dir)
BQI_PCI = {"W": 0.567, "R": 0.498, "N3": 0.213}
FEATURES = ("lzc", "lzc_si", "lzc_fpz", "lzc_pz")


def subject_medians(feature_dir: str = DS.features_dir()) -> list[dict]:
    rows = []
    for name in sorted(os.listdir(feature_dir)) if os.path.isdir(feature_dir) else []:
        if not name.endswith(".npz"):
            continue
        z = np.load(os.path.join(feature_dir, name), allow_pickle=False)
        st = z["stage"].astype(str)
        ok = ~z["reject"].astype(bool)
        row = {"key": name[:-4], "subject": int(z["subject"])}
        for s in ("W", "N1", "N2", "N3", "R"):
            sel = ok & (st == s)
            row[f"n_{s}"] = int(sel.sum())
            for f in FEATURES:
                v = z[f][sel]
                v = v[np.isfinite(v)]
                row[f"{f}_{s}"] = float(np.median(v)) if len(v) else float("nan")
        rows.append(row)
    return rows


def _holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj.tolist()


def ordering_test(rows: list[dict], feature: str) -> dict:
    from scipy.stats import page_trend_test, wilcoxon
    m = C.min_epochs_per_stage
    sel = [r for r in rows if min(r["n_W"], r["n_R"], r["n_N3"]) >= m
           and all(np.isfinite(r[f"{feature}_{s}"]) for s in ("W", "R", "N3"))]
    if len(sel) < 5:
        return {"n_subjects": len(sel), "supported": False, "reason": "too few subjects"}
    D = np.array([[r[f"{feature}_N3"], r[f"{feature}_R"], r[f"{feature}_W"]] for r in sel])
    page = page_trend_test(D, predicted_ranks=[1, 2, 3])
    pairs = {"W>R": (D[:, 2], D[:, 1]), "R>N3": (D[:, 1], D[:, 0]), "W>N3": (D[:, 2], D[:, 0])}
    pw = {}
    for k, (a, b) in pairs.items():
        w = wilcoxon(a, b, alternative="greater")
        d = a - b
        pw[k] = {"p": float(w.pvalue), "median_diff": float(np.median(d)), "frac_positive": float(np.mean(d > 0)),
                 "dz": float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else float("nan")}
    adj = _holm([pw[k]["p"] for k in pairs])
    for k, p in zip(pairs, adj):
        pw[k]["p_holm"] = p
    means = {s: float(np.mean(D[:, i])) for i, s in enumerate(("N3", "R", "W"))}
    supported = bool(page.pvalue < 0.05 and pw["W>R"]["p_holm"] < 0.05 and pw["R>N3"]["p_holm"] < 0.05)
    return {"feature": feature, "n_subjects": len(sel), "page_L": float(page.statistic), "page_p": float(page.pvalue),
            "pairwise": pw, "group_means": means, "supported": supported}


def run(output_dir: str | None = None, verbose: bool = True) -> dict:
    from eeg import gates
    gates.require("S1")
    rows = subject_medians()
    if not rows:
        raise RuntimeError("Chua co file dac trung (python main.py sleepedf preprocess)")
    out = {"n_recordings": len(rows), "S_H1_lzc": ordering_test(rows, "lzc"),
           "S_H2_lzc_si": ordering_test(rows, "lzc_si"),
           "per_channel": {f: ordering_test(rows, f) for f in ("lzc_fpz", "lzc_pz")}}
    g = out["S_H1_lzc"].get("group_means", {})
    if g:
        out["ratio_vs_BQI_table4"] = {"R/W": {"lzc": g["R"] / g["W"], "BQI_PCI": BQI_PCI["R"] / BQI_PCI["W"]},
                                      "N3/W": {"lzc": g["N3"] / g["W"], "BQI_PCI": BQI_PCI["N3"] / BQI_PCI["W"]}}
    out["subjects"] = rows
    d = output_dir or RESULTS
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "ordering_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    if verbose:
        for k in ("S_H1_lzc", "S_H2_lzc_si"):
            r = out[k]
            if "page_p" in r:
                print(f"{k}: n={r['n_subjects']}, Page p={r['page_p']:.2g}, W>R Holm p={r['pairwise']['W>R']['p_holm']:.2g}, "
                      f"R>N3 Holm p={r['pairwise']['R>N3']['p_holm']:.2g} -> {'UNG HO' if r['supported'] else 'KHONG UNG HO'}")
        if "ratio_vs_BQI_table4" in out:
            q = out["ratio_vs_BQI_table4"]
            print(f"  ti so R/W {q['R/W']['lzc']:.3f} (BQI {q['R/W']['BQI_PCI']:.3f}), "
                  f"N3/W {q['N3/W']['lzc']:.3f} (BQI {q['N3/W']['BQI_PCI']:.3f})")
        print(f"  -> {path}")
    return out
