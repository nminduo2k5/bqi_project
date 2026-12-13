"""
Fifth dataset (Q1_pipeline.md v2.5): Sleep-EDF Database Expanded v1.0.0,
Sleep Cassette study (PhysioNet, ODC-By 1.0; Kemp et al. 2000, Goldberger et
al. 2000). Healthy subjects recorded at home, two nights each; here the first
night with both files of every subject (SC4ssN: ss = subject, N = night).

PSG: EEG Fpz-Cz and Pz-Oz at 100 Hz. Hypnogram (EDF+ annotations): manual R&K
scoring in 30-s epochs, labels W, R, 1, 2, 3, 4, M (movement), ? (not scored);
stages 3 and 4 are pooled as N3 (AASM). The analysed window runs from 30 min
before the first sleep epoch to 30 min after the last one (the long wake
periods of the 20-h cassette recordings are left out).

Purpose (predictions_sleepedf.md): the ordering of the integration proxy
across states in BQI Table 4 (PCI wake 0.567 > REM 0.498 > NREM N3 0.213),
tested with the LZc of the spontaneous EEG and its spectrally controlled
version used for Phi in the other datasets.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

import numpy as np
import pandas as pd

from model import config as CFG

C = CFG.SLEEPEDF
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PSG = re.compile(r"^sleep-cassette/(SC4(\d\d)(\d))[A-Z]0-PSG\.edf$")     # E0, F0 or G0
HYP = re.compile(r"^sleep-cassette/(SC4(\d\d)(\d))[A-Z]{2}-Hypnogram\.edf$")
SLEEP = ("N1", "N2", "N3", "R")


def data_dir() -> str:
    return os.path.join(ROOT, C.data_dir)


def meta_dir() -> str:
    return os.path.join(data_dir(), "meta")


def features_dir() -> str:
    return os.path.join(data_dir(), "derivatives", "features")


def checksums(refresh: bool = False) -> dict:
    """path -> sha256 from the published SHA256SUMS.txt (cached in meta/)."""
    path = os.path.join(meta_dir(), "SHA256SUMS.txt")
    if refresh or not os.path.isfile(path):
        os.makedirs(meta_dir(), exist_ok=True)
        with urllib.request.urlopen(f"{C.base_url}/SHA256SUMS.txt", timeout=120) as r:
            open(path, "wb").write(r.read())
    out = {}
    for line in open(path, encoding="utf-8"):
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            out[parts[1]] = parts[0]
    return out


def recordings() -> list[dict]:
    """First night with both a PSG and a hypnogram file, one per subject."""
    sums = checksums()
    psg, hyp = {}, {}
    for p in sums:
        m = PSG.match(p)
        if m:
            psg[m.group(1)] = (p, int(m.group(2)), int(m.group(3)))
        m = HYP.match(p)
        if m:
            hyp[m.group(1)] = p
    first: dict = {}
    for key, (p, subj, night) in sorted(psg.items()):
        if key in hyp and (subj not in first or night < first[subj]["night"]):
            first[subj] = {"key": key, "subject": subj, "night": night, "psg_rel": p, "hyp_rel": hyp[key],
                           "psg": os.path.join(data_dir(), *p.split("/")), "hyp": os.path.join(data_dir(), *hyp[key].split("/"))}
    return [first[s] for s in sorted(first)]


def _item(rel: str, sums: dict) -> dict:
    return {"rel": rel, "url": f"{C.base_url}/{rel}", "dest": os.path.join(data_dir(), *rel.split("/")),
            "size": None, "alg": "sha256", "checksum": sums.get(rel)}


def plan(kind: str = "meta") -> list[dict]:
    sums = checksums()
    recs = recordings()
    if kind == "meta":
        return [_item("SC-subjects.xls", sums)] + [_item(r["hyp_rel"], sums) for r in recs]
    if kind == "eeg":
        return [_item(r["psg_rel"], sums) for r in recs]
    raise ValueError(kind)


def fetch(kind: str = "meta", dry_run: bool = False, force_gate: bool = False, verbose: bool = True) -> dict:
    from eeg import gates
    from eeg.fetch_common import download_items
    if kind == "eeg" and not dry_run:
        gates.require("S1", force=force_gate)
        gates.require_preregistration(gates.PREDICTIONS_SLEEPEDF, gates.LOCK_SLEEPEDF)
    items = plan(kind)
    if dry_run and kind == "eeg" and verbose:
        print(f"  (PSG cua dem dau: {len(items)} file, khoang 42-50 MB moi file theo trang PhysioNet)")
    return download_items(items, os.path.join(data_dir(), "manifest.csv"), dry_run=dry_run, verbose=verbose,
                          label=f"Sleep-EDF {kind}: ")


# =============================================================================
# Hypnograms (gates S0, S1)
# =============================================================================
def stage_label(desc: str) -> str:
    return dict(C.stage_map).get(str(desc).strip(), "other")


def hypnogram(rec: dict) -> pd.DataFrame:
    """30-s epochs of the analysed window: onset_s (from the recording start), stage."""
    import mne
    ann = mne.read_annotations(rec["hyp"])
    ep = C.epoch_s
    rows = []
    for a in ann:
        lab = stage_label(a["description"])
        n = int(round(a["duration"] / ep))
        for k in range(n):
            rows.append((float(a["onset"]) + k * ep, lab))
    df = pd.DataFrame(rows, columns=["onset_s", "stage"]).sort_values("onset_s").reset_index(drop=True)
    sleep = df.index[df["stage"].isin(SLEEP)]
    if len(sleep) == 0:
        return df.iloc[0:0]
    t0 = df.loc[sleep[0], "onset_s"] - C.wake_margin_min * 60
    t1 = df.loc[sleep[-1], "onset_s"] + C.wake_margin_min * 60
    return df[(df["onset_s"] >= t0) & (df["onset_s"] <= t1)].reset_index(drop=True)


def decode_all(save: bool = True, verbose: bool = True) -> dict:
    rows = []
    for r in recordings():
        if not os.path.isfile(r["hyp"]):
            rows.append({"key": r["key"], "subject": r["subject"], "missing": True})
            continue
        h = hypnogram(r)
        cnt = h["stage"].value_counts().to_dict()
        scored = float(h["stage"].isin(("W",) + SLEEP).mean()) if len(h) else 0.0
        rows.append({"key": r["key"], "subject": r["subject"], "night": r["night"], "n_epochs": int(len(h)),
                     "scored_frac": scored, **{s: int(cnt.get(s, 0)) for s in ("W", "N1", "N2", "N3", "R", "other")}})
    df = pd.DataFrame(rows)
    ok = df[df["missing"].isna()] if "missing" in df.columns else df
    m = C.min_epochs_per_stage
    eligible = ok[(ok["W"] >= m) & (ok["R"] >= m) & (ok["N3"] >= m)]
    n = int(len(eligible))
    summary = {"n_recordings": int(len(df)), "n_decoded": int(len(ok)),
               "scored_frac_min": float(ok["scored_frac"].min()) if len(ok) else 0.0,
               "scored_frac_median": float(ok["scored_frac"].median()) if len(ok) else 0.0,
               "n_scored_ge_90pct": int((ok["scored_frac"] >= C.s0_min_scored).sum()),
               "epochs_per_stage_median": {s: float(ok[s].median()) for s in ("W", "N1", "N2", "N3", "R")} if len(ok) else {},
               "n_eligible_W_R_N3": n,
               "excluded_few_N3": [int(x) for x in ok.loc[ok["N3"] < m, "subject"]],
               "excluded_few_R": [int(x) for x in ok.loc[ok["R"] < m, "subject"]],
               # paired design, two-sided alpha 0.05, 80 % power (normal approximation)
               "mde_dz_80pct": float(2.80 / np.sqrt(n)) if n else float("nan"),
               "recordings": df.to_dict(orient="records")}
    if save:
        os.makedirs(os.path.join(data_dir(), "derivatives"), exist_ok=True)
        df.to_csv(os.path.join(data_dir(), "derivatives", "hypnogram_summary.csv"), index=False)
        with open(os.path.join(data_dir(), "derivatives", "s0_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
    if verbose:
        print(f"Sleep-EDF: {summary['n_decoded']}/{summary['n_recordings']} dem doc duoc, "
              f"ty le co nhan trung vi {summary['scored_frac_median']:.1%}; du W/R/N3 (>= {m} epoch): {n} nguoi; "
              f"MDE d_z = {summary['mde_dz_80pct']:.2f}")
    return summary


def gate_S0_S1(summary: dict, verbose: bool = True) -> dict:
    from eeg import gates
    details = {k: v for k, v in summary.items() if k != "recordings"}
    s0 = bool(summary["n_decoded"] >= 0.9 * summary["n_recordings"] and summary["scored_frac_median"] >= C.s0_min_scored)
    gates.record("S0", s0, details)
    s1 = bool(s0 and summary["n_eligible_W_R_N3"] >= 30)
    gates.record("S1", s1, details)
    if verbose:
        print(f"S0 {'PASS' if s0 else 'FAIL'}, S1 {'PASS' if s1 else 'FAIL'}")
    return {"S0": s0, "S1": s1, **details}
