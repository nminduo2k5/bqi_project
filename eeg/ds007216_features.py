"""
ds007216: corrected EEG of the ExperienceSampling runs -> one feature file per
session (three runs joined), same format as ds001787 (eeg.realdata_features),
in data/ds007216/derivatives/features/.

Differences from ds001787, all fixed before the lock (predictions_ds007216.md):
  - EEG = shared derivative after MR-gradient (BERGEN) and carbon-wire-loop
    regression (`_Bergen_CWreg`, EEGLAB .set, 250 Hz): the 31 EEG channels are
    kept (ECG, CWL1-4 dropped), standard_1020 positions, resampled to 256 Hz so
    that LZc is computed at the rate of the other datasets; notch at 60 Hz.
  - alignment: the derivative's own "S  1" markers are matched to the item
    onsets of the raw EEG events; their median difference shifts the probes.
  - the runs of a session are joined with a gap of C.run_gap_min (60 min), so
    that the Kalman filter forgets the previous run.
  - features use the channels present: alpha_post on Pz, POz, P3, P4, O1, O2,
    Oz; theta_front on Fz, Cz; LZc on the 19 common channels (all present).
  - primary artifact rule = session-adaptive threshold (residual MR artefacts),
    the fixed 150 uV rule is a sensitivity variant.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eeg import realdata_features as RF
from eeg.loaders import ds007216 as DS
from model import config as CFG

C = CFG.DS007216
RD = CFG.REALDATA
FEATURES_DIR = DS.features_dir()


def _s1_onsets(annotations) -> np.ndarray:
    """Stimulus markers of the derivative (S 1 / S 39 / S167 ..., not the S255 reset)."""
    import re
    out = []
    for a in annotations:
        d = str(a["description"]).replace(" ", "").split("/")[-1]
        if re.fullmatch(r"S\d+", d) and d != "S255":
            out.append(a["onset"])
    return np.array(out, float)


def load_run_raw(set_path: str):
    """MNE Raw of one corrected run: 31 EEG channels (volts), standard_1020,
    resampled to 256 Hz. Returns (raw, S 1 marker onsets in seconds)."""
    import mne
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="error")
    s1 = _s1_onsets(raw.annotations)
    eeg = [c for c in raw.ch_names if c.upper() != "ECG" and not c.upper().startswith("CWL")]
    raw.pick(eeg)
    raw.set_channel_types({c: "eeg" for c in eeg}, verbose="error")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw.set_montage("standard_1020", on_missing="warn", verbose="error")
    if C.target_sfreq and abs(raw.info["sfreq"] - C.target_sfreq) > 1e-6:
        raw.resample(C.target_sfreq, verbose="error")
    return raw, s1


def alignment_shift(der_s1: np.ndarray, raw_s1: np.ndarray) -> tuple[float, int]:
    """Median (derivative - raw) time of the S 1 markers, nearest-neighbour
    pairs within 2 s; (0, 0) when the derivative carries no S 1 marker."""
    if len(der_s1) == 0 or len(raw_s1) == 0:
        return 0.0, 0
    # coarse shift from the first markers, then nearest neighbours
    coarse = float(der_s1[0] - raw_s1[0])
    d = der_s1[:, None] - (raw_s1[None, :] + coarse)
    j = np.abs(d).argmin(axis=1)
    resid = d[np.arange(len(der_s1)), j]
    ok = np.abs(resid) <= 2.0
    if not ok.any():
        return 0.0, 0
    return float(coarse + np.median(resid[ok])), int(ok.sum())


def process_session(sess: dict, probes: pd.DataFrame, out_dir: str = FEATURES_DIR, seed: int = CFG.SEED,
                    n_jobs: int | None = None, do_ica: bool = True, verbose: bool = False) -> str:
    os.makedirs(out_dir, exist_ok=True)
    ep = RD.epoch_s
    log = {"sub": sess["sub"], "ses": sess["ses"], "runs": []}
    T, MP, AL, AA, TP, R, Q1, Q2, Q3, F = [], [], [], [], [], [], [], [], [], {}
    offset = 0.0
    pr_s = probes[(probes["sub"] == sess["sub"]) & (probes["ses"] == sess["ses"])]
    if "aligned" in pr_s.columns:
        pr_s = pr_s[pr_s["aligned"].astype(bool)]                 # unaligned runs are left out (D0)
    for k, run in enumerate(sess["runs"]):
        pr = pr_s[pr_s["run"] == run["run"]].sort_values("onset_s").copy()
        if pr.empty or "der_set" not in run or not os.path.isfile(run["der_set"]):
            log["runs"].append({"run": run["run"], "skipped": "no probes or no EEG"})
            continue
        try:
            raw, der_s1 = load_run_raw(run["der_set"])
        except (RuntimeError, OSError) as exc:
            log["runs"].append({"run": run["run"], "skipped": f"load error: {exc}"})
            print(f"    [WARN] {sess['sub']}_{sess['ses']} run {run['run']}: bo qua do loi doc file ({exc})")
            continue
        raw_s1 = DS.eeg_markers(run["eeg_events.tsv"])["s1_onsets"]
        shift, n_pairs = alignment_shift(der_s1, raw_s1)
        pr["onset_s"] += shift
        pr["resp_end_s"] += shift
        rlog = {"run": run["run"], "shift_s": shift, "s1_pairs": n_pairs, "s1_derivative": int(len(der_s1))}
        raw = RF.preprocess_raw(raw, rlog, do_ica=do_ica, notch_hz=C.notch_hz)
        dur = float(raw.times[-1])
        sf = RF.session_features(raw, dur, pr, seed + 104729 * k, n_jobs)
        n_ep = len(sf["t_end_s"])
        rs = sf["reasons"]
        T.append(offset + sf["t_end_s"])
        MP.append(rs["probe_mask"])
        AL.append(rs["probe_mask"] & ~rs["amp_locked"])
        AA.append(rs["probe_mask"] & ~rs["amp_adaptive"])
        TP.append(offset + pr["onset_s"].to_numpy(float))
        R.append(pr["rating"].to_numpy(float))
        Q1.append(pr["q1"].to_numpy(float))
        Q2.append(pr["q2"].to_numpy(float))
        Q3.append(pr["q3"].to_numpy(float))
        for name, v in sf["features"].items():
            F.setdefault(name, []).append(v)
        rlog.update({"duration_s": dur, "n_epochs": n_ep,
                     **{kk: vv for kk, vv in rs.items() if not isinstance(vv, np.ndarray)}})
        log["runs"].append(rlog)
        offset += n_ep * ep + C.run_gap_min * 60.0
        del raw
    if not T:
        raise RuntimeError(f"{sess['stem']}: khong co luot nao co EEG + probe")
    res = RD.time_resolution_s
    t_min = np.round(np.concatenate(T) / res) * res / 60.0
    t_probe = np.round(np.concatenate(TP) / res) * res / 60.0
    mask_locked = np.concatenate(AL)
    mask_adaptive = np.concatenate(AA)
    path = os.path.join(out_dir, f"{sess['sub']}_{sess['ses']}.npz")
    np.savez_compressed(path, t=t_min, mask=mask_locked, mask_probe=np.concatenate(MP), mask_adaptive=mask_adaptive,
                        format_version=RF.FORMAT_VERSION, t_probe=t_probe, rating=np.concatenate(R),
                        q1=np.concatenate(Q1), q2=np.concatenate(Q2), q3=np.concatenate(Q3),
                        sub=sess["sub"], ses=sess["ses"], group=sess["group"],
                        **{k: np.concatenate(v) for k, v in F.items()})
    ica_methods = sorted({r.get("ica_method", "") for r in log["runs"] if "ica_method" in r})
    log.update({"ica_method": ica_methods[0] if len(ica_methods) == 1 else "; ".join(ica_methods),
                "n_epochs": int(len(t_min)), "missing_frac": float((~mask_locked).mean()),
                "missing_frac_adaptive": float((~mask_adaptive).mean()), "n_probes": int(len(t_probe)),
                "n_rated": int(np.isfinite(np.concatenate(R)).sum())})
    with open(path.replace(".npz", "_prep_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, default=str)
    return path


def run(subjects=None, seed: int = CFG.SEED, n_jobs: int | None = None, do_ica: bool = True,
        verbose: bool = True) -> list[str]:
    from eeg import gates
    gates.require("D1")
    gates.require_preregistration(gates.PREDICTIONS_DS007216, gates.LOCK_DS007216)
    probes = DS.load_probes()
    subs = {s if s.startswith("sub-") else f"sub-{s.zfill(3)}" for s in subjects} if subjects else None
    sess_list = [s for s in DS.sessions() if subs is None or s["sub"] in subs or s["stem"] in (subjects or [])]
    done = []
    for i, s in enumerate(sess_list, 1):
        tag = f"[{i}/{len(sess_list)}] {s['stem']}"
        if not any("der_set" in r and os.path.isfile(r["der_set"]) for r in s["runs"]):
            if verbose:
                print(f"  {tag}: EEG chua tai, bo qua")
            continue
        out = os.path.join(FEATURES_DIR, f"{s['sub']}_{s['ses']}.npz")
        if os.path.isfile(out):
            stale = RF._stale_reason(out, do_ica)
            if stale is None:
                done.append(out)
                continue
            if verbose:
                print(f"  {tag}: {stale}, tinh lai", flush=True)
        if verbose:
            print(f"  {tag} ... ({time.strftime('%H:%M')})", flush=True)
        t0 = time.time()
        done.append(process_session(s, probes, seed=seed, n_jobs=n_jobs, do_ica=do_ica, verbose=verbose))
        if verbose:
            print(f"  {tag}: xong, {(time.time() - t0) / 60:.1f} phut", flush=True)
    return done
