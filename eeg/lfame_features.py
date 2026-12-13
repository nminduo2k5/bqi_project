"""
L-FAME: BrainVision EEG -> one feature file per analysed block, same format as
ds001787 (eeg.realdata_features), in data/lfame/derivatives/features/.

Per session (fixed before the lock, predictions_lfame.md):
  - 64 EEG channels, standard_1005 positions, 250 Hz (not resampled), notch 60 Hz;
    filters, bad channels, ICA + ICLabel on the whole recording
    (eeg.realdata_features.preprocess_raw)
  - blocks restCE01, restCE02 (group "rest") and slMedita (group "med") cut from
    the cleaned recording at their .vmrk onsets with their nominal lengths; a
    10-s grid from each block start; features of eeg.realdata_features
    (alpha_post on the posterior channels present, LZc on the 19 common channels)
  - no ratings: rating, t_probe, q1-q3 are empty arrays
File name {sub}_{visit}_{block}.npz; `ses` = "{visit}_{block}" so that
model.realdata.load_feature_sessions keeps the three blocks apart.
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
from eeg.loaders import lfame as DS
from model import config as CFG

C = CFG.LFAME
RD = CFG.REALDATA
FEATURES_DIR = DS.features_dir()
NO_PROBES = pd.DataFrame({"onset_s": pd.Series(dtype=float), "resp_end_s": pd.Series(dtype=float)})


def load_raw(sess: dict):
    import mne
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_brainvision(sess["vhdr"], preload=True, verbose="error")
    eeg = [c for c, t in zip(raw.ch_names, raw.get_channel_types()) if t == "eeg"]
    raw.pick(eeg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw.set_montage("standard_1005", on_missing="warn", verbose="error")
    if C.target_sfreq and abs(raw.info["sfreq"] - C.target_sfreq) > 1e-6:
        raw.resample(C.target_sfreq, verbose="error")
    return raw


def analysed_blocks() -> list[str]:
    return list(C.rest_blocks) + [C.med_block]


def process_session(sess: dict, out_dir: str = FEATURES_DIR, seed: int = CFG.SEED, n_jobs: int | None = None,
                    do_ica: bool = True) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    log = {"sub": sess["sub"], "ses": sess["ses"]}
    raw = load_raw(sess)
    raw = RF.preprocess_raw(raw, log, do_ica=do_ica, notch_hz=C.notch_hz)
    b = DS.blocks(sess)
    paths = []
    for k, name in enumerate(analysed_blocks()):
        if name not in b:
            log[name] = "marker missing"
            continue
        a, e = b[name]
        e = min(e, float(raw.times[-1]))
        seg = raw.copy().crop(a, e)
        sf = RF.session_features(seg, e - a, NO_PROBES, seed + 7919 * k, n_jobs)
        rs = sf["reasons"]
        res = RD.time_resolution_s
        t_min = np.round(sf["t_end_s"] / res) * res / 60.0
        group = "med" if name == C.med_block else "rest"
        path = os.path.join(out_dir, f"{sess['sub']}_{sess['visit']}_{name}.npz")
        empty = np.zeros(0)
        np.savez_compressed(path, t=t_min, mask=sf["mask"], mask_probe=rs["probe_mask"],
                            mask_adaptive=rs["probe_mask"] & ~rs["amp_adaptive"], format_version=RF.FORMAT_VERSION,
                            t_probe=empty, rating=empty, q1=empty, q2=empty, q3=empty, sub=sess["sub"],
                            ses=f"{sess['visit']}_{name}", group=group, visit=sess["visit"], block=name,
                            practice=sess["practice"], **{kk: v for kk, v in sf["features"].items()})
        blog = {**log, "block": name, "start_s": a, "end_s": e, "n_epochs": int(len(t_min)),
                "missing_frac": float((~sf["mask"]).mean()) if len(t_min) else 1.0,
                "missing_frac_adaptive": float((~(rs["probe_mask"] & ~rs["amp_adaptive"])).mean()) if len(t_min) else 1.0,
                **{kk: vv for kk, vv in rs.items() if not isinstance(vv, np.ndarray)}}
        with open(path.replace(".npz", "_prep_log.json"), "w", encoding="utf-8") as f:
            json.dump(blog, f, indent=2, default=str)
        paths.append(path)
    return paths


def run(subjects=None, seed: int = CFG.SEED, n_jobs: int | None = None, do_ica: bool = True,
        verbose: bool = True) -> list[str]:
    from eeg import gates
    gates.require("L1")
    gates.require_preregistration(gates.PREDICTIONS_LFAME, gates.LOCK_LFAME)
    subs = {s if s.startswith("sub-") else f"sub-{int(s):02d}" for s in subjects} if subjects else None
    sess_list = [s for s in DS.sessions() if subs is None or s["sub"] in subs]
    done = []
    for i, s in enumerate(sess_list, 1):
        tag = f"[{i}/{len(sess_list)}] {s['stem']}"
        if not (s["eeg"] and os.path.isfile(s["eeg"])):
            if verbose:
                print(f"  {tag}: EEG chua tai, bo qua")
            continue
        outs = [os.path.join(FEATURES_DIR, f"{s['sub']}_{s['visit']}_{b}.npz") for b in analysed_blocks()]
        if all(os.path.isfile(o) and RF._stale_reason(o, do_ica) is None for o in outs):
            done.extend(outs)
            continue
        if verbose:
            print(f"  {tag} ... ({time.strftime('%H:%M')})", flush=True)
        t0 = time.time()
        done.extend(process_session(s, seed=seed, n_jobs=n_jobs, do_ica=do_ica))
        if verbose:
            print(f"  {tag}: xong, {(time.time() - t0) / 60:.1f} phut", flush=True)
    return done
