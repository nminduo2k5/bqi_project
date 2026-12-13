"""
Sleep-EDF: per-epoch complexity of the spontaneous EEG across sleep stages.

Per recording (fixed before the lock, predictions_sleepedf.md):
  - EEG Fpz-Cz and Pz-Oz at 100 Hz, 0.5-40 Hz FIR band-pass
  - the scored 30-s epochs of the analysed window (eeg.loaders.sleepedf.hypnogram);
    an epoch is dropped when its peak-to-peak exceeds 500 uV on either channel
  - features per epoch: lzc (multivariate LZc of the two channels, entropy
    normalisation, eeg.metrics.lzc), lzc_si (its spectrally controlled z-score
    against 20 multivariate phase-randomised surrogates, as for Phi in the other
    datasets), lzc_fpz, lzc_pz (single-channel LZc)
One npz per recording in data/sleepedf/derivatives/features/.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eeg.loaders import sleepedf as DS
from eeg.metrics.lzc import lzc
from eeg.surrogate import spectrally_controlled
from model import config as CFG

C = CFG.SLEEPEDF
FEATURES_DIR = DS.features_dir()
FORMAT_VERSION = 1


def epoch_features(X: np.ndarray, seed: int) -> dict:
    sc = spectrally_controlled(lambda Y: lzc(Y, norm="entropy"), X, n_surrogates=C.n_surrogates,
                               multivariate=True, rng=np.random.default_rng(seed))
    return {"lzc": sc["raw"], "lzc_si": sc["z"], "lzc_fpz": lzc(X[:1], norm="entropy"),
            "lzc_pz": lzc(X[1:2], norm="entropy")}


def _job(args):
    X, seed = args
    return epoch_features(X, seed)


def process_recording(rec: dict, out_dir: str = FEATURES_DIR, seed: int = CFG.SEED, n_jobs: int | None = None) -> str:
    import mne
    os.makedirs(out_dir, exist_ok=True)
    raw = mne.io.read_raw_edf(rec["psg"], include=list(C.channels), preload=True, verbose="error")
    raw.pick(list(C.channels))
    raw.filter(C.l_freq, C.h_freq, fir_design="firwin", verbose="error")
    sf = raw.info["sfreq"]
    X = raw.get_data()
    hyp = DS.hypnogram(rec)
    n_t = int(round(C.epoch_s * sf))
    onsets, stages, segs = [], [], []
    for _, row in hyp.iterrows():
        a = int(round(row["onset_s"] * sf))
        if a < 0 or a + n_t > X.shape[1] or row["stage"] == "other":
            continue
        onsets.append(row["onset_s"])
        stages.append(row["stage"])
        segs.append(X[:, a:a + n_t])
    segs = np.stack(segs) if segs else np.zeros((0, 2, n_t))
    ptp_uv = (segs.max(axis=2) - segs.min(axis=2)) * 1e6 if len(segs) else np.zeros((0, 2))
    reject = np.any(ptp_uv > C.reject_uv, axis=1)
    keep = np.flatnonzero(~reject)
    jobs = [(segs[k], seed + 7919 * int(k)) for k in keep]
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    if n_jobs == 1 or len(jobs) < 8:
        rows = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            rows = list(ex.map(_job, jobs, chunksize=8))
    feats = {k: np.full(len(segs), np.nan) for k in ("lzc", "lzc_si", "lzc_fpz", "lzc_pz")}
    for k, r in zip(keep, rows):
        for name, v in r.items():
            feats[name][k] = v
    path = os.path.join(out_dir, f"{rec['key']}.npz")
    np.savez_compressed(path, onset_s=np.asarray(onsets, float), stage=np.asarray(stages, dtype="U3"),
                        reject=reject, subject=rec["subject"], night=rec["night"], format_version=FORMAT_VERSION,
                        **feats)
    return path


def run(seed: int = CFG.SEED, n_jobs: int | None = None, verbose: bool = True) -> list[str]:
    from eeg import gates
    gates.require("S1")
    gates.require_preregistration(gates.PREDICTIONS_SLEEPEDF, gates.LOCK_SLEEPEDF)
    recs = DS.recordings()
    done = []
    for i, r in enumerate(recs, 1):
        tag = f"[{i}/{len(recs)}] {r['key']}"
        out = os.path.join(FEATURES_DIR, f"{r['key']}.npz")
        if os.path.isfile(out):
            done.append(out)
            continue
        if not os.path.isfile(r["psg"]):
            if verbose:
                print(f"  {tag}: PSG chua tai, bo qua")
            continue
        t0 = time.time()
        if verbose:
            print(f"  {tag} ... ({time.strftime('%H:%M')})", flush=True)
        done.append(process_recording(r, seed=seed, n_jobs=n_jobs))
        if verbose:
            print(f"  {tag}: xong, {(time.time() - t0) / 60:.1f} phut", flush=True)
    return done
