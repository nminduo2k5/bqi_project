"""
Datasets added in Q1_pipeline.md v2.5 (ds007216, L-FAME, Sleep-EDF): checksum
verification of the shared downloader, the ds007216 rating, alignment and
session design, the L-FAME block markers and the EEG-only model, the Sleep-EDF
stage labels and the ordering test. Everything runs on synthetic files written
here; no download, no real data.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from eeg import fetch_common
from eeg.loaders import ds007216 as K
from eeg.loaders import lfame as L
from eeg.loaders import sleepedf as S
from model import config as CFG


# =============================================================================
# shared downloader
# =============================================================================
def test_checksums(tmp_path):
    p = tmp_path / "f.bin"
    data = b"hello bqi\n" * 1000
    p.write_bytes(data)
    assert fetch_common.verify(str(p), "sha256", hashlib.sha256(data).hexdigest()) is True
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert fetch_common.verify(str(p), "git", blob) is True
    assert fetch_common.verify(str(p), "git", "0" * 40) is False
    assert fetch_common.verify(str(p), None, None) is None


def test_download_items_skips_present_files(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("x")
    out = fetch_common.download_items([{"rel": "a.txt", "url": "http://invalid", "dest": str(p), "size": 1}],
                                      str(tmp_path / "manifest.csv"), dry_run=False, verbose=False)
    assert out["n_downloaded"] == 0


# =============================================================================
# ds007216
# =============================================================================
def test_rating_of():
    assert K.rating_of(1) == 9.0 and K.rating_of(9) == 1.0 and K.rating_of(5) == 5.0
    for bad in (0, 10, -9, "n/a", float("nan")):
        assert np.isnan(K.rating_of(bad))


def _write_run(d, scan_start=17.3182, n_trials=6, duration=603.4, jitter=0.0, seed=0):
    """Synthetic func events (scan time), EEG events (EEG time) and eeg.json of one run."""
    rng = np.random.default_rng(seed)
    rows, eeg_rows, t = [], [{"onset": 0.0, "duration": 0.0002, "trial_type": "New Segment/", "value": 1, "sample": 0}], 50.0
    for k in range(scan_start and 1 or 0):
        pass
    for v in range(30):
        eeg_rows.append({"onset": scan_start + 2 * v, "duration": 0.0002, "trial_type": "Tr/T  1", "value": 5, "sample": 0})
    for tr in range(1, n_trials + 1):
        for item in CFG.DS007216.items:
            dur = float(rng.uniform(1.5, 5.0))
            resp = 0.0 if (tr == 2 and item == "att") else float(rng.integers(1, 10))
            rows.append({"onset": t, "duration": dur, "offset": t + dur, "trial": tr, "item": item, "RT": dur / 2,
                         "response": resp})
            eeg_rows.append({"onset": t + scan_start + jitter, "duration": 0.0002, "trial_type": "Stimulus/S  1",
                             "value": 2, "sample": 0})
            t += dur
        t += float(rng.uniform(45, 60))
    func = os.path.join(d, "func_events.tsv")
    eeg = os.path.join(d, "eeg_events.tsv")
    js = os.path.join(d, "eeg.json")
    pd.DataFrame(rows).to_csv(func, sep="\t", index=False)
    pd.DataFrame(eeg_rows).sort_values("onset").to_csv(eeg, sep="\t", index=False)
    json.dump({"RecordingDuration": duration, "SamplingFrequency": 5000.0}, open(js, "w"))
    return {"func_events.tsv": func, "eeg_events.tsv": eeg, "eeg_eeg.json": js}


def test_decode_run_alignment_and_ratings(tmp_path):
    run = {"run": "run-001", **_write_run(str(tmp_path))}
    df, info = K.decode_run({"sub": "sub-001", "ses": "ses-001"}, run)
    assert len(df) == 6 and info["n_items_matched"] == info["n_items"] == 6 * 13
    assert info["median_offset_s"] < 1e-6
    assert np.isnan(df.loc[df["trial"] == 2, "rating"].iloc[0])           # mind blank -> missing
    ok = df["q1"].between(1, 9)
    assert np.allclose(df.loc[ok, "rating"], 10 - df.loc[ok, "q1"])
    assert (df["resp_end_s"] > df["onset_s"]).all() and df["onset_s"].iloc[0] == pytest.approx(50.0 + 17.3182)


def test_decode_run_realigns_constant_lag(tmp_path):
    """A constant lag between the volume markers and the item markers is
    recovered from the markers (rule of D0); the probes move with it."""
    run = {"run": "run-001", **_write_run(str(tmp_path), jitter=2.0)}
    df, info = K.decode_run({"sub": "sub-001", "ses": "ses-001"}, run)
    assert info["alignment"] == "marker_shift" and info["aligned"]
    assert info["n_items_matched"] == info["n_items"]
    assert df["onset_s"].iloc[0] == pytest.approx(50.0 + 17.3182 + 2.0, abs=1e-3)


def test_decode_run_flags_unalignable_run(tmp_path):
    """Markers that follow no constant lag: the run is flagged and left out."""
    run = {"run": "run-001", **_write_run(str(tmp_path))}
    ev = pd.read_csv(run["eeg_events.tsv"], sep="\t")
    st = ev["trial_type"] == "Stimulus/S  1"
    ev.loc[st, "onset"] += np.random.default_rng(1).uniform(-20, 20, st.sum())
    ev.to_csv(run["eeg_events.tsv"], sep="\t", index=False)
    df, info = K.decode_run({"sub": "sub-001", "ses": "ses-001"}, run)
    assert info["alignment"] == "unaligned" and not df["aligned"].any()


def test_session_design_joins_runs(tmp_path):
    sess = {"sub": "sub-001", "ses": "ses-001", "group": "ses-001", "runs": []}
    frames = []
    for r in range(3):
        d = tmp_path / f"r{r}"
        d.mkdir()
        run = {"run": f"run-00{r + 1}", **_write_run(str(d), seed=r)}
        sess["runs"].append(run)
        frames.append(K.decode_run(sess, run)[0])
    probes = pd.concat(frames, ignore_index=True)
    design, info = K.session_design(sess, probes)
    t = np.asarray(design.t_eeg)
    gaps = np.diff(t)
    assert (gaps > CFG.DS007216.run_gap_min - 1).sum() == 2              # two joins
    assert info["n_probes"] == 18 and len(design.t_probe) == 18
    assert 0.2 < info["missing_frac"] < 0.8
    rated, _ = K.session_design(sess, probes, require_rating=True)
    assert len(rated.t_probe) == 18 - 3                                    # trial 2 of every run is a mind blank


def test_first_runs_variant():
    from model import ds007216_pipeline as P
    ep = 10 / 60
    t = np.concatenate([np.arange(1, 61) * ep + k * (10 + 60) for k in range(3)])
    s = {"t": t, "y": np.zeros((len(t), 2)), "t_probe": np.array([1.0, 71.0, 141.0]), "rating": np.array([1.0, 2.0, 3.0])}
    s2 = P.first_runs(s, 2)
    assert len(s2["t"]) == 120 and list(s2["rating"]) == [1.0, 2.0]


def test_alignment_shift():
    from eeg.ds007216_features import alignment_shift
    raw = np.array([67.5, 72.9, 77.2, 150.0])
    shift, n = alignment_shift(raw - 17.3, raw)
    assert shift == pytest.approx(-17.3) and n == 4
    assert alignment_shift(np.zeros(0), raw) == (0.0, 0)


# =============================================================================
# L-FAME
# =============================================================================
def test_lfame_blocks(tmp_path):
    vhdr = tmp_path / "x.vhdr"
    vmrk = tmp_path / "x.vmrk"
    vhdr.write_text("NumberOfChannels=64\nSamplingInterval=4000\nBinaryFormat=IEEE_FLOAT_32\n")
    vmrk.write_text("[Marker Infos]\nMk1=Stimulus,S  4,5195,1,0\nMk2=Stimulus,S  2,52572,1,0\n"
                    "Mk3=Stimulus,S  1,130300,1,0\nMk4=Stimulus,S  3,267983,1,0\nMk5=Stimulus,S  5,345473,1,0\n")
    sess = {"vhdr": str(vhdr), "vmrk": str(vmrk), "eeg_bytes": 119392512}
    b = L.blocks(sess)
    assert set(b) == {"restOE", "restCE01", "Medita", "restCE02", "slMedita"}
    assert b["slMedita"][0] == pytest.approx(345473 / 250) and b["slMedita"][1] - b["slMedita"][0] == 480
    assert L.recording_s(sess) == pytest.approx(119392512 / (64 * 4) / 250)
    assert b["slMedita"][1] <= L.recording_s(sess) + 1


def test_eeg_only_model_and_design():
    from model import lfame_pipeline as P
    from model import realdata as R
    m = P.nominal()
    m2 = m.with_params(k_inh=0.5)
    assert type(m2) is P.EEGOnlyDMN and m2.k_inh == 0.5 and m2.alpha == m.alpha
    d = L.block_design(48)
    assert len(d.t_eeg) == 48 and d.t_probe == ()
    I = R.fisher_sum(m, [d] * 30, list(P.EEGOnlyDMN.FREE))
    assert I.shape == (7, 7) and np.all(np.isfinite(I)) and np.linalg.matrix_rank(I) == 7


def test_eeg_only_fit_recovers_k_inh():
    """Simulated blocks without ratings: the EEG-only fit returns the time constant."""
    from model import lfame_pipeline as P
    from model import realdata as R
    truth = P.nominal(k_inh=0.6)
    designs = [L.block_design(48) for _ in range(40)]
    sims = R.simulate_sessions(truth, designs, seed=3)
    r = R.fit_sessions(sims, base=P.nominal(), n_starts=2, seed=1)
    assert type(r["model"]) is P.EEGOnlyDMN
    assert set(r["params"]) == set(P.EEGOnlyDMN.FREE)
    assert abs(np.log(r["params"]["k_inh"] / 0.6)) < 0.5


# =============================================================================
# Sleep-EDF
# =============================================================================
def test_stage_labels():
    assert S.stage_label("Sleep stage 4") == "N3" and S.stage_label("Sleep stage 3") == "N3"
    assert S.stage_label("Sleep stage R") == "R" and S.stage_label("Sleep stage ?") == "other"
    assert S.stage_label("Movement time") == "other"


def test_ordering_test_detects_order():
    from model import sleepedf_analysis as A
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        base = rng.normal(0, 0.02)
        row = {"subject": i, "n_W": 50, "n_R": 50, "n_N3": 50, "n_N1": 10, "n_N2": 100}
        for f in A.FEATURES:
            row.update({f"{f}_W": 0.60 + base, f"{f}_R": 0.52 + base + rng.normal(0, 0.01),
                        f"{f}_N3": 0.25 + base + rng.normal(0, 0.01), f"{f}_N1": np.nan, f"{f}_N2": np.nan})
        rows.append(row)
    r = A.ordering_test(rows, "lzc")
    assert r["supported"] and r["n_subjects"] == 40 and r["page_p"] < 1e-6
    flipped = [{**row, "lzc_R": row["lzc_W"] + 0.05} for row in rows]
    assert not A.ordering_test(flipped, "lzc")["supported"]


def test_holm():
    from model import sleepedf_analysis as A
    assert A._holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
