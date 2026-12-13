"""
Third real dataset (Q1_pipeline.md v2.5): ds007216 fitted with the same code as
ds001787 and OSF 3uszv (model.realdata), with its own feature directory,
results directory, gates D0-D3, preregistration lock, keep criteria and
sensitivity variants. The two groups of the group analysis are the two scanning
sessions (ses-001, ses-002): the test-retest check of log k_inh within one
laboratory (predictions_ds007216.md, D-H5).

    python main.py ds007216 fetch | ratings | design-crb | preregister | fetch --kind eeg | preprocess | fit | boot | check
"""
from __future__ import annotations

import json
import os

import numpy as np

from eeg import gates
from eeg.loaders import ds007216 as DS
from model import config as CFG
from model import realdata as R

C = CFG.DS007216
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, C.results_dir)
FEATURES = DS.features_dir()
LOAD_KW = {"max_missing": C.max_missing_frac, "min_probes": C.min_probes_per_session}


def mde_log() -> float:
    """MDE of the ses-002 - ses-001 log k_inh difference from D1, NaN before design-crb."""
    path = os.path.join(RESULTS, "e1_design_crb.json")
    if not os.path.isfile(path):
        return float("nan")
    with open(path, encoding="utf-8") as f:
        return float(json.load(f).get("group_difference_log_k_inh", {}).get("mde_80pct_alpha05", float("nan")))


def _common(output_dir: str | None) -> dict:
    return {"feature_dir": FEATURES, "output_dir": output_dir or RESULTS, "artifact_rule": C.artifact_rule,
            "load_kw": LOAD_KW}


def design_crb(output_dir: str | None = None, verbose: bool = True) -> dict:
    return R.design_crb(output_dir=output_dir or RESULTS, verbose=verbose, designs_info=DS.all_designs(),
                        gate=("D0", "D1"), lock=gates.LOCK_DS007216)


def run_fit(output_dir: str | None = None, **kw) -> dict:
    kw.setdefault("refine_rounds", 3)  # deviation: optimizer stopped below profile points (D2, 12/12/2026)
    return R.run_fit(**_common(output_dir), gate="D1", mde_log=mde_log(), **kw)


def run_groups(output_dir: str | None = None, **kw) -> dict:
    return R.run_groups(**_common(output_dir), gate="D1", mde_log=mde_log(), **kw)


def run_boot(output_dir: str | None = None, **kw) -> dict:
    return R.run_boot(**_common(output_dir), gate="D1", gate_record="D2", **kw)


def first_runs(s: dict, n_runs: int = 2) -> dict:
    """Keep the first `n_runs` runs of a session: epochs and probes before the
    start of run n_runs + 1 (the runs are separated by gaps of C.run_gap_min)."""
    t = np.asarray(s["t"], float)
    gaps = np.flatnonzero(np.diff(t) > C.run_gap_min / 2)
    if len(gaps) < n_runs:
        return s
    t_cut = t[gaps[n_runs - 1]] + 1e-9
    keep = t <= t_cut
    tp = np.asarray(s["t_probe"], float)
    kp = tp <= t_cut
    return {**s, "t": t[keep], "y": np.asarray(s["y"])[keep], "t_probe": tp[kp], "rating": np.asarray(s["rating"])[kp]}


def sensitivity_loaders() -> dict:
    """Locked variants of predictions_ds007216.md: the three alternative
    features, z-scoring per session, sessions with <= 60 % missing epochs
    (the 20 % rule of ds001787 cannot be met: the probe sequences alone mask
    ~40 %), the first two runs of every session, and the fixed 150 uV rule."""
    base = R.default_sensitivity_loaders(FEATURES, C.artifact_rule, load_kw=LOAD_KW)
    load = lambda **kw: R.load_feature_sessions(FEATURES, artifact_rule=C.artifact_rule, **{**LOAD_KW, **kw})[0]
    out = {k: v for k, v in base.items() if k not in ("missing_le_20pct", "first_20_probes")}
    out["missing_le_60pct"] = lambda: load(max_missing=0.60)
    out["first_two_runs"] = lambda: [first_runs(s, 2) for s in load()]
    return out


def run_check(output_dir: str | None = None, **kw) -> dict:
    kw.setdefault("sensitivity_loaders", sensitivity_loaders())
    return R.run_check(**_common(output_dir), gate="D2", gate_record="D3", **kw)


def run(step: str, **kw) -> dict:
    return {"design-crb": design_crb, "fit": run_fit, "groups": run_groups, "boot": run_boot, "check": run_check}[step](**kw)
