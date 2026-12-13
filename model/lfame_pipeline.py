"""
Fourth dataset (Q1_pipeline.md v2.5): L-FAME, the EEG part of M1 only (no
ratings), with the fitting code of model.realdata. Gates L0-L2.

Model: M1 in deviation form with the read-out removed (EEGOnlyDMN: free
parameters k_inh, kappa (k_int), k_d, sigma_A, sigma_Phi, r_A, r_Phi); alpha,
beta and r_Q stay at their nominal values and do not enter the likelihood
(no probes). Units: blocks of 10-s epochs, one "session" per block.

Tests (predictions_lfame.md):
  L-H1  BQI eq. (51): the DMN suppression rate rises during meditation,
        log k_inh(slMedita) - log k_inh(rest, eyes closed) > 0, pre-training
        sessions (Wald CI of two group fits + LR test of a block-specific k_inh)
  L-H2  BQI prediction T5 over time: log k_inh(post) - log k_inh(pre) > 0 on
        the silent-meditation block of the completers
  L-H3  BQI prediction T2: kappa > 0 on the pre-training silent meditation
  precision: predicted CRB (L1) vs Fisher SE at the estimate vs parametric
        bootstrap RMSE (L2) on the pre-training silent meditation
"""
from __future__ import annotations

import json
import os

import numpy as np

from bqi.dmn_ode import DeviationDMN
from eeg import gates
from eeg.loaders import lfame as DS
from model import config as CFG
from model import realdata as R
from model.fisher import crb, identifiability_spectrum

C = CFG.LFAME
RD = CFG.REALDATA
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, C.results_dir)
FEATURES = DS.features_dir()
LOAD_KW = {"max_missing": C.max_missing_frac, "min_probes": 0}
# k_inh values at which the CRB is reported: nominal (5 min) and the two estimates of the paper
K_INH_GRID = (("nominal_5min", 0.20), ("ds001787_0.76min", 1 / 0.76), ("osf3uszv_7.1min", 1 / 7.1))


class EEGOnlyDMN(DeviationDMN):
    """M1 deviation form without the rating channel."""
    FREE = C.eeg_free
    FREE_RHO = C.eeg_free + ("rho_obs",)

    def with_params(self, **kw) -> "EEGOnlyDMN":
        d = {k: getattr(self, k) for k in DeviationDMN.FREE_RHO + ("A_max",)}
        d.update(kw)
        return EEGOnlyDMN(**d)


def nominal(k_inh: float | None = None) -> EEGOnlyDMN:
    p = RD.nominal()
    if k_inh is not None:
        p["k_inh"] = k_inh
    return EEGOnlyDMN(**p)


def _save(name: str, obj: dict, output_dir: str | None) -> str:
    d = output_dir or RESULTS
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)
    return path


# =============================================================================
# L1: identifiability and predicted CRB on the real block lengths (no EEG)
# =============================================================================
def design_crb(output_dir: str | None = None, verbose: bool = True) -> dict:
    gates.require("L0")
    path = os.path.join(DS.data_dir(), "derivatives", "l0_blocks.json")
    with open(path, encoding="utf-8") as f:
        l0 = json.load(f)
    ok = [s for s in l0["sessions"] if s.get("ok")]
    ep = RD.epoch_s
    n_rest = int(DS.BLOCK_S[C.rest_blocks[0]] // ep)
    n_med = int(DS.BLOCK_S[C.med_block] // ep)
    pre = [s for s in ok if s["visit"] == "pre"]
    comp = {s["sub"] for s in ok if s["visit"] == "post"} & {s["sub"] for s in pre}
    d_med_pre = [DS.block_design(n_med) for _ in pre]
    d_rest_pre = [DS.block_design(n_rest) for _ in pre for _b in C.rest_blocks]
    d_med_comp = [DS.block_design(n_med) for _ in comp]
    names = list(C.eeg_free)
    out = {"n_pre": len(pre), "n_completers": len(comp), "epochs_per_block": {"rest": n_rest, "med": n_med},
           "by_k_inh": {}}
    passed = True
    for label, k in K_INH_GRID:
        m = nominal(k)
        I_med = R.fisher_sum(m, d_med_pre, names)
        I_rest = R.fisher_sum(m, d_rest_pre, names)
        I_comp = R.fisher_sum(m, d_med_comp, names)
        spec = identifiability_spectrum(I_med, names, tol=RD.e1_eig_tol)
        c_med = {kk: v["rel_se"] for kk, v in crb(I_med, names, m).items()}
        c_rest = {kk: v["rel_se"] for kk, v in crb(I_rest, names, m).items()}
        c_comp = {kk: v["rel_se"] for kk, v in crb(I_comp, names, m).items()}
        se_mr = float(np.hypot(c_med["k_inh"], c_rest["k_inh"]))
        se_pp = float(np.hypot(c_comp["k_inh"], c_comp["k_inh"]))
        out["by_k_inh"][label] = {"k_inh": k, "rank": spec["rank"], "min_rel_eigenvalue": spec["min_rel_eigenvalue"],
                                  "crb_med_pre": c_med, "crb_rest_pre": c_rest, "crb_med_completers": c_comp,
                                  "mde_log_med_minus_rest": 2.80 * se_mr, "mde_log_post_minus_pre": 2.80 * se_pp}
        if label.startswith("nominal"):
            passed = bool(spec["rank"] == len(names) and all(np.isfinite(v) for v in c_med.values()))
    details = {"n_pre": len(pre), "n_completers": len(comp),
               "crb_k_inh_med_pre": {lab: out["by_k_inh"][lab]["crb_med_pre"]["k_inh"] for lab, _ in K_INH_GRID},
               "predictions_locked": os.path.isfile(gates.LOCK_LFAME)}
    gates.record("L1", passed, details)
    out["gate_L1"] = {"passed": passed, **details}
    _save("e1_design_crb.json", out, output_dir)
    if verbose:
        for lab, _ in K_INH_GRID:
            b = out["by_k_inh"][lab]
            print(f"  {lab}: rank {b['rank']}/{len(names)}, CRB rel k_inh med {b['crb_med_pre']['k_inh']:.3f}, "
                  f"rest {b['crb_rest_pre']['k_inh']:.3f}; MDE log med-rest {b['mde_log_med_minus_rest']:.2f}, "
                  f"post-pre {b['mde_log_post_minus_pre']:.2f}")
        print(f"L1 {'PASS' if passed else 'FAIL'}")
    return out


# =============================================================================
# Fits (after the lock and the features)
# =============================================================================
def load(**kw) -> tuple[list[dict], dict]:
    return R.load_feature_sessions(FEATURES, artifact_rule=C.artifact_rule, **{**LOAD_KW, **kw})


def session_sets(sessions: list[dict]) -> dict:
    pre = [s for s in sessions if s["ses"].startswith("pre_")]
    med = {(s["sub"], s["ses"].split("_")[0]): s for s in sessions if s["group"] == "med"}
    comp_subs = sorted({sub for (sub, v) in med if v == "pre"} & {sub for (sub, v) in med if v == "post"})
    comp = [{**med[(sub, v)], "group": v} for sub in comp_subs for v in ("pre", "post")]
    return {"pre_med_vs_rest": pre, "completers_pre_vs_post": comp,
            "pre_med": [s for s in pre if s["group"] == "med"]}


def _fit_block(sessions, n_starts, seed, label, verbose, n_prof):
    base = nominal()
    r = R.fit_sessions(sessions, base=base, n_starts=n_starts, seed=seed, label=label if verbose else None)
    m = r["model"]
    se = R.se_at_mle(m, sessions)["crb"]
    prof = {}
    for p in ("k_inh", "k_int"):
        v0 = getattr(m, p)
        grid = (v0 * np.exp(np.linspace(-CFG.PROFILE_LOG_HALF_RANGE, CFG.PROFILE_LOG_HALF_RANGE, n_prof))
                if p in m.POSITIVE else v0 + np.linspace(-0.8, 0.8, n_prof) * max(abs(v0), 1e-3))
        from eeg.model_fit import profile_likelihood
        ll = profile_likelihood(sessions, RD.epoch_s / 60.0, r, p, grid, n_starts=1)
        prof[p] = {"grid": grid.tolist(), "loglik": ll.tolist(), "unimodal": R.profile_unimodal(ll)}
    return r, {"params": r["params"], "loglik": r["loglik"], "n_sessions": len(sessions),
               "se": {k: v["se"] for k, v in se.items()}, "rel_se": {k: v["rel_se"] for k, v in se.items()},
               "time_constants_min": {"1/k_inh": 1 / m.k_inh, "1/k_d": 1 / m.k_d}, "profiles": prof}


def run_fit(seed: int = CFG.SEED, fast: bool = False, n_starts: int | None = None, output_dir: str | None = None,
            verbose: bool = True, force: bool = False) -> dict:
    gates.require("L1", force=force)
    sessions, info = load()
    if not sessions:
        raise RuntimeError("Chua co file dac trung (python main.py lfame preprocess)")
    sets = session_sets(sessions)
    stops = R.stop_checks(sessions, info["n_loaded"] + len(info["dropped"]), verbose)
    if (stops["K2_triggered"] or stops["K3_triggered"]) and not force:
        _save("fit_results.json", {"load": info, "stop_checks": stops, "stopped": True}, output_dir)
        raise RuntimeError("Tieu chi dung K2/K3 kich hoat (xem fit_results.json); day la ket qua can bao cao.")
    n_starts = n_starts or (2 if fast else RD.n_starts)
    n_prof = 5 if fast else CFG.PROFILE_N_GRID
    with open(os.path.join(output_dir or RESULTS, "e1_design_crb.json"), encoding="utf-8") as f:
        l1 = json.load(f)["by_k_inh"]["nominal_5min"]
    out = {"load": info, "stop_checks": stops, "n_sets": {k: len(v) for k, v in sets.items()}}
    # precision + L-H3 on the pre-training silent meditation
    r_med, out["pre_med"] = _fit_block(sets["pre_med"], n_starts, seed, "pre slMedita", verbose, n_prof)
    k = out["pre_med"]["params"]["k_int"]
    se_k = out["pre_med"]["se"]["k_int"]
    out["L_H3_kappa"] = {"kappa": k, "se": se_k, "ci95": [k - 1.96 * se_k, k + 1.96 * se_k],
                         "supported": bool(np.isfinite(se_k) and k - 1.96 * se_k > 0)}
    # L-H1: meditation vs rest, pre-training
    r_pre, out["pre_pooled"] = _fit_block(sets["pre_med_vs_rest"], n_starts, seed, "pre gop", verbose, n_prof)
    out["L_H1_med_vs_rest"] = R.group_fits(sets["pre_med_vs_rest"], r_pre["model"], 1 if fast else 2, seed,
                                           verbose=verbose, mde_log=l1["mde_log_med_minus_rest"])
    # L-H2: post vs pre on the silent meditation of the completers
    if sets["completers_pre_vs_post"]:
        r_c, out["completers_pooled"] = _fit_block(sets["completers_pre_vs_post"], n_starts, seed, "hoan thanh gop",
                                                   verbose, n_prof)
        out["L_H2_post_vs_pre"] = R.group_fits(sets["completers_pre_vs_post"], r_c["model"], 1 if fast else 2, seed,
                                               verbose=verbose, mde_log=l1["mde_log_post_minus_pre"])
    path = _save("fit_results.json", out, output_dir)
    if verbose:
        pm = out["pre_med"]
        print(f"  pre slMedita: 1/k_inh {pm['time_constants_min']['1/k_inh']:.2f} min (rel SE {pm['rel_se']['k_inh']:.2f}), "
              f"1/k_d {pm['time_constants_min']['1/k_d']:.2f} min, kappa CI {out['L_H3_kappa']['ci95']}")
        for key in ("L_H1_med_vs_rest", "L_H2_post_vs_pre"):
            e = out.get(key, {}).get("E_H5")
            if e:
                print(f"  {key}: {e['prediction']}, diff {e['diff']:.2f}, CI {np.round(e['ci95'], 2).tolist()}, "
                      f"LR p {out[key]['lr_k_inh_1df']['p']:.3g}")
        print(f"  -> {path}")
    return out


def run_boot(seed: int = CFG.SEED, fast: bool = False, n_boot: int | None = None, output_dir: str | None = None,
             verbose: bool = True, force: bool = False) -> dict:
    """L2: parametric bootstrap of the pre-training silent-meditation fit."""
    gates.require("L1", force=force)
    with open(os.path.join(output_dir or RESULTS, "fit_results.json"), encoding="utf-8") as f:
        fitres = json.load(f)
    sessions = session_sets(load()[0])["pre_med"]
    model = nominal().with_params(**fitres["pre_med"]["params"])
    n_boot = n_boot or (RD.n_boot_fast if fast else RD.n_boot)
    boots = R.bootstrap(model, sessions, n_boot, seed, n_starts=2, n_jobs=1 if fast else None, verbose=verbose)
    names = list(C.eeg_free)
    rmse = R.rmse_same_scale(boots, model, names)
    se = fitres["pre_med"]["rel_se"]
    ratio = {k: rmse[k] / se[k] if se[k] and np.isfinite(se[k]) and se[k] > 0 else float("nan") for k in rmse}
    lo, hi = RD.e2_ratio_bounds
    key = ("k_inh", "k_int", "k_d")
    inside = {k: bool(lo <= ratio[k] <= hi) for k in key}
    profiles_ok = all(v["unimodal"] for v in fitres["pre_med"]["profiles"].values())
    passed = bool(sum(inside.values()) >= 2 and profiles_ok)
    gates.record("L2", passed, {"ratio_rmse_over_se": ratio, "inside": inside, "profiles_unimodal": profiles_ok})
    out = {"n_boot": n_boot, "rmse_bootstrap": rmse, "se_at_mle": se, "ratio_rmse_over_se": ratio,
           "gate_L2": {"passed": passed, "inside": inside}, "boot_params": boots}
    _save("boot_results.json", out, output_dir)
    if verbose:
        print(f"L2 {'PASS' if passed else 'FAIL'}: RMSE/SE " + ", ".join(f"{k} {ratio[k]:.2f}" for k in key))
    return out


def run(step: str, **kw) -> dict:
    return {"design-crb": design_crb, "fit": run_fit, "boot": run_boot}[step](**kw)
