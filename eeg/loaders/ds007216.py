"""
Third real dataset (Q1_pipeline.md v2.5): OpenNeuro ds007216 / NEMAR on007216
(Kucyi lab, CC0), simultaneous EEG-fMRI with resting-state multidimensional
experience sampling. 24 adults, 47 scanning sessions, three ExperienceSampling
runs per session (~10.5 min); in every run six trials of 45-60 s fixation
followed by 13 self-paced items rated 1-9 (12 s limit each).

Files used
  sub-XXX/ses-YYY/func/*_task-ExperienceSampling_run-R_events.tsv
      one row per item: onset / offset in seconds since the start of the scan,
      trial, item (att, past, fut, self, ppl, arou, aff, eng, mvmt, delib, image,
      ling, conf), RT, response
  sub-XXX/ses-YYY/eeg/*_run-R_events.tsv
      EEG markers in EEG time: "Tr/T  1" = fMRI volume (the first one is the
      start of the scan), "Stimulus/S  1" = onset of every item
  derivatives/sub-XXX/ses-YYY/eeg/*_run-R_*_Bergen_CWreg.set/.fdt
      EEG after MR-gradient (BERGEN) and carbon-wire-loop regression, 250 Hz
      (downloaded only after the preregistration lock)

Alignment: EEG time = scan time + onset of the first volume marker. Gate D0
checks it against the "S  1" markers (every item onset within 0.5 s).

Rating (predictions_ds007216.md): r = 10 - att, i.e. 9 = completely physical
(attention on the world / the body), 1 = completely mental (absorbed in
thought); att = 0 (mind blank key) or outside 1..9 is missing. Each probe's
time is the onset of its first item (att); the probe window runs from there to
the offset of the last item (conf) + 3 s.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

import numpy as np
import pandas as pd

from model import config as CFG

C = CFG.DS007216
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RUN_FILE = re.compile(r"^sub-(\d+)/ses-(\d+)/(eeg|func)/sub-\1_ses-\2_task-ExperienceSampling_run-(\d+)_"
                      r"(events\.tsv|events\.json|channels\.tsv|eeg\.json)$")
DER_FILE = re.compile(r"^derivatives/sub-(\d+)/ses-(\d+)/eeg/sub-\1_ses-\2_task-ExperienceSampling_run-(\d+)_"
                      r".*" + re.escape(C.eeg_suffix) + r"\.(set|fdt)$")
ROOT_FILES = ("participants.tsv", "participants.json", "README.md", "dataset_description.json", "CHANGES")


def data_dir() -> str:
    return os.path.join(ROOT, C.data_dir)


def meta_dir() -> str:
    return os.path.join(data_dir(), "meta")


def derivatives_dir() -> str:
    return os.path.join(data_dir(), "derivatives")


def features_dir() -> str:
    return os.path.join(derivatives_dir(), "features")


# =============================================================================
# Manifest and download plan
# =============================================================================
def manifest(refresh: bool = False) -> list[dict]:
    """File list of the NEMAR copy (path, size, checksum, url), cached in meta/."""
    path = os.path.join(meta_dir(), "manifest.json")
    if refresh or not os.path.isfile(path):
        os.makedirs(meta_dir(), exist_ok=True)
        with urllib.request.urlopen(f"{C.base_url}/manifest.json", timeout=120) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _item(e: dict) -> dict:
    return {"rel": e["path"], "url": e.get("url") or f"{C.base_url}/{e['path']}",
            "dest": os.path.join(data_dir(), *e["path"].split("/")), "size": int(e.get("size") or 0),
            "alg": e.get("checksum_algorithm"), "checksum": e.get("checksum")}


def plan(kind: str = "meta", subjects=None) -> list[dict]:
    """kind = "meta": events, sidecars and participant files (no EEG samples,
    allowed before the lock); "eeg": the corrected EEG derivatives of the
    ExperienceSampling runs (after the lock)."""
    subs = {s.replace("sub-", "").zfill(3) for s in subjects} if subjects else None
    out = []
    for e in manifest():
        p = e["path"]
        if "/._" in p or p.startswith("._"):
            continue                                  # macOS AppleDouble files of the upload
        if kind == "meta":
            m = RUN_FILE.match(p)
            if (m and (subs is None or m.group(1) in subs)) or p in ROOT_FILES:
                out.append(_item(e))
        elif kind == "eeg":
            m = DER_FILE.match(p)
            if m and (subs is None or m.group(1) in subs):
                out.append(_item(e))
        else:
            raise ValueError(kind)
    return out


def fetch(kind: str = "meta", subjects=None, dry_run: bool = False, force_gate: bool = False,
          verbose: bool = True) -> dict:
    from eeg import gates
    from eeg.fetch_common import download_items
    if kind == "eeg" and not dry_run:
        gates.require("D1", force=force_gate)
        gates.require_preregistration(gates.PREDICTIONS_DS007216, gates.LOCK_DS007216)
    items = plan(kind, subjects)
    return download_items(items, os.path.join(data_dir(), "manifest.csv"), dry_run=dry_run, verbose=verbose,
                          label=f"ds007216 {kind}: ")


# =============================================================================
# Sessions and runs
# =============================================================================
def _local(rel: str) -> str:
    return os.path.join(data_dir(), *rel.split("/"))


def sessions() -> list[dict]:
    """One dict per scanning session with its ExperienceSampling runs (from the
    manifest, so it works before anything is downloaded)."""
    runs: dict = {}
    for e in manifest():
        p = e["path"]
        if "/._" in p:
            continue
        m = RUN_FILE.match(p)
        d = DER_FILE.match(p)
        if m:
            key, run, kind = (m.group(1), m.group(2)), m.group(4), f"{m.group(3)}_{m.group(5)}"
        elif d:
            key, run, kind = (d.group(1), d.group(2)), d.group(3), f"der_{d.group(4)}"
        else:
            continue
        runs.setdefault(key, {}).setdefault(run, {})[kind] = _local(p)
    out = []
    for (sub, ses), rr in sorted(runs.items()):
        lst = [{"run": f"run-{r}", **files} for r, files in sorted(rr.items())]
        out.append({"sub": f"sub-{sub}", "ses": f"ses-{ses}", "group": f"ses-{ses}", "runs": lst,
                    "stem": f"sub-{sub}_ses-{ses}"})
    return out


# =============================================================================
# Ratings (gate D0)
# =============================================================================
def rating_of(att) -> float:
    try:
        v = float(att)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(v) or v < 1 or v > 9:
        return float("nan")                          # 0 = mind blank key; anything else outside the scale
    return float(C.rating_reverse_from - v)


def eeg_markers(eeg_events_tsv: str) -> dict:
    ev = pd.read_csv(eeg_events_tsv, sep="\t", encoding="utf-8-sig")
    tt = ev["trial_type"].astype(str)
    vol = ev.loc[tt.str.startswith("Tr/"), "onset"].to_numpy(float)
    # item onsets: the stimulus code changed between recording periods (S 1, S 39, S167);
    # every onset is followed by S255 (trigger reset); 84 per run = 78 items + 6 fixation onsets
    code = tt.str.replace(" ", "")
    s1 = ev.loc[code.str.match(r"^Stimulus/S\d+$") & (code != "Stimulus/S255"), "onset"].to_numpy(float)
    return {"scan_start_s": float(vol.min()) if len(vol) else float("nan"), "n_volumes": int(len(vol)),
            "s1_onsets": s1, "last_marker_s": float(ev["onset"].max())}


def _match(pred: np.ndarray, marks: np.ndarray) -> tuple[int, float]:
    """Items matched within the tolerance, and the median distance. Items follow
    each other within 1-5 s, so a nearest-marker match could hide a shift onto
    the next item: pair in order when the counts agree."""
    if len(marks) == 0 or not np.all(np.isfinite(pred)):
        return 0, float("nan")
    if len(marks) == len(pred):
        d = np.abs(np.sort(pred) - np.sort(marks))
    else:
        d = np.abs(pred[:, None] - marks[None, :]).min(axis=1)
    return int((d <= C.d0_max_offset_s).sum()), float(np.median(d))


def best_shift(rel: np.ndarray, marks: np.ndarray) -> tuple[float, int]:
    """Offset (EEG time - scan time) that matches the most item onsets to
    markers within the tolerance; candidates are all marker - item differences."""
    if len(marks) == 0 or len(rel) == 0:
        return float("nan"), 0
    marks = np.sort(marks)
    best, n_best = float("nan"), -1
    for c in np.unique(np.round((marks[None, :] - rel[:, None]).ravel(), 3)):
        p = rel + c
        j = np.clip(np.searchsorted(marks, p), 1, len(marks) - 1)
        d = np.minimum(np.abs(p - marks[j - 1]), np.abs(p - marks[j]))
        n = int((d <= C.d0_max_offset_s).sum())
        if n > n_best:
            best, n_best = float(c), n
    return best, n_best


def decode_run(sess: dict, run: dict) -> tuple[pd.DataFrame, dict]:
    """One row per probe (trial) of a run, times in EEG seconds.

    Alignment (fixed before the lock): EEG time = scan time + onset of the first
    volume marker. When fewer than 90 % of the item onsets then fall within
    0.1 s of a stimulus marker (no volume markers, or a constant lag), the offset
    that matches the most items is used instead, provided it matches >= 90 %;
    otherwise the run is flagged `aligned = False` and left out (EEG and probes)."""
    fe = pd.read_csv(run["func_events.tsv"], sep="\t", encoding="utf-8-sig")
    mk = eeg_markers(run["eeg_events.tsv"])
    with open(run["eeg_eeg.json"], encoding="utf-8") as f:
        duration_s = float(json.load(f).get("RecordingDuration", float("nan")))
    rel = fe["onset"].to_numpy(float)
    s1 = mk["s1_onsets"]
    off, method = mk["scan_start_s"], "first_volume"
    matched, med_off = _match(rel + off, s1)
    if matched < 0.9 * len(rel):
        c, n = best_shift(rel, s1)
        if n >= 0.9 * len(rel):
            off, method = c, "marker_shift"
            matched, med_off = _match(rel + off, s1)
        else:
            method = "unaligned"
    aligned = method != "unaligned"
    rows = []
    for trial, g in fe.groupby("trial", sort=True):
        g = g.set_index("item")
        if "att" not in g.index:
            continue
        resp = {it: (float(g.loc[it, "response"]) if it in g.index else float("nan")) for it in C.items}
        rows.append({"sub": sess["sub"], "ses": sess["ses"], "run": run["run"], "trial": int(trial),
                     "onset_s": float(g.loc["att", "onset"]) + off,
                     "resp_end_s": float(g["offset"].max()) + off,
                     "rating": rating_of(resp.get(C.rating_item)),
                     "q1": resp["att"], "q2": resp["eng"], "q3": resp["conf"],
                     **{f"item_{k}": v for k, v in resp.items()}, "run_duration_s": duration_s,
                     "aligned": aligned})
    info = {"sub": sess["sub"], "ses": sess["ses"], "run": run["run"], "n_trials": len(rows),
            "n_items": int(len(fe)), "n_items_matched": matched, "median_offset_s": med_off,
            "offset_s": off, "scan_start_s": mk["scan_start_s"], "alignment": method, "aligned": aligned,
            "duration_s": duration_s}
    return pd.DataFrame(rows), info


def decode_all(save: bool = True, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    frames, infos, missing = [], [], []
    for s in sessions():
        for r in s["runs"]:
            need = ("func_events.tsv", "eeg_events.tsv", "eeg_eeg.json")
            if not all(k in r and os.path.isfile(r[k]) for k in need):
                missing.append(f"{s['stem']}_{r['run']}")
                continue
            df, info = decode_run(s, r)
            frames.append(df)
            infos.append(info)
    if not frames:
        raise RuntimeError("Chua co file events. Chay: python main.py ds007216 fetch")
    probes = pd.concat(frames, ignore_index=True)
    att = probes["q1"]
    n_items = sum(i["n_items"] for i in infos)
    summary = {"n_sessions": int(probes.groupby(["sub", "ses"]).ngroups), "n_runs": len(infos),
               "n_subjects": int(probes["sub"].nunique()), "n_probes": int(len(probes)),
               "n_rated": int(probes["rating"].notna().sum()),
               "decoded_rate": float(probes["rating"].notna().mean()),
               "mind_blank": int((att == 0).sum()), "out_of_range": int(((att < 0) | (att > 9)).sum()),
               "item_match_rate": float(sum(i["n_items_matched"] for i in infos) / max(n_items, 1)),
               "alignment_counts": {m: sum(1 for i in infos if i["alignment"] == m)
                                    for m in ("first_volume", "marker_shift", "unaligned")},
               "runs_realigned": [f"{i['sub']}_{i['ses']}_{i['run']}" for i in infos if i["alignment"] == "marker_shift"],
               "runs_unaligned": [f"{i['sub']}_{i['ses']}_{i['run']}" for i in infos if not i["aligned"]],
               "median_offset_s": float(np.nanmedian([i["median_offset_s"] for i in infos])),
               "runs_missing_files": missing,
               "rating_counts": {str(int(k)): int(v) for k, v in probes["rating"].value_counts().sort_index().items()},
               "probe_gap_s_median": float(np.nanmedian(probes.groupby(["sub", "ses", "run"])["onset_s"].diff())),
               "probe_window_s_median": float(np.nanmedian(probes["resp_end_s"] - probes["onset_s"])),
               "runs": infos}
    if save:
        os.makedirs(derivatives_dir(), exist_ok=True)
        probes.to_csv(os.path.join(derivatives_dir(), "probes.csv"), index=False)
        with open(os.path.join(derivatives_dir(), "d0_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
    if verbose:
        print(f"ds007216: {summary['n_sessions']} phien, {summary['n_runs']} luot, {summary['n_probes']} lan hoi, "
              f"rating hop le {summary['decoded_rate']:.1%}, khop moc S 1 {summary['item_match_rate']:.1%} "
              f"(lech trung vi {summary['median_offset_s'] * 1000:.0f} ms)")
    return probes, summary


def gate_D0(summary: dict, verbose: bool = True) -> dict:
    from eeg import gates
    passed = bool(summary["decoded_rate"] >= C.d0_min_decoded and summary["n_sessions"] >= C.d0_min_sessions
                  and summary["item_match_rate"] >= C.d0_min_match)
    details = {k: v for k, v in summary.items() if k != "runs"}
    path = gates.record("D0", passed, details)
    if verbose:
        print(f"D0 {'PASS' if passed else 'FAIL'} -> {path}")
    return {"passed": passed, **details}


def load_probes() -> pd.DataFrame:
    return pd.read_csv(os.path.join(derivatives_dir(), "probes.csv"))


# =============================================================================
# Observation design (gate D1 and the fit)
# =============================================================================
def session_design(sess: dict, probes: pd.DataFrame, require_rating: bool = False,
                   run_durations: dict | None = None):
    """IrregularDesign of a session: the 10-s grid of each run from the start of
    its EEG, runs joined with a gap of C.run_gap_min (the state forgets the
    previous run), epochs overlapping a probe window masked, ratings at the
    probe onsets. `run_durations` (run -> s) overrides the sidecar durations
    (the fit uses the length of the corrected EEG)."""
    from model.fisher import IrregularDesign
    rd = CFG.REALDATA
    ep = rd.epoch_s
    pr_all = probes[(probes["sub"] == sess["sub"]) & (probes["ses"] == sess["ses"])]
    if "aligned" in pr_all.columns:
        pr_all = pr_all[pr_all["aligned"].astype(bool)]           # unaligned runs are left out
    t_all, mask_all, t_probe = [], [], []
    offset, n_probes, dur_total = 0.0, 0, 0.0
    for r in sess["runs"]:
        pr = pr_all[pr_all["run"] == r["run"]].sort_values("onset_s")
        if pr.empty:
            continue
        dur = (run_durations or {}).get(r["run"], float(pr["run_duration_s"].iloc[0]))
        n_ep = int(np.floor(dur / ep))
        t_end = np.arange(1, n_ep + 1) * ep
        mask = np.ones(n_ep, bool)
        for _, p in pr.iterrows():
            mask &= ~((t_end > p["onset_s"]) & (t_end - ep < p["resp_end_s"] + rd.probe_pad_after_s))
        keep = pr[pr["rating"].notna()] if require_rating else pr
        t_all.append(offset + t_end)
        mask_all.append(mask)
        t_probe.append(offset + keep["onset_s"].to_numpy(float))
        n_probes += len(keep)
        dur_total += dur
        offset += n_ep * ep + C.run_gap_min * 60.0
    t_end = np.concatenate(t_all) if t_all else np.zeros(0)
    mask = np.concatenate(mask_all) if mask_all else np.zeros(0, bool)
    tp = np.concatenate(t_probe) if t_probe else np.zeros(0)
    res = rd.time_resolution_s
    t_min = np.round(t_end / res) * res / 60.0
    tp_min = np.round(tp / res) * res / 60.0
    design = IrregularDesign(tuple(t_min), tuple(mask), tuple(mask), tuple(tp_min))
    info = {"sub": sess["sub"], "ses": sess["ses"], "group": sess["group"], "n_epochs": int(len(mask)),
            "n_masked": int((~mask).sum()), "missing_frac": float((~mask).mean()) if len(mask) else 1.0,
            "n_probes": int(n_probes), "duration_min": dur_total / 60.0}
    return design, info


def all_designs(require_rating: bool = False) -> list[tuple[dict, object, dict]]:
    probes = load_probes()
    out = []
    for s in sessions():
        d, info = session_design(s, probes, require_rating)
        if info["n_probes"]:
            out.append((s, d, info))
    return out
