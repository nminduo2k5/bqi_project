"""
Fourth dataset (Q1_pipeline.md v2.5): L-FAME, Longitudinal Focused Attention
Meditation EEG (Li et al. 2026, arXiv 2605.22893; Hugging Face
L-FAME-Dataset-Benchmark/L-FAME, CC BY-NC 4.0, non-commercial research use).

74 novices (college students) randomised to Breath Focus (BF), Hare Krishna (HK)
or SA-TA-NA-MA (SA) practice; EEG before (ses-premedita) and, for 44 of them,
within a week after (ses-posmedita) six weeks of daily home practice. 64-channel
EASYCAP, mBrainTrain Smarting Pro X, 250 Hz, reference FCz, BrainVision files.

Blocks (experimenter key markers in the .vmrk, code -> block):
    S 4 restOE 120 s (eyes open)   S 2 restCE01 240 s (eyes closed)
    S 1 Medita 480 s (overt)       S 3 restCE02 240 s   S 5 slMedita 480 s (silent, eyes closed)
Analysed (predictions_lfame.md): restCE01 and restCE02 ("rest") and slMedita
("med"); the overt practice (chanting) and the eyes-open rest are not used.

No ratings during the session: the analysis is the EEG part of M1 (alpha, beta,
r_Q dropped), on 10-s epochs of each block.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

import numpy as np

from model import config as CFG

C = CFG.LFAME
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
API = f"https://huggingface.co/api/datasets/{C.repo}/tree/main"
RESOLVE = f"https://huggingface.co/datasets/{C.repo}/resolve/main"
EEG_FILE = re.compile(r"^(sub-\d+)/(ses-\w+)/eeg/\1_\2_task-meditation_eeg\.(eeg|vhdr|vmrk)$")
SIDE_FILE = re.compile(r"^(sub-\d+)/(ses-\w+)/eeg/\1_\2_task-meditation_(events\.tsv|eeg\.json|channels\.tsv)$")
ROOT_FILES = ("participants.tsv", "participants.json", "questionnaire_summary.xlsx", "dataset_description.json",
              "README.md")
CODE_TO_BLOCK = {code: name for name, code in C.block_codes}
BLOCK_S = dict(C.block_s)


def data_dir() -> str:
    return os.path.join(ROOT, C.data_dir)


def meta_dir() -> str:
    return os.path.join(data_dir(), "meta")


def features_dir() -> str:
    return os.path.join(data_dir(), "derivatives", "features")


# =============================================================================
# File list (Hugging Face tree API) and download plan
# =============================================================================
def _get_json(url: str):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r), r.headers.get("Link", "")


def _list(path: str = "", recursive: bool = False) -> list[dict]:
    url = f"{API}/{path}" if path else API
    url += "?recursive=true" if recursive else ""
    out = []
    while url:
        data, link = _get_json(url)
        out.extend(data)
        m = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
        url = m.group(1) if m else None
    return out


def tree(refresh: bool = False) -> list[dict]:
    """Every file of the repository except derivatives/ and figures/ (path,
    size, oid, lfs sha256), cached in meta/tree.json."""
    path = os.path.join(meta_dir(), "tree.json")
    if refresh or not os.path.isfile(path):
        os.makedirs(meta_dir(), exist_ok=True)
        top = _list()
        files = [e for e in top if e["type"] == "file"]
        for e in top:
            if e["type"] == "directory" and e["path"].startswith("sub-"):
                files.extend(x for x in _list(e["path"], recursive=True) if x["type"] == "file")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(files, f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _item(e: dict) -> dict:
    lfs = e.get("lfs") or {}
    return {"rel": e["path"], "url": f"{RESOLVE}/{e['path']}", "dest": os.path.join(data_dir(), *e["path"].split("/")),
            "size": int(lfs.get("size") or e.get("size") or 0),
            "alg": "sha256" if lfs.get("oid") else "git", "checksum": lfs.get("oid") or e.get("oid")}


def plan(kind: str = "meta", subjects=None) -> list[dict]:
    """kind = "meta": headers, marker files, sidecars, participants and the
    questionnaire workbook (no EEG samples); "eeg": the BrainVision .eeg files."""
    subs = {s if s.startswith("sub-") else f"sub-{int(s):02d}" for s in subjects} if subjects else None
    out = []
    for e in tree():
        p = e["path"]
        m = EEG_FILE.match(p) or SIDE_FILE.match(p)
        if m and subs is not None and m.group(1) not in subs:
            continue
        if kind == "meta":
            if p in ROOT_FILES or SIDE_FILE.match(p) or (EEG_FILE.match(p) and not p.endswith(".eeg")):
                out.append(_item(e))
        elif kind == "eeg":
            if EEG_FILE.match(p) and p.endswith(".eeg"):
                out.append(_item(e))
        else:
            raise ValueError(kind)
    return out


def fetch(kind: str = "meta", subjects=None, dry_run: bool = False, force_gate: bool = False,
          verbose: bool = True) -> dict:
    from eeg import gates
    from eeg.fetch_common import download_items
    if kind == "eeg" and not dry_run:
        gates.require("L1", force=force_gate)
        gates.require_preregistration(gates.PREDICTIONS_LFAME, gates.LOCK_LFAME)
    return download_items(plan(kind, subjects), os.path.join(data_dir(), "manifest.csv"), dry_run=dry_run,
                          verbose=verbose, label=f"L-FAME {kind}: ")


# =============================================================================
# Sessions and blocks (gate L0)
# =============================================================================
def _local(rel: str) -> str:
    return os.path.join(data_dir(), *rel.split("/"))


def participants() -> dict:
    """participant_id -> row of participants.tsv (practice group etc.)."""
    import pandas as pd
    path = _local("participants.tsv")
    if not os.path.isfile(path):
        return {}
    df = pd.read_csv(path, sep="\t")
    return {str(r["participant_id"]): r.to_dict() for _, r in df.iterrows()}


def practice_of(row: dict) -> str:
    for k in ("group", "Group", "meditation_group", "technique", "condition"):
        if k in row and isinstance(row[k], str):
            return row[k]
    return "unknown"


def sessions() -> list[dict]:
    files: dict = {}
    size_eeg: dict = {}
    for e in tree():
        m = EEG_FILE.match(e["path"])
        if m:
            files.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = _local(e["path"])
            if m.group(3) == "eeg":
                size_eeg[(m.group(1), m.group(2))] = int((e.get("lfs") or {}).get("size") or e.get("size") or 0)
    parts = participants()
    out = []
    for (sub, ses), f in sorted(files.items()):
        out.append({"sub": sub, "ses": ses, "visit": "pre" if "pre" in ses else "post",
                    "practice": practice_of(parts.get(sub, {})), "vhdr": f.get("vhdr"), "vmrk": f.get("vmrk"),
                    "eeg": f.get("eeg"), "eeg_bytes": size_eeg.get((sub, ses), 0), "stem": f"{sub}_{ses}"})
    return out


def read_vhdr(path: str) -> dict:
    txt = open(path, encoding="utf-8", errors="replace").read()
    def num(key, cast=float):
        m = re.search(rf"^{key}=(.+)$", txt, re.M)
        return cast(m.group(1).strip()) if m else None
    fmt = re.search(r"^BinaryFormat=(.+)$", txt, re.M)
    return {"n_channels": num("NumberOfChannels", int), "sampling_interval_us": num("SamplingInterval"),
            "binary_format": fmt.group(1).strip() if fmt else None}


def blocks(sess: dict) -> dict:
    """block -> (start_s, end_s) from the .vmrk (block start + nominal length)."""
    hdr = read_vhdr(sess["vhdr"])
    sf = 1e6 / hdr["sampling_interval_us"]
    out = {}
    for line in open(sess["vmrk"], encoding="utf-8", errors="replace"):
        m = re.match(r"^Mk\d+=Stimulus,S\s*(\d+),(\d+),", line.strip())
        if m:
            name = CODE_TO_BLOCK.get(int(m.group(1)))
            if name and name not in out:
                start = int(m.group(2)) / sf
                out[name] = (start, start + BLOCK_S[name])
    return out


def recording_s(sess: dict) -> float:
    hdr = read_vhdr(sess["vhdr"])
    bpv = 4 if "FLOAT_32" in (hdr["binary_format"] or "") else 2
    return sess["eeg_bytes"] / (hdr["n_channels"] * bpv) * hdr["sampling_interval_us"] * 1e-6


def check_blocks(save: bool = True, verbose: bool = True) -> dict:
    need = list(C.rest_blocks) + [C.med_block]
    rows = []
    for s in sessions():
        if not (s["vhdr"] and s["vmrk"] and os.path.isfile(s["vhdr"]) and os.path.isfile(s["vmrk"])):
            rows.append({"stem": s["stem"], "ok": False, "reason": "missing vhdr/vmrk"})
            continue
        b = blocks(s)
        dur = recording_s(s)
        # a block is analysed when >= 90 % of its nominal length is recorded (cut at the end of the file)
        inside = all(n in b and min(b[n][1], dur) - b[n][0] >= 0.9 * BLOCK_S[n] for n in need)
        rows.append({"stem": s["stem"], "sub": s["sub"], "visit": s["visit"], "practice": s["practice"],
                     "blocks": {k: [round(v[0], 2), round(v[1], 2)] for k, v in b.items()},
                     "recording_s": dur, "ok": bool(inside)})
    ok = [r for r in rows if r["ok"]]
    pre = {r["sub"] for r in ok if r.get("visit") == "pre"}
    post = {r["sub"] for r in ok if r.get("visit") == "post"}
    summary = {"n_sessions": len(rows), "n_ok": len(ok), "ok_rate": len(ok) / max(len(rows), 1),
               "n_pre": len(pre), "n_post": len(post), "n_completers": len(pre & post),
               "practice_counts": {p: sum(1 for r in ok if r.get("practice") == p and r.get("visit") == "pre")
                                   for p in sorted({r.get("practice") for r in ok})},
               "not_ok": [r for r in rows if not r["ok"]], "sessions": rows}
    if save:
        os.makedirs(os.path.join(data_dir(), "derivatives"), exist_ok=True)
        with open(os.path.join(data_dir(), "derivatives", "l0_blocks.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    if verbose:
        print(f"L-FAME: {summary['n_ok']}/{summary['n_sessions']} phien du khoi; truoc {summary['n_pre']}, "
              f"sau {summary['n_post']}, ca hai {summary['n_completers']}")
    return summary


def gate_L0(summary: dict, verbose: bool = True) -> dict:
    from eeg import gates
    passed = bool(summary["ok_rate"] >= C.l0_min_blocks and summary["n_completers"] >= 30)
    details = {k: v for k, v in summary.items() if k != "sessions"}
    path = gates.record("L0", passed, details)
    if verbose:
        print(f"L0 {'PASS' if passed else 'FAIL'} -> {path}")
    return {"passed": passed, **details}


def block_design(n_epochs: int):
    """10-s grid of one block, every epoch observed, no ratings."""
    from model.fisher import IrregularDesign
    ep = CFG.REALDATA.epoch_s
    t = tuple(np.round(np.arange(1, n_epochs + 1) * ep / CFG.REALDATA.time_resolution_s)
              * CFG.REALDATA.time_resolution_s / 60.0)
    obs = tuple([True] * n_epochs)
    return IrregularDesign(t, obs, obs, ())
