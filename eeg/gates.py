"""
Kill-criteria gates (Q1_pipeline.md Sec 9) and the preregistration lock
(Sec 2), enforced in code: later steps refuse to run until earlier gates
have passed, and meditation data cannot be fetched before the predictions
file is locked.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATE_DIR = os.path.join(ROOT, "outputs", "gates")
PREREG_DIR = os.path.join(ROOT, "preregistration")
PREDICTIONS = os.path.join(PREREG_DIR, "predictions.md")
LOCK = os.path.join(PREREG_DIR, "predictions.lock")

GATES = {
    "G0": "Ki\u1ec3m \u0111\u1ecbnh c\xf4ng c\u1ee5 tr\xean d\u1eef li\u1ec7u t\u1ed5ng h\u1ee3p (m\u1ee5c 8)",
    "G1": "Pipeline t\u00e1i hi\u1ec7n wake > N3 v\u00e0 baseline > moderate (LZc)",
    "G2": "Hai t\u01b0\u01a1ng ph\u1ea3n tham chi\u1ebfu c\u00f9ng h\u01b0\u1edbng (cosine > 0.5)",
    "G3": "Parameter recovery c\u1ee7a m\xf4 h\xecnh 7.2",
    # Model paper gates (Q1_pipeline_model.md)
    "M0": "M\u1ec7nh \u0111\u1ec1 P1-P5: m\xf4 h\xecnh g\u1ed1c M0 c\xf3 l\u1ed7i to\u00e1n h\u1ecdc, M1 nh\u1ea5t qu\u00e1n",
    "M1": "Fisher/CRB kh\u1edbp sai s\u1ed1 ph\u1ee5c h\u1ed3i t\u1ea1i >= 80% \xf4 \u0111\u1ea1i di\u1ec7n",
    "M2": "LQG tr\xean tham s\u1ed1 th\u1eadt th\u1eafng bang-bang v\u00e0 kh\xf4ng \u0111i\u1ec1u khi\u1ec3n",
    # Real-data gates (Q1_pipeline.md v2.0, ds001787)
    "E0": "Gi\u1ea3i m\u00e3 rating ds001787: file h\u00e0nh vi kh\u1edbp events.tsv, Q1/Q2 bi\u1ebft \u0111\u01b0\u1ee3c",
    "E1": "X\u00e1c \u0111\u1ecbnh c\u1ea5u tr\u00fac M1-dev tr\u00ean l\u1ecbch probe th\u1eadt (Rothenberg) + CRB d\u1ef1 \u0111o\u00e1n",
    "E2": "X\u00e1c \u0111\u1ecbnh th\u1ef1c h\u00e0nh tr\u00ean d\u1eef li\u1ec7u th\u1eadt: RMSE bootstrap / SE trong [0.5, 2]",
    "E3": "\u0110\u1ee7 t\u1ed1t \u0111\u1ec3 di\u1ec5n gi\u1ea3i: ph\u1ea7n d\u01b0 tr\u1eafng, LOSO, ph\u00e2n t\u00edch nh\u1ea1y \u0111\u00e3 ch\u1ea1y",
    # Second real dataset (Q1_pipeline.md v2.4, OSF 3uszv): the same four gates
    "F0": "Gi\u1ea3i m\u00e3 rating OSF 3uszv t\u1eeb c\u1ed9t trigger: chu\u00f4ng + c\u00e2u tr\u1ea3 l\u1eddi + \u0111\u1ed9 ch\u1eafc ch\u1eafn h\u1ee3p l\u1ec7",
    "F1": "X\u00e1c \u0111\u1ecbnh c\u1ea5u tr\u00fac M1-dev tr\u00ean l\u1ecbch probe th\u1eadt c\u1ee7a OSF 3uszv (Rothenberg) + CRB d\u1ef1 \u0111o\u00e1n",
    "F2": "X\u00e1c \u0111\u1ecbnh th\u1ef1c h\u00e0nh tr\u00ean OSF 3uszv: RMSE bootstrap / SE trong [0.5, 2]",
    "F3": "\u0110\u1ee7 t\u1ed1t \u0111\u1ec3 di\u1ec5n gi\u1ea3i (OSF 3uszv): ph\u1ea7n d\u01b0 tr\u1eafng, LOSO, ph\u00e2n t\u00edch nh\u1ea1y \u0111\u00e3 ch\u1ea1y",
    # Third dataset (Q1_pipeline.md v2.5, ds007216, EEG-fMRI with experience sampling)
    "D0": "Giải mã rating ds007216 từ func events + khớp mốc S 1 trong EEG",
    "D1": "Xác định cấu trúc M1-dev trên lịch probe thật của ds007216 (Rothenberg) + CRB dự đoán",
    "D2": "Xác định thực hành trên ds007216: RMSE bootstrap / SE trong [0.5, 2]",
    "D3": "Đủ tốt để diễn giải (ds007216): phần dư trắng, LOSO, phân tích nhạy đã chạy",
    # Fourth dataset (L-FAME, EEG only)
    "L0": "L-FAME: đủ mốc khối (restCE01, slMedita, restCE02) trong file vmrk",
    "L1": "Xác định cấu trúc phần EEG của M1 trên khối thật của L-FAME + CRB dự đoán",
    "L2": "Xác định thực hành trên L-FAME: RMSE bootstrap / SE trong [0.5, 2]",
    # Fifth dataset (Sleep-EDF, ordering of the integration proxy)
    "S0": "Sleep-EDF: hypnogram giải mã được, >= 90 % cửa sổ phân tích có nhãn",
    "S1": "Sleep-EDF: đủ người có >= 10 epoch ở W, R, N3 + phân tích công suất",
}
REQUIRES = {"G1": ["G0"], "G2": ["G1"], "G3": ["G0"], "M1": ["M0"], "M2": ["M1"],
            "E1": ["E0"], "E2": ["E1"], "E3": ["E2"], "F1": ["F0"], "F2": ["F1"], "F3": ["F2"],
            "D1": ["D0"], "D2": ["D1"], "D3": ["D2"], "L1": ["L0"], "L2": ["L1"], "S1": ["S0"]}
PREDICTIONS_REALDATA = os.path.join(PREREG_DIR, "predictions_realdata.md")
LOCK_REALDATA = os.path.join(PREREG_DIR, "predictions_realdata.lock")
PREDICTIONS_OSF = os.path.join(PREREG_DIR, "predictions_osf3uszv.md")
LOCK_OSF = os.path.join(PREREG_DIR, "predictions_osf3uszv.lock")
PREDICTIONS_DS007216 = os.path.join(PREREG_DIR, "predictions_ds007216.md")
LOCK_DS007216 = os.path.join(PREREG_DIR, "predictions_ds007216.lock")
PREDICTIONS_LFAME = os.path.join(PREREG_DIR, "predictions_lfame.md")
LOCK_LFAME = os.path.join(PREREG_DIR, "predictions_lfame.lock")
PREDICTIONS_SLEEPEDF = os.path.join(PREREG_DIR, "predictions_sleepedf.md")
LOCK_SLEEPEDF = os.path.join(PREREG_DIR, "predictions_sleepedf.lock")


class GateError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record(gate: str, passed: bool, details: dict) -> str:
    os.makedirs(GATE_DIR, exist_ok=True)
    path = os.path.join(GATE_DIR, f"{gate}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"gate": gate, "description": GATES.get(gate, ""), "passed": bool(passed),
                   "time_utc": _now(), "details": details}, f, indent=2, ensure_ascii=False, default=str)
    return path


def status(gate: str) -> dict | None:
    try:
        with open(os.path.join(GATE_DIR, f"{gate}.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def require(*gates: str, force: bool = False) -> None:
    """Raise GateError unless every gate has passed. `force` overrides but is logged."""
    missing = [g for g in gates if not (status(g) or {}).get("passed")]
    if not missing:
        return
    if force:
        os.makedirs(GATE_DIR, exist_ok=True)
        with open(os.path.join(GATE_DIR, "overrides.log"), "a", encoding="utf-8") as f:
            f.write(f"{_now()}\tforced past {','.join(missing)}\n")
        return
    raise GateError(f"Cong chua pass: {', '.join(f'{g} ({GATES[g]})' for g in missing)}. "
                    "Chay buoc tuong ung truoc, hoac dung --force-gate (se bi ghi log).")


# ---- preregistration lock ----------------------------------------------------
def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def lock_predictions(predictions: str = PREDICTIONS, lock: str = LOCK) -> dict:
    if not os.path.isfile(predictions):
        raise GateError(f"Khong tim thay {predictions}")
    if os.path.isfile(lock):
        cur = read_lock(lock)
        if cur["sha256"] == _sha256(predictions):
            return cur
        raise GateError(f"{os.path.basename(predictions)} da bi sua sau khi khoa. Khong duoc khoa lai; "
                        "ghi thay doi thanh muc 'Sua doi sau dang ky' trong bai.")
    info = {"file": os.path.relpath(predictions, ROOT).replace(os.sep, "/"), "sha256": _sha256(predictions),
            "locked_utc": _now()}
    with open(lock, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info


def read_lock(lock: str = LOCK) -> dict:
    with open(lock, encoding="utf-8") as f:
        return json.load(f)


def require_preregistration(predictions: str = PREDICTIONS, lock: str = LOCK) -> dict:
    """Used by the fetchers before any meditation EEG is downloaded."""
    if not os.path.isfile(lock):
        raise GateError(f"Chua khoa dang ky truoc ({os.path.basename(predictions)}). "
                        "Chay: python main.py realdata preregister --yes")
    info = read_lock(lock)
    if info["sha256"] != _sha256(predictions):
        raise GateError(f"{os.path.basename(predictions)} khac ban da khoa (hash khong khop).")
    return info