#!/usr/bin/env python3
"""
main.py — Điểm khởi chạy trung tâm (CLI) cho dự án BQI.

Tổng hợp 3 việc: sinh dữ liệu tổng hợp (datasets), chạy thực nghiệm cho toàn
bộ thuật toán (experiments), và chạy bộ kiểm thử (tests) — tất cả điều khiển
được qua tham số dòng lệnh, không cần sửa code.

VÍ DỤ SỬ DỤNG
--------------
  # Chạy toàn bộ pipeline (sinh dữ liệu -> thực nghiệm -> test) với seed mặc định
  python main.py all

  # Chỉ sinh dữ liệu tổng hợp (tất cả), với seed tuỳ chỉnh
  python main.py generate-data --seed 123

  # Chỉ sinh một số dataset cụ thể, với kích thước tuỳ chỉnh
  python main.py generate-data --only pci,ode --n-subjects-per-state 60

  # Chạy toàn bộ thực nghiệm (10 thuật toán) và lưu hình + summary.json
  python main.py run-experiments --seed 7

  # Chỉ chạy một số thực nghiệm
  python main.py run-experiments --only bqi,com,hopfield

  # Chạy bộ test (pytest), có thể chỉ định 1 file/module test
  python main.py test
  python main.py test --path tests/test_hopfield.py -k "modern"

  # Xem danh sách dataset đã sinh ra và đọc nhanh 1 dataset
  python main.py list-data
  python main.py inspect-data --name pci_synthetic_subjects.csv

  # Xem thông tin cấu hình / các subcommand có sẵn
  python main.py info

  # Mở dashboard trực quan (Streamlit)
  python main.py dashboard --port 8501

  # Bài mô hình (Q1_pipeline_model.md): 5 gói kết quả, cổng M0–M2, kết quả vào outputs/results/model
  python main.py model theory              # P1–P5, cổng M0 (vài giây)
  python main.py model identifiability     # Rothenberg + CRB chính xác, Bảng 2 (~1 phút)
  python main.py model design              # lưới CRB + phục hồi MLE 24 ô, cổng M1 (nhiều giờ; --fast để thử)
  python main.py model control             # LQG vs bang-bang, cổng M2, độ bền theo design_grid_mle.csv
  python main.py model sensitivity --n-base 256   # Sobol/Saltelli cho bài (~1.5 giờ; mặc định 64 ~20 phút)
  python main.py model figures             # xuất hình PNG/PDF + bảng CSV/LaTeX vào outputs/paper/model
  python main.py model all --seed 42       # 5 bước + xuất hình: tái tạo toàn bộ bài
  python main.py model hardware            # "neural design": mạch neural dấu chấm tĩnh của vòng kín + VHDL (hw/)

  # Dữ liệu thật ds001787 (Q1_pipeline.md v2.0), theo thứ tự cổng E0 → E1 → khoá → tải → E2 → E3
  python main.py realdata ratings          # E0: giải mã Q1–Q3 từ file hành vi + events.tsv (không cần EEG)
  python main.py realdata design-crb       # E1: Rothenberg + CRB dự đoán trên lịch probe thật
  python main.py realdata preregister --yes
  python main.py realdata fetch [--dry-run] [--subjects sub-001 ...]   # 6,1 GB, cần lock
  python main.py realdata preprocess       # tiền xử lý + đặc trưng → data/ds001787/derivatives/features
  python main.py realdata fit | boot | check   # fit, E2, E3
  python main.py realdata groups           # làm lại riêng phần theo nhóm (E-H5) trên fit_results.json đã có
  python main.py realdata paper            # Hình 9–10, bảng, summary.json → outputs/paper/realdata_ds001787 (sau E3)

  # Bộ dữ liệu thứ hai: OSF 3uszv (Rodriguez-Larios 2021), 29 người thiền lâu năm + 29 người mới, cổng F0 → F3
  python main.py osf3uszv fetch [--dry-run] [--groups m c] [--conditions task med rest]
                                           # 12,1 GB file task (+3,2 GB med/rest), tải tiếp được khi đứt mạng
  python main.py osf3uszv ratings          # F0: giải mã probe từ cột trigger (không đọc mẫu EEG)
  python main.py osf3uszv design-crb       # F1: Rothenberg + CRB trên lịch probe thật
  python main.py osf3uszv preregister --yes
  python main.py osf3uszv preprocess       # đọc EEG, đặc trưng → data/osf3uszv/derivatives/features
  python main.py osf3uszv fit | groups | boot | check   # fit, F2, F3 → outputs/results/osf3uszv
  python main.py osf3uszv paper            # hình, bảng, summary.json → outputs/paper/osf3uszv (sau F3)
  python main.py osf3uszv compare [--joint]   # bảng so sánh hai bộ + kiểm tra lặp lại R1–R3 (+ fit chung) → outputs/paper/comparison

  # Bộ thứ ba: ds007216 (Kucyi, EEG-fMRI + experience sampling, CC0), cổng D0 → D3
  python main.py ds007216 fetch            # events + sidecar (~5 MB, không có mẫu EEG)
  python main.py ds007216 ratings          # D0: giải mã 13 câu hỏi, khớp mốc S 1
  python main.py ds007216 design-crb       # D1: Rothenberg + CRB trên lịch probe thật
  python main.py ds007216 preregister --yes
  python main.py ds007216 fetch --kind eeg [--dry-run]   # EEG đã khử nhiễu MR, 3,6 GB, cần lock
  python main.py ds007216 preprocess | fit | boot | check   # D2, D3 → outputs/results/ds007216

  # Bộ thứ tư: L-FAME (thiền tập trung, trước/sau 6 tuần, CC BY-NC), chỉ phần EEG của M1, cổng L0 → L2
  python main.py lfame fetch               # vhdr/vmrk/sidecar/bảng hỏi (nhỏ)
  python main.py lfame blocks              # L0: mốc khối restCE01, restCE02, slMedita
  python main.py lfame design-crb          # L1: CRB phần EEG trên độ dài khối thật
  python main.py lfame preregister --yes
  python main.py lfame fetch --kind eeg [--dry-run]      # file .eeg, ~14 GB, cần lock
  python main.py lfame preprocess | fit | boot           # L2 → outputs/results/lfame

  # Bộ thứ năm: Sleep-EDF Expanded (PhysioNet), thứ tự LZc tỉnh > REM > N3 (Bảng 4 BQI), cổng S0 → S1
  python main.py sleepedf fetch            # hypnogram đêm đầu (nhỏ)
  python main.py sleepedf hypnograms       # S0 + S1: giải mã nhãn, số người đủ W/R/N3
  python main.py sleepedf preregister --yes
  python main.py sleepedf fetch --kind eeg [--dry-run]   # PSG đêm đầu, ~3,6 GB, cần lock
  python main.py sleepedf preprocess | analyze           # → outputs/results/sleepedf

  # Pipeline Q1 (Q1_pipeline.md): kiểm định công cụ, cổng, đăng ký trước
  python main.py validate-tools            # cổng G0 (dữ liệu tổng hợp)
  python main.py validate-tools --g3       # + cổng G3 (phục hồi tham số mô hình 7.2, chậm)
  python main.py gates                     # trạng thái các cổng + khoá đăng ký trước
  python main.py preregister               # khoá preregistration/predictions.md (không đảo ngược)
  python main.py eeg chennu                # tiền xử lý + đặc trưng, bộ tham chiếu propofol
  python main.py eeg anphy --max-subjects 15   # tải từng người -> epoch theo giai đoạn ngủ -> đặc trưng
  python main.py eeg g1 | axis | status    # cổng G1, trục mức-ý-thức (G2), trạng thái
"""
from __future__ import annotations
import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "datasets", "generated")
DEFAULT_FIG_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
DEFAULT_RES_DIR = os.path.join(PROJECT_ROOT, "outputs", "results")


# =============================================================================
# Subcommand: generate-data
# =============================================================================
def cmd_generate_data(args):
    from datasets.generate_datasets import generate_all, ALL_DATASETS

    only = args.only.split(",") if args.only else None
    if only:
        valid = [o for o in only if o in ALL_DATASETS]
        invalid = set(only) - set(ALL_DATASETS)
        if invalid:
            print(f"[CẢNH BÁO] Bỏ qua dataset không hợp lệ: {sorted(invalid)}. "
                  f"Các lựa chọn hợp lệ: {ALL_DATASETS}")
        only = valid or None

    written = generate_all(
        seed=args.seed,
        out_dir=args.out_dir,
        only=only,
        n_subjects_per_state=args.n_subjects_per_state,
        n_ode_subjects=args.n_ode_subjects,
        n_bootstrap=args.n_bootstrap,
        n_kuramoto_trials=args.n_kuramoto_trials,
        n_quantum_trials=args.n_quantum_trials,
        verbose=not args.quiet,
    )
    print(f"\n✔ Đã sinh {sum(len(v) for v in written.values())} file dữ liệu.")


# =============================================================================
# Subcommand: run-experiments
# =============================================================================
def cmd_run_experiments(args):
    from experiments.run_all import run_all, ALL_EXPERIMENTS

    only = args.only.split(",") if args.only else None
    if only:
        valid = [o for o in only if o in ALL_EXPERIMENTS]
        invalid = set(only) - set(ALL_EXPERIMENTS)
        if invalid:
            print(f"[CẢNH BÁO] Bỏ qua thực nghiệm không hợp lệ: {sorted(invalid)}. "
                  f"Các lựa chọn hợp lệ: {ALL_EXPERIMENTS}")
        only = valid or None

    summary = run_all(
        seed=args.seed,
        fig_dir=args.fig_dir,
        res_dir=args.res_dir,
        only=only,
        save_figures=not args.no_figures,
        verbose=not args.quiet,
    )
    print(f"\n✔ Hoàn tất {len(summary)} thực nghiệm.")
    if args.print_summary:
        print(json.dumps(summary, indent=2, default=str))


# =============================================================================
# Subcommand: test
# =============================================================================
def cmd_test(args):
    import pytest

    pytest_args = [args.path or os.path.join(PROJECT_ROOT, "tests")]
    if args.keyword:
        pytest_args += ["-k", args.keyword]
    if args.verbose_pytest:
        pytest_args += ["-v"]
    else:
        pytest_args += ["-q"]
    if args.stop_on_fail:
        pytest_args += ["-x"]
    if args.markers:
        pytest_args += ["-m", args.markers]

    print(f"Chạy pytest với tham số: {pytest_args}\n")
    exit_code = pytest.main(pytest_args)
    sys.exit(exit_code)


# =============================================================================
# Subcommand: list-data
# =============================================================================
def cmd_list_data(args):
    data_dir = args.out_dir or DEFAULT_DATA_DIR
    if not os.path.isdir(data_dir):
        print(f"Chưa có dữ liệu nào trong {data_dir}. Hãy chạy: python main.py generate-data")
        return
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))
    if not files:
        print(f"Thư mục {data_dir} rỗng. Hãy chạy: python main.py generate-data")
        return
    import pandas as pd
    print(f"Dữ liệu hiện có trong {data_dir}:\n")
    for f in files:
        path = os.path.join(data_dir, f)
        try:
            n_rows = sum(1 for _ in open(path)) - 1
        except Exception:
            n_rows = "?"
        size_kb = os.path.getsize(path) / 1024
        print(f"  {f:<45} {n_rows:>6} dòng   {size_kb:>7.1f} KB")


# =============================================================================
# Subcommand: inspect-data
# =============================================================================
def cmd_inspect_data(args):
    import pandas as pd
    data_dir = args.out_dir or DEFAULT_DATA_DIR
    path = os.path.join(data_dir, args.name)
    if not os.path.isfile(path):
        print(f"[LỖI] Không tìm thấy file: {path}")
        print("Chạy 'python main.py list-data' để xem các file hiện có, "
              "hoặc 'python main.py generate-data' để sinh dữ liệu trước.")
        sys.exit(1)
    df = pd.read_csv(path)
    print(f"=== {args.name} ===")
    print(f"Kích thước: {df.shape[0]} dòng x {df.shape[1]} cột\n")
    print("Các cột:", list(df.columns), "\n")
    print("5 dòng đầu:")
    print(df.head(5).to_string(index=False))
    numeric_cols = df.select_dtypes(include="number").columns
    if len(numeric_cols) > 0:
        print("\nThống kê mô tả (cột số):")
        print(df[numeric_cols].describe().T[["mean", "std", "min", "max"]].to_string())
    if args.group_by and args.group_by in df.columns and len(numeric_cols) > 0:
        print(f"\nTrung bình theo nhóm '{args.group_by}':")
        print(df.groupby(args.group_by)[list(numeric_cols)].mean().to_string())


# =============================================================================
# Subcommand: all  (pipeline đầy đủ: generate-data -> run-experiments -> test)
# =============================================================================
def cmd_all(args):
    print("=" * 70)
    print("BƯỚC 1/3 — Sinh dữ liệu tổng hợp (generate-data)")
    print("=" * 70)
    cmd_generate_data(args)

    print("\n" + "=" * 70)
    print("BƯỚC 2/3 — Chạy toàn bộ thực nghiệm (run-experiments)")
    print("=" * 70)
    cmd_run_experiments(args)

    if not args.skip_tests:
        print("\n" + "=" * 70)
        print("BƯỚC 3/3 — Chạy bộ kiểm thử (pytest)")
        print("=" * 70)
        import pytest
        exit_code = pytest.main([os.path.join(PROJECT_ROOT, "tests"), "-q"])
        if exit_code != 0:
            print("\n⚠ Một số test thất bại — xem log phía trên.")
            sys.exit(exit_code)
    print("\n✔ Pipeline hoàn tất: dữ liệu, thực nghiệm và test đều đã chạy xong.")


# =============================================================================
# Subcommand: info
# =============================================================================
def cmd_info(args):
    from datasets.generate_datasets import ALL_DATASETS
    from experiments.run_all import ALL_EXPERIMENTS
    print(__doc__)
    print("Các dataset có thể sinh (--only cho generate-data):", ", ".join(ALL_DATASETS))
    print("Các thực nghiệm có thể chạy (--only cho run-experiments):", ", ".join(ALL_EXPERIMENTS))
    print("\nThư mục dữ liệu mặc định:  ", DEFAULT_DATA_DIR)
    print("Thư mục hình ảnh mặc định: ", DEFAULT_FIG_DIR)
    print("Thư mục kết quả mặc định: ", DEFAULT_RES_DIR)


# =============================================================================
# Subcommands: Q1 pipeline (validate-tools, gates, preregister)
# =============================================================================
def cmd_validate_tools(args):
    from experiments.validate_tools import main as validate_main
    argv = (["--g3"] if args.g3 else []) + (["--force-gate"] if args.force_gate else [])
    sys.exit(validate_main(argv))


def cmd_eeg(args):
    from experiments.run_pipeline import main as pipeline_main
    argv = [args.step] + (["--max-subjects", str(args.max_subjects)] if args.max_subjects else [])         + (["--force-gate"] if args.force_gate else [])
    sys.exit(pipeline_main(argv))


def cmd_gates(args):
    from eeg import gates
    for g, desc in gates.GATES.items():
        st = gates.status(g)
        mark = "—" if st is None else ("PASS" if st["passed"] else "FAIL")
        when = "" if st is None else f"  ({st['time_utc']})"
        print(f"{g}  {mark:4s}  {desc}{when}")
    for label, pred, lock, cmd in (("Đăng ký trước (EEG v1.0)", gates.PREDICTIONS, gates.LOCK, "python main.py preregister"),
                                   ("Đăng ký trước (ds001787)", gates.PREDICTIONS_REALDATA, gates.LOCK_REALDATA,
                                    "python main.py realdata preregister --yes"),
                                   ("Đăng ký trước (OSF 3uszv)", gates.PREDICTIONS_OSF, gates.LOCK_OSF,
                                    "python main.py osf3uszv preregister --yes"),
                                   ("Đăng ký trước (ds007216)", gates.PREDICTIONS_DS007216, gates.LOCK_DS007216,
                                    "python main.py ds007216 preregister --yes"),
                                   ("Đăng ký trước (L-FAME)", gates.PREDICTIONS_LFAME, gates.LOCK_LFAME,
                                    "python main.py lfame preregister --yes"),
                                   ("Đăng ký trước (Sleep-EDF)", gates.PREDICTIONS_SLEEPEDF, gates.LOCK_SLEEPEDF,
                                    "python main.py sleepedf preregister --yes")):
        if os.path.isfile(lock):
            info = gates.read_lock(lock)
            try:
                gates.require_preregistration(pred, lock)
                ok = "hợp lệ"
            except gates.GateError as e:
                ok = f"KHÔNG hợp lệ: {e}"
            print(f"\n{label}: khoá lúc {info['locked_utc']}, sha256 {info['sha256'][:12]}…, {ok}")
        elif os.path.isfile(pred):
            print(f"\n{label}: chưa khoá ({cmd})")


def cmd_preregister(args):
    from eeg import gates
    if not args.yes:
        print("Khoá predictions.md là không đảo ngược: mọi sửa đổi sau đó phải báo cáo là 'deviation'.\n"
              "Chỉ khoá sau khi qua cổng G1 và đã chốt eeg/config.yaml. Chạy lại với --yes để khoá.")
        sys.exit(1)
    try:
        gates.require("G1", force=args.force_gate)
    except gates.GateError as e:
        print(f"[DỪNG] {e}")
        sys.exit(1)
    info = gates.lock_predictions()
    print(f"Đã khoá {info['file']}\n  sha256: {info['sha256']}\n  lúc:    {info['locked_utc']}")


# =============================================================================
# Subcommand: model  (Q1_pipeline_model.md — 5 gói kết quả, cổng M0–M2)
# =============================================================================
def cmd_model(args):
    import importlib
    steps = ["theory", "identifiability", "design", "control", "sensitivity", "figures"]
    chosen = steps if args.step == "all" else [args.step]
    out_dir = args.out_dir or os.path.join(DEFAULT_RES_DIR, "model")
    for step in chosen:
        if step == "figures":
            from experiments.run_model_paper import run as figures_run
            print("=" * 70 + "\nmodel.figures\n" + "=" * 70, flush=True)
            figures_run(seed=args.seed, profiles=args.profiles)
            continue
        print("=" * 70 + f"\nmodel.{step}\n" + "=" * 70, flush=True)
        mod = importlib.import_module(f"model.{step}")
        kw = {"seed": args.seed, "output_dir": out_dir}
        if step in ("design", "control", "sensitivity"):
            kw["fast"] = args.fast
        if step == "design":
            kw.update(n_reps=args.n_reps, n_starts=args.n_starts)
        if step == "sensitivity":
            kw.update(n_base=args.n_base, from_saved=args.from_saved)
        if step == "control":
            kw["mle_csv"] = os.path.join(out_dir, "design_grid_mle.csv")
        if step == "hardware":
            kw["fast"] = args.fast
        mod.run(**kw)
    print(f"\n✔ Kết quả trong {out_dir}; trạng thái cổng: python main.py gates")


# =============================================================================
# Subcommand: realdata  (Q1_pipeline.md v2.0 — ds001787, gates E0–E3)
# =============================================================================
def cmd_realdata(args):
    from eeg import gates
    step = args.step
    out_dir = args.out_dir
    if step == "ratings":                                   # E0
        from eeg import fetch
        from eeg.loaders import ds001787 as DS
        fetch.fetch_code()
        _, summary = DS.decode_all()
        DS.gate_E0(summary)
    elif step == "design-crb":                              # E1
        from model import realdata
        realdata.design_crb(output_dir=out_dir)
    elif step == "preregister":
        if not args.yes:
            print("Khoá predictions_realdata.md là không đảo ngược. Chạy lại với --yes để khoá.")
            sys.exit(1)
        try:
            gates.require("E1", force=args.force_gate)
        except gates.GateError as e:
            print(f"[DỪNG] {e}")
            sys.exit(1)
        info = gates.lock_predictions(gates.PREDICTIONS_REALDATA, gates.LOCK_REALDATA)
        print(f"Đã khoá {info['file']}\n  sha256: {info['sha256']}\n  lúc:    {info['locked_utc']}")
    elif step == "fetch":
        from eeg import fetch
        fetch.fetch(args.subjects, dry_run=args.dry_run, force_gate=args.force_gate)
    elif step == "preprocess":
        from eeg import realdata_features
        realdata_features.run(args.subjects, seed=args.seed, n_jobs=args.n_jobs, do_ica=not args.no_ica)
    elif step == "paper":
        from experiments.run_realdata import run as paper_run
        paper_run(seed=args.seed, n_ppc=20 if args.fast else 200)
    elif step in ("fit", "groups", "boot", "check"):
        from model import realdata
        kw = {"seed": args.seed, "fast": args.fast, "output_dir": out_dir, "force": args.force_gate}
        if step == "fit":
            kw["n_starts"] = args.n_starts
        if step == "boot":
            kw["n_boot"] = args.n_boot
        realdata.run(step, **kw)
    print("\n✔ Trạng thái cổng: python main.py gates")


# =============================================================================
# Subcommand: osf3uszv  (second dataset: Rodriguez-Larios et al. 2021, OSF, CC0)
# =============================================================================
def cmd_osf3uszv(args):
    from eeg import gates
    step, out_dir = args.step, args.out_dir
    if step == "fetch":
        from eeg import fetch_osf
        fetch_osf.fetch(tuple(args.groups), tuple(args.conditions), dry_run=args.dry_run)
        return
    if step == "ratings":                                   # F0: Events column only, no EEG sample read
        from eeg.loaders import osf3uszv as DS
        _, summary = DS.decode_all()
        DS.gate_F0(summary)
    elif step == "design-crb":                              # F1
        from model import osf_pipeline
        osf_pipeline.design_crb(output_dir=out_dir)
    elif step == "preregister":
        if not args.yes:
            print("Khoá predictions_osf3uszv.md là không đảo ngược. Chạy lại với --yes để khoá.")
            sys.exit(1)
        try:
            gates.require("F1", force=args.force_gate)
        except gates.GateError as e:
            print(f"[DỪNG] {e}")
            sys.exit(1)
        info = gates.lock_predictions(gates.PREDICTIONS_OSF, gates.LOCK_OSF)
        print(f"Đã khoá {info['file']}\n  sha256: {info['sha256']}\n  lúc:    {info['locked_utc']}")
    elif step == "preprocess":
        from eeg import osf_features
        osf_features.run(args.subjects, seed=args.seed, n_jobs=args.n_jobs, do_ica=not args.no_ica)
    elif step == "paper":
        from experiments.run_realdata import run as paper_run
        paper_run(out_dir, n_ppc=20 if args.fast else 200, seed=args.seed, dataset="osf3uszv")
    elif step == "compare":
        from experiments.compare_realdata import run as compare_run
        compare_run(out_dir or os.path.join(PROJECT_ROOT, "outputs", "paper", "comparison"), joint=args.joint, seed=args.seed)
    elif step in ("fit", "groups", "boot", "check"):
        from model import osf_pipeline
        kw = {"seed": args.seed, "fast": args.fast, "output_dir": out_dir, "force": args.force_gate}
        if step == "fit":
            kw["n_starts"] = args.n_starts
        if step == "boot":
            kw["n_boot"] = args.n_boot
        osf_pipeline.run(step, **kw)
    print("\n✔ Trạng thái cổng: python main.py gates")


def _preregister(args, gate: str, pred: str, lock: str) -> None:
    from eeg import gates
    if not args.yes:
        print(f"Khoá {os.path.basename(pred)} là không đảo ngược. Chạy lại với --yes để khoá.")
        sys.exit(1)
    try:
        gates.require(gate, force=args.force_gate)
    except gates.GateError as e:
        print(f"[DỪNG] {e}")
        sys.exit(1)
    info = gates.lock_predictions(pred, lock)
    print(f"Đã khoá {info['file']}\n  sha256: {info['sha256']}\n  lúc:    {info['locked_utc']}")


# =============================================================================
# Subcommand: ds007216  (third dataset: Kucyi lab EEG-fMRI with experience sampling, CC0)
# =============================================================================
def cmd_ds007216(args):
    from eeg import gates
    from eeg.loaders import ds007216 as DS
    step, out_dir = args.step, args.out_dir
    if step == "fetch":
        DS.fetch(args.kind, args.subjects, dry_run=args.dry_run, force_gate=args.force_gate)
        return
    if step == "ratings":                                   # D0: func events + EEG markers, no EEG sample
        _, summary = DS.decode_all()
        DS.gate_D0(summary)
    elif step == "design-crb":                              # D1
        from model import ds007216_pipeline as P
        P.design_crb(output_dir=out_dir)
    elif step == "preregister":
        _preregister(args, "D1", gates.PREDICTIONS_DS007216, gates.LOCK_DS007216)
    elif step == "preprocess":
        from eeg import ds007216_features
        ds007216_features.run(args.subjects, seed=args.seed, n_jobs=args.n_jobs, do_ica=not args.no_ica)
    elif step in ("fit", "groups", "boot", "check"):
        from model import ds007216_pipeline as P
        kw = {"seed": args.seed, "fast": args.fast, "output_dir": out_dir, "force": args.force_gate}
        if step == "fit":
            kw["n_starts"] = args.n_starts
        if step == "boot":
            kw["n_boot"] = args.n_boot
        P.run(step, **kw)
    elif step == "paper":                                   # figures, tables, summary.json (after D3)
        from experiments.run_realdata import run as paper_run
        paper_run(out_dir, n_ppc=20 if args.fast else 200, seed=args.seed, dataset="ds007216")
    print("\n✔ Trạng thái cổng: python main.py gates")


# =============================================================================
# Subcommand: lfame  (fourth dataset: L-FAME, EEG part of M1 only)
# =============================================================================
def cmd_lfame(args):
    from eeg import gates
    from eeg.loaders import lfame as DS
    step, out_dir = args.step, args.out_dir
    if step == "fetch":
        DS.fetch(args.kind, args.subjects, dry_run=args.dry_run, force_gate=args.force_gate)
        return
    if step == "blocks":                                    # L0: block markers in the .vmrk, no EEG sample
        DS.gate_L0(DS.check_blocks())
    elif step == "design-crb":                              # L1
        from model import lfame_pipeline as P
        P.design_crb(output_dir=out_dir)
    elif step == "preregister":
        _preregister(args, "L1", gates.PREDICTIONS_LFAME, gates.LOCK_LFAME)
    elif step == "preprocess":
        from eeg import lfame_features
        lfame_features.run(args.subjects, seed=args.seed, n_jobs=args.n_jobs, do_ica=not args.no_ica)
    elif step in ("fit", "boot"):
        from model import lfame_pipeline as P
        kw = {"seed": args.seed, "fast": args.fast, "output_dir": out_dir, "force": args.force_gate}
        if step == "fit":
            kw["n_starts"] = args.n_starts
        if step == "boot":
            kw["n_boot"] = args.n_boot
        P.run(step, **kw)
    print("\n✔ Trạng thái cổng: python main.py gates")


# =============================================================================
# Subcommand: sleepedf  (fifth dataset: ordering of the integration proxy across sleep stages)
# =============================================================================
def cmd_sleepedf(args):
    from eeg import gates
    from eeg.loaders import sleepedf as DS
    step, out_dir = args.step, args.out_dir
    if step == "fetch":
        DS.fetch(args.kind, dry_run=args.dry_run, force_gate=args.force_gate)
        return
    if step == "hypnograms":                                # S0 + S1: hypnograms only
        DS.gate_S0_S1(DS.decode_all())
    elif step == "preregister":
        _preregister(args, "S1", gates.PREDICTIONS_SLEEPEDF, gates.LOCK_SLEEPEDF)
    elif step == "preprocess":
        from eeg import sleepedf_features
        sleepedf_features.run(seed=args.seed, n_jobs=args.n_jobs)
    elif step == "analyze":
        from model import sleepedf_analysis
        sleepedf_analysis.run(output_dir=out_dir)
    print("\n✔ Trạng thái cổng: python main.py gates")


# =============================================================================
# Subcommand: dashboard
# =============================================================================
def cmd_dashboard(args):
    import subprocess
    app = os.path.join(PROJECT_ROOT, "dashboard", "app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", app, "--server.port", str(args.port),
           "--server.headless", "true" if args.headless else "false"]
    print("Khởi động dashboard:", " ".join(cmd))
    try:
        sys.exit(subprocess.call(cmd, cwd=os.path.join(PROJECT_ROOT, "dashboard")))
    except KeyboardInterrupt:
        pass


# =============================================================================
# Argument parser
# =============================================================================
def build_parser():
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="BQI Project — CLI điều phối sinh dữ liệu / chạy thực nghiệm / kiểm thử.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- generate-data ---
    p_gen = sub.add_parser("generate-data", help="Sinh các dataset tổng hợp (CSV) cho các thuật toán.")
    p_gen.add_argument("--seed", type=int, default=42, help="Seed ngẫu nhiên toàn cục (mặc định: 42)")
    p_gen.add_argument("--only", type=str, default=None,
                        help="Danh sách dataset cách nhau bởi dấu phẩy, vd: pci,ode,meta,kuramoto,quantum,reference_tables")
    p_gen.add_argument("--out-dir", type=str, default=None, help="Thư mục ghi CSV (mặc định: datasets/generated)")
    p_gen.add_argument("--n-subjects-per-state", type=int, default=40, help="PCI: số subject / trạng thái ý thức")
    p_gen.add_argument("--n-ode-subjects", type=int, default=500, help="ODE: số subject tổng hợp")
    p_gen.add_argument("--n-bootstrap", type=int, default=5000, help="Meta-analysis: số lần bootstrap resample")
    p_gen.add_argument("--n-kuramoto-trials", type=int, default=15, help="Kuramoto: số trial / (trạng thái x băng tần)")
    p_gen.add_argument("--n-quantum-trials", type=int, default=10, help="Quantum: số trial / (dim x gamma)")
    p_gen.add_argument("--quiet", action="store_true", help="Tắt log chi tiết")
    p_gen.set_defaults(func=cmd_generate_data)

    # --- run-experiments ---
    p_run = sub.add_parser("run-experiments", help="Chạy toàn bộ (hoặc một phần) thuật toán, lưu hình + summary.json.")
    p_run.add_argument("--seed", type=int, default=42, help="Seed ngẫu nhiên toàn cục (mặc định: 42)")
    p_run.add_argument("--only", type=str, default=None,
                        help="Danh sách thực nghiệm cách nhau bởi dấu phẩy, vd: bpc,bqi,com,phi,pci,ode,meta,hopfield,spectral,quantum")
    p_run.add_argument("--fig-dir", type=str, default=None, help="Thư mục lưu hình (mặc định: outputs/figures)")
    p_run.add_argument("--res-dir", type=str, default=None, help="Thư mục lưu summary.json (mặc định: outputs/results)")
    p_run.add_argument("--no-figures", action="store_true", help="Không lưu hình PNG, chỉ ghi summary.json")
    p_run.add_argument("--print-summary", action="store_true", help="In summary.json ra màn hình sau khi chạy")
    p_run.add_argument("--quiet", action="store_true", help="Tắt log chi tiết")
    p_run.set_defaults(func=cmd_run_experiments)

    # --- test ---
    p_test = sub.add_parser("test", help="Chạy bộ kiểm thử pytest.")
    p_test.add_argument("--path", type=str, default=None, help="Đường dẫn file/thư mục test cụ thể (mặc định: tests/)")
    p_test.add_argument("-k", "--keyword", type=str, default=None, help="Lọc test theo từ khoá (pytest -k)")
    p_test.add_argument("-m", "--markers", type=str, default=None, help="Lọc test theo marker (pytest -m)")
    p_test.add_argument("-x", "--stop-on-fail", action="store_true", help="Dừng ngay khi có test đầu tiên fail")
    p_test.add_argument("-v", "--verbose-pytest", action="store_true", help="In chi tiết từng test (pytest -v)")
    p_test.set_defaults(func=cmd_test)

    # --- list-data ---
    p_list = sub.add_parser("list-data", help="Liệt kê các dataset CSV đã sinh ra.")
    p_list.add_argument("--out-dir", type=str, default=None, help="Thư mục dữ liệu (mặc định: datasets/generated)")
    p_list.set_defaults(func=cmd_list_data)

    # --- inspect-data ---
    p_inspect = sub.add_parser("inspect-data", help="Xem nhanh nội dung + thống kê mô tả của một dataset CSV.")
    p_inspect.add_argument("--name", type=str, required=True, help="Tên file CSV, vd: pci_synthetic_subjects.csv")
    p_inspect.add_argument("--out-dir", type=str, default=None, help="Thư mục dữ liệu (mặc định: datasets/generated)")
    p_inspect.add_argument("--group-by", type=str, default=None, help="Tên cột để nhóm khi tính trung bình, vd: state")
    p_inspect.set_defaults(func=cmd_inspect_data)

    # --- all ---
    p_all = sub.add_parser("all", help="Chạy toàn bộ pipeline: generate-data -> run-experiments -> test.")
    p_all.add_argument("--seed", type=int, default=42, help="Seed ngẫu nhiên toàn cục (mặc định: 42)")
    p_all.add_argument("--only", type=str, default=None,
                        help="(Áp dụng cho cả generate-data và run-experiments nếu tên trùng khớp)")
    p_all.add_argument("--out-dir", type=str, default=None, help="Thư mục ghi CSV")
    p_all.add_argument("--fig-dir", type=str, default=None, help="Thư mục lưu hình")
    p_all.add_argument("--res-dir", type=str, default=None, help="Thư mục lưu summary.json")
    p_all.add_argument("--n-subjects-per-state", type=int, default=40)
    p_all.add_argument("--n-ode-subjects", type=int, default=500)
    p_all.add_argument("--n-bootstrap", type=int, default=5000)
    p_all.add_argument("--n-kuramoto-trials", type=int, default=15)
    p_all.add_argument("--n-quantum-trials", type=int, default=10)
    p_all.add_argument("--no-figures", action="store_true")
    p_all.add_argument("--print-summary", action="store_true")
    p_all.add_argument("--skip-tests", action="store_true", help="Bỏ qua bước chạy test")
    p_all.add_argument("--quiet", action="store_true")
    p_all.set_defaults(func=cmd_all)

    # --- info ---
    p_info = sub.add_parser("info", help="Hiển thị hướng dẫn sử dụng và các lựa chọn hiện có.")
    p_info.set_defaults(func=cmd_info)

    # --- Q1 pipeline ---
    p_val = sub.add_parser("validate-tools", help="Kiểm định công cụ trên dữ liệu tổng hợp (cổng G0, tuỳ chọn G3).")
    p_val.add_argument("--g3", action="store_true", help="Chạy thêm phục hồi tham số mô hình 7.2 (cổng G3, chậm)")
    p_val.add_argument("--force-gate", action="store_true", help="Bỏ qua cổng chưa pass (bị ghi log)")
    p_val.set_defaults(func=cmd_validate_tools)

    p_eeg = sub.add_parser("eeg", help="Các bước pipeline EEG: chennu | anphy | g1 | axis | status.")
    p_eeg.add_argument("step", choices=["chennu", "anphy", "g1", "axis", "status"])
    p_eeg.add_argument("--max-subjects", type=int, default=None)
    p_eeg.add_argument("--force-gate", action="store_true")
    p_eeg.set_defaults(func=cmd_eeg)

    p_gates = sub.add_parser("gates", help="Trạng thái các cổng G0–G3 và khoá đăng ký trước.")
    p_gates.set_defaults(func=cmd_gates)

    p_pre = sub.add_parser("preregister", help="Khoá preregistration/predictions.md (SHA-256 + thời điểm).")
    p_pre.add_argument("--yes", action="store_true", help="Xác nhận khoá")
    p_pre.add_argument("--force-gate", action="store_true", help="Khoá dù G1 chưa pass (bị ghi log)")
    p_pre.set_defaults(func=cmd_preregister)

    # --- dashboard ---
    p_model = sub.add_parser("model", help="Bài mô hình (Q1_pipeline_model.md): theory | identifiability | "
                                           "design | control | sensitivity | all.")
    p_model.add_argument("step", choices=["theory", "identifiability", "design", "control", "sensitivity",
                                          "figures", "hardware", "all"],
                         help="hardware: mạch neural dấu chấm tĩnh (Kalman + LQG) + sinh VHDL, không thuộc 'all'")
    p_model.add_argument("--profiles", action="store_true", help="figures: tính thêm profile likelihood (chậm)")
    p_model.add_argument("--from-saved", action="store_true",
                         help="sensitivity: tinh lai chi so tu sobol_evaluations.csv da luu (vai giay, khong mo phong)")
    p_model.add_argument("--n-base", type=int, default=None,
                         help="sensitivity: số mẫu gốc Saltelli (mặc định 64; bài: >= 256)")
    p_model.add_argument("--n-reps", type=int, default=None, help="design: số lần phục hồi mỗi ô (mặc định 5)")
    p_model.add_argument("--n-starts", type=int, default=2,
                         help="design: số điểm xuất phát L-BFGS-B mỗi fit (mặc định 2; 4–6 nếu M1 fail ở N nhỏ)")
    p_model.add_argument("--seed", type=int, default=42)
    p_model.add_argument("--fast", action="store_true", help="Ít lần lặp (thử nhanh, không dùng cho bài)")
    p_model.add_argument("--out-dir", type=str, default=None, help="Mặc định: outputs/results/model")
    p_model.set_defaults(func=cmd_model)

    p_rd = sub.add_parser("realdata", help="Dữ liệu thật ds001787 (Q1_pipeline.md v2.0): ratings | design-crb | "
                                           "preregister | fetch | preprocess | fit | groups | boot | check | paper.")
    p_rd.add_argument("step", choices=["ratings", "design-crb", "preregister", "fetch", "preprocess", "fit", "groups",
                                       "boot", "check", "paper"])
    p_rd.add_argument("--subjects", nargs="*", default=None, help="fetch/preprocess: ví dụ sub-001 sub-002 (mặc định tất cả)")
    p_rd.add_argument("--dry-run", action="store_true", help="fetch: chỉ liệt kê file và dung lượng")
    p_rd.add_argument("--yes", action="store_true", help="preregister: xác nhận khoá")
    p_rd.add_argument("--force-gate", action="store_true")
    p_rd.add_argument("--seed", type=int, default=42)
    p_rd.add_argument("--fast", action="store_true")
    p_rd.add_argument("--n-starts", type=int, default=None, help="fit: số điểm xuất phát (mặc định 6)")
    p_rd.add_argument("--n-boot", type=int, default=None, help="boot: số lần bootstrap (mặc định 200)")
    p_rd.add_argument("--n-jobs", type=int, default=None)
    p_rd.add_argument("--no-ica", action="store_true", help="preprocess: bỏ ICA (thử nhanh)")
    p_rd.add_argument("--out-dir", type=str, default=None, help="Mặc định: outputs/results/realdata")
    p_rd.set_defaults(func=cmd_realdata)

    p_osf = sub.add_parser("osf3uszv", help="Bộ dữ liệu thứ hai, OSF 3uszv (Rodriguez-Larios 2021), cổng F0–F3: "
                                            "fetch | ratings | design-crb | preregister | preprocess | fit | groups | boot | check.")
    p_osf.add_argument("step", choices=["fetch", "ratings", "design-crb", "preregister", "preprocess", "fit", "groups",
                                        "boot", "check", "paper", "compare"])
    p_osf.add_argument("--joint", action="store_true", help="compare: thêm fit chung hai bộ, k_inh riêng từng bộ (chậm)")
    p_osf.add_argument("--groups", nargs="+", choices=["m", "c"], default=["m", "c"],
                       help="fetch: m = người thiền lâu năm, c = người mới (mặc định cả hai)")
    p_osf.add_argument("--conditions", nargs="+", choices=["task", "med", "rest"], default=["task"],
                       help="fetch: task = thiền có câu hỏi (mặc định, 12,1 GB); med, rest = thêm 3,2 GB, tải sau task")
    p_osf.add_argument("--dry-run", action="store_true", help="fetch: chỉ liệt kê file và dung lượng")
    p_osf.add_argument("--subjects", nargs="*", default=None, help="preprocess: ví dụ m_2 c_n1 (mặc định tất cả)")
    p_osf.add_argument("--yes", action="store_true", help="preregister: xác nhận khoá")
    p_osf.add_argument("--force-gate", action="store_true")
    p_osf.add_argument("--seed", type=int, default=42)
    p_osf.add_argument("--fast", action="store_true")
    p_osf.add_argument("--n-starts", type=int, default=None, help="fit: số điểm xuất phát (mặc định 6)")
    p_osf.add_argument("--n-boot", type=int, default=None, help="boot: số lần bootstrap (mặc định 200)")
    p_osf.add_argument("--n-jobs", type=int, default=None)
    p_osf.add_argument("--no-ica", action="store_true", help="preprocess: bỏ ICA (thử nhanh)")
    p_osf.add_argument("--out-dir", type=str, default=None, help="Mặc định: outputs/results/osf3uszv")
    p_osf.set_defaults(func=cmd_osf3uszv)

    def _add_common(pp, results: str):
        pp.add_argument("--kind", choices=["meta", "eeg"], default="meta",
                        help="fetch: meta = events/sidecar/hypnogram (truoc khi khoa), eeg = mau EEG (sau khi khoa)")
        pp.add_argument("--dry-run", action="store_true", help="fetch: chi liet ke file va dung luong")
        pp.add_argument("--subjects", nargs="*", default=None)
        pp.add_argument("--yes", action="store_true", help="preregister: xac nhan khoa")
        pp.add_argument("--force-gate", action="store_true")
        pp.add_argument("--seed", type=int, default=42)
        pp.add_argument("--fast", action="store_true")
        pp.add_argument("--n-starts", type=int, default=None)
        pp.add_argument("--n-boot", type=int, default=None)
        pp.add_argument("--n-jobs", type=int, default=None)
        pp.add_argument("--no-ica", action="store_true", help="preprocess: bo ICA (thu nhanh)")
        pp.add_argument("--out-dir", type=str, default=None, help=f"Mac dinh: {results}")

    p_k = sub.add_parser("ds007216", help="Bo thu ba ds007216 (Kucyi, EEG-fMRI + experience sampling), cong D0-D3: "
                                          "fetch | ratings | design-crb | preregister | preprocess | fit | groups | boot | check | paper.")
    p_k.add_argument("step", choices=["fetch", "ratings", "design-crb", "preregister", "preprocess", "fit", "groups",
                                      "boot", "check", "paper"])
    _add_common(p_k, "outputs/results/ds007216")
    p_k.set_defaults(func=cmd_ds007216)

    p_l = sub.add_parser("lfame", help="Bo thu tu L-FAME (thien tap trung, truoc/sau 6 tuan), phan EEG cua M1, cong L0-L2: "
                                       "fetch | blocks | design-crb | preregister | preprocess | fit | boot.")
    p_l.add_argument("step", choices=["fetch", "blocks", "design-crb", "preregister", "preprocess", "fit", "boot"])
    _add_common(p_l, "outputs/results/lfame")
    p_l.set_defaults(func=cmd_lfame)

    p_s = sub.add_parser("sleepedf", help="Bo thu nam Sleep-EDF Expanded: thu tu LZc W > R > N3 (Bang 4 BQI), cong S0-S1: "
                                          "fetch | hypnograms | preregister | preprocess | analyze.")
    p_s.add_argument("step", choices=["fetch", "hypnograms", "preregister", "preprocess", "analyze"])
    _add_common(p_s, "outputs/results/sleepedf")
    p_s.set_defaults(func=cmd_sleepedf)

    p_dash = sub.add_parser("dashboard", help="Mở dashboard Streamlit (cần: pip install streamlit plotly).")
    p_dash.add_argument("--port", type=int, default=8501, help="Cổng HTTP (mặc định: 8501)")
    p_dash.add_argument("--headless", action="store_true", help="Không tự mở trình duyệt")
    p_dash.set_defaults(func=cmd_dashboard)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
