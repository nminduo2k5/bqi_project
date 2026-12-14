# BQI — Python Implementation of "The Brain as a Query Interface"

This project is a runnable Python implementation of the algorithms,
mathematical models, and quantitative results described in the paper
**"The Brain as a Query Interface"** (Vu, Phenikaa University), covering:

- Bayesian Predictive Coding (Sec. 3.1) and the BQI Convergence Theorem
- Attention-based SNIS search (Sec. 3.3, Definition 3.4)
- **Algorithm 1** — BQI three-phase belief update (Sec. 4.5)
- **Algorithm 2** — COM: Consciousness Optimisation Model (Sec. 8.2)
- Integrated Information Theory / Φ computation (Sec. 5.1)
- Perturbational Complexity Index via Lempel-Ziv complexity (Sec. 5.2)
- DMN / Φ / Quality-of-Consciousness ODE system (Sec. 7.2)
- Random-effects meta-analysis of 16 meditation/DMN studies (Sec. 7.3)
- Classic vs. modern (dense) Hopfield network capacity (Sec. 9.2)
- Graph-theoretic brain network model + Kuramoto synchrony (Sec. 4.4, 9.4)
- Open quantum system entropy dynamics / Orch-OR collapse time (Sec. 6)

Every module is a literal translation of the paper's equations/pseudocode
into runnable code, together with **new synthetic datasets** (not copied
from the paper) generated from first principles so the algorithms can be
exercised and tested end-to-end.

> **Note on scope.** The source paper is a theoretical/speculative synthesis
> across neuroscience, IIT, quantum theory, and deep learning. Several of its
> published tables are themselves illustrative meta-analytic summaries rather
> than primary datasets. This project reproduces the *algorithms* faithfully
> and generates *independent* synthetic data whose qualitative behaviour
> (state orderings, direction of effects, convergence guarantees) matches the
> paper's claims — it is not a claim that the numeric magnitudes are
> empirically validated.

---

## 🎯 Research pipeline (read this first)

The repository has **two parts**. The reproduction of the BQI paper (sections further below) only illustrates the algorithms.
The **new research** lives in `model/` (paper 1, a modelling paper) and in the real-data pipelines (paper 2, IEEE Access). It
**uses none of the numerical tables of the original paper**: every result is either an *in silico* experiment generated from
the model, seeded and reproducible, or a preregistered analysis of open EEG data.

### Reading guide (updated 14 Dec 2026)

| What | Where |
|---|---|
| Paper 1, full manuscript (PDF) | [`template_latex/paper_reference.pdf`](template_latex/paper_reference.pdf) (English, 50 pages) · [`template_latex/paper_reference_vi.pdf`](template_latex/paper_reference_vi.pdf) (Vietnamese, 49 pages) |
| One-page summary: the model (Secs. 2–4.6), in Vietnamese | [`outputs/paper/model/TOM_TAT_GUI_THAY.md`](outputs/paper/model/TOM_TAT_GUI_THAY.md) |
| One-page summary: real data ds001787 (Sec. 4.7), in Vietnamese | [`outputs/paper/realdata_ds001787/TOM_TAT_GUI_THAY.md`](outputs/paper/realdata_ds001787/TOM_TAT_GUI_THAY.md) |
| One-page summary: second dataset OSF 3uszv (Sec. 4.8) and the proposal to split the paper, in Vietnamese | [`outputs/paper/osf3uszv/TOM_TAT_GUI_THAY.md`](outputs/paper/osf3uszv/TOM_TAT_GUI_THAY.md) |
| **Paper 2** (IEEE Access draft, 19 pages): preregistered test on three EEG datasets | [`ACCESS_latex_template_20260513/access.pdf`](ACCESS_latex_template_20260513/access.pdf) (English, source `access.tex`) · [`access_vi.pdf`](ACCESS_latex_template_20260513/access_vi.pdf) (Vietnamese, source `access_vi.tex`) |

Status: simulation (gates M0–M2), ds001787 (E0–E3), OSF 3uszv (F0–F3) and ds007216 (D0–D3) are complete and written up; 131 tests pass. Two further datasets (L-FAME, Sleep-EDF; 30 Nov 2026): code and tests done, pre-lock gates PASS, EEG not downloaded, awaiting approval of their preregistrations. Not done yet: a preprint of the original model (a DOI is needed for citation), FPGA synthesis.

### Questions

The BQI paper proposes a DMN–Φ–QoC ODE system (eqs. 52–54) for the dynamics of meditation. The pipeline asks three questions that can be checked by mathematics and simulation:

| # | Question | Result package | Gate |
|---|---|---|---|
| 1 | Is the model **consistent**? | `theory`: propositions P1–P5; the original model has QoC\* ≡ 0, the proposed M1 has a non-zero steady level | **M0** |
| 2 | Can the parameters be **measured** with a common experience-sampling design? | `identifiability` (Rothenberg on the exact Fisher information) + `design` (CRB map, MLE recovery) | **M1** |
| 3 | What can **closed-loop control** (neurofeedback) achieve when the parameters are only approximately known? | `control` (LQG vs bang-bang, robustness) | **M2** |
| + | Do the conclusions hold over a wide parameter range? | `sensitivity` (Sobol, QMC, bootstrap) | — |

### Status (9 Oct 2026): the simulation part is complete

```
python main.py gates
M0  PASS   Propositions P1–P5: the original model M0 has a mathematical error, M1 is consistent
M1  PASS   CRB matches the MLE recovery error in 24/24 cells (median RMSE/CRB = 0.98)
M2  PASS   LQG beats bang-bang and no control; steady-state cost matches the closed form (3 %)
```
100 tests passed at that date (`python -m pytest tests -q`; with `mne` installed the 2 EEG tests are no longer skipped).

### Where the results are

| What | Where |
|---|---|
| **One-page summary for readers** (Vietnamese) | [`outputs/paper/model/TOM_TAT_GUI_THAY.md`](outputs/paper/model/TOM_TAT_GUI_THAY.md) |
| **8 figures + 3 tables of paper 1** (PNG 300 dpi + PDF, CSV + LaTeX) | [`outputs/paper/model/`](outputs/paper/model/) — `fig1`…`fig8`, `table1`…`table3`, `manifest.json` |
| Raw numbers of each package (JSON/CSV) + configuration snapshot | [`outputs/results/model/`](outputs/results/model/) — `config_snapshot.json` records every setting used |
| Gate results (timestamp + numerical details) | [`outputs/gates/M0.json`](outputs/gates/), `M1.json`, `M2.json` |
| Full pipeline: methods, settings, gates, paper outline | [`Q1_pipeline_model.md`](Q1_pipeline_model.md) |
| Every setting of every experiment (single source) | [`model/config.py`](model/config.py) |
| Interactive exploration | Dashboard → page **Bài Q1 › Pipeline mô hình** (`python main.py dashboard`) |

### Main results

| Figure | Message |
|---|---|
| F1, F2, T1 | Original model: QoC is a high-pass filter of dΦ/dt and dA/dt → QoC\* ≡ 0; the steady states printed in the paper (eqs. 55–57) do not satisfy the ODEs. M1 corrects this: steady level 1.11, Gaussian distribution matching the closed form |
| T2, F3 | Both EEG channels (A and Φ) are needed to estimate all 12 parameters; with ratings alone the rank is 6/10 |
| F4 | The Cramér–Rao bound predicts the actual error within a factor of 2 in 24/24 designs → the CRB may replace simulation |
| **F5, T3** (main figure) | **k_inh** (DMN inhibition rate) is the hardest parameter: **24 subjects × 20 min** are needed for an error ≤ 20 %; A0, α, β reach it with 6 subjects × 20 min |
| F6, F7 | LQG is 14× cheaper than bang-bang and 38× cheaper than no control; with a good enough experimental design neurofeedback loses < 3 % of its efficiency, small designs lose 38–98 % |
| F8 | The measurability of k_inh is driven by the baseline A0 (S_T 0.58) and the noise of A (0.36), not by k_inh itself (0.13) |

### Full reproduction

```bash
pip install -r requirements.txt
set OMP_NUM_THREADS=1              # Windows; Linux/macOS: export ...
set MKL_NUM_THREADS=1              # (3 processes × 4 MKL threads on 4 cores slow things down 5–6×)
python main.py model all --seed 42 --n-base 256 --profiles     # ~8 hours on a 4-core machine
python main.py gates
```
Step by step: `python main.py model theory | identifiability | design | control | sensitivity | figures`
(`--fast` for a quick trial; `design` is the longest step, ~7 hours; results are identical on another machine with the same seed).

### Manuscripts

Paper 1 (English + Vietnamese) is in [`template_latex/`](template_latex/): `paper_reference.tex`, `paper_reference_vi.tex`, compilation guide `HUONG_DAN_BIEN_DICH.md` (Vietnamese).

**Paper 2 — "From Equations to Electrodes: A Preregistered Test of the Brain-as-a-Query-Interface Model of Meditation on Three Open EEG Datasets"** (IEEE Access template, [`ACCESS_latex_template_20260513/`](ACCESS_latex_template_20260513/)), authors Dung Vu Quang and Duong Nguyen Minh.
- `access.tex` is the master file and only `\input`s the child files: `preamble.tex`, `frontmatter.tex`, `sections/` (`1_introduction` with research questions RQ1–RQ4, `2_literature_review` ending in the research gap, `3_theoretical_framework` built on the original BQI paper `paper/bqi_paper.pdf` — BQI equations keep their numbers, M1 is derived from system (52)–(54), parameter map BQI → M1, why a session-level EEG test is a test of BQI, predictions T1–T5 —, `4_methodology`, `5_results` ordered by RQ, `6_discussion` with limitations, `7_conclusion` with future work, `8_appendices` placed after the references), `biography.tex`, references in `references.bib` (BibTeX, `IEEEtran.bst`, checked against Crossref/DataCite, DOIs in notes).
- Output: `access.pdf`, 19 pages, 5 figures (built from 8 figure files), 11 tables, 69 references. The figure files are copies in `figures/` of `outputs/paper/*/fig*.pdf` (`python experiments/eeg_paper_figs.py` writes the predicted-vs-achieved and simulation figures to `outputs/paper/eeg/`); re-copy them after regenerating. The original template sample is kept as `access_sample_original.tex`.
- Compile in that folder: `pdflatex access`, `bibtex access`, then `pdflatex access` twice. Full guide (Vietnamese), including Overleaf, figure updates and checks: [`ACCESS_latex_template_20260513/HUONG_DAN_BIEN_DICH.md`](ACCESS_latex_template_20260513/HUONG_DAN_BIEN_DICH.md).
- The Vietnamese version `access_vi.tex` has the same structure (`frontmatter_vi.tex`, `sections_vi/`, `biography_vi.tex`; shares `preamble.tex`, figures and `references.bib`) and uses `ieeeaccessvi.cls` (a copy of `ieeeaccess.cls` with T5/vntex encoding and Vietnamese labels) and four `t5*.fd` font maps; compile with `pdflatex access_vi`, `bibtex access_vi`, `pdflatex access_vi` twice. Both class files use `\rlap` in the footer and title block so that the log has no overfull boxes; the layout is unchanged.
- Still to do before submission: author biographies, preprint DOIs of paper 1 and of the BQI paper, code + `outputs/` on GitHub/Zenodo.

### Real data: M1 on ds001787 ([`Q1_pipeline.md`](Q1_pipeline.md) v2.3) — done 25 Oct 2026, E0–E3 PASS

Sec. 4.7 "Application to an experience-sampling EEG dataset" and Appendix H of paper 1: M1 in deviation form (10 parameters) fitted to the meditation EEG dataset ds001787 (24 subjects, 40 sessions, 983 self-rated probes, 6.1 GB, CC0), under a preregistration locked by SHA-256 on 19 Oct 2026 13:48 UTC, before the first EEG file was downloaded. Run in gate order:

```bash
python main.py realdata ratings        # E0 ✅ PASS: 950/983 probes decoded from behavioural files; "key 0 has no trigger" confirmed 0/741
python main.py realdata design-crb     # E1 ✅ PASS: rank 10/10; predicted pooled CRB(k_inh) 9.1 %
python main.py realdata preregister --yes   # locked 19 Oct 2026
python main.py realdata fetch          # 6.1 GB from the OpenNeuro S3 bucket, MD5-checked; refuses before the lock
set OMP_NUM_THREADS=1 && set MKL_NUM_THREADS=1
python main.py realdata preprocess     # ICA (Picard + ICLabel), 10-s epoch grid, 5 features (~9 hours on 2 cores)
python main.py realdata fit            # pooled fit, per group (E-H5), per subject; profiles
python main.py realdata boot           # E2 ✅ PASS: RMSE/SE k_inh 0.98, k_d 1.01, α 1.69, β 1.00
python main.py realdata check          # E3 ✅ PASS: Ljung–Box median p 0.27/0.40; LOSO; 6 sensitivity analyses
python main.py realdata paper          # Figs. 9–10, tables, summary.json → outputs/paper/realdata_ds001787/
```

Long steps print progress and save checkpoints in `outputs/results/realdata/checkpoints/`; after an interruption, rerun the same command. Main results (22/40 sessions retained): 1/k_inh = 0.76 min (profile CI 0.49–1.17); Fisher SE of k_inh 9.9 % but profile SE 22 %, a sign that the alpha channel is misspecified; EEG does not improve out-of-sample prediction of the ratings (E-H2 not supported); E-H5 not supported. Summary for the advisor (Vietnamese): [`outputs/paper/realdata_ds001787/TOM_TAT_GUI_THAY.md`](outputs/paper/realdata_ds001787/TOM_TAT_GUI_THAY.md). Raw numbers: `outputs/results/realdata/` (`fit_results.json`, `boot_results.json`, `check_results.json`); every number quoted in the papers: `outputs/paper/realdata_ds001787/summary.json`. The OpenNeuro metadata is cloned into `ds001787/` (not in git), the data are downloaded to `data/ds001787/`.

### Second dataset: OSF 3uszv ([`Q1_pipeline.md`](Q1_pipeline.md) §16, v2.4) — F0–F3 PASS, final results 9 Nov 2026 written up (paper 1 Sec. 4.8, Appendix H.2; paper 2)

Results (final numbers 9 Nov 2026, after reprocessing 17 novice sessions with ICLabel): 48/58 sessions retained; 1/k_inh = 7.1 min (5.7–9.1) against 0.76 on ds001787, 1/k_d = 0.63 against 5.0 min — the two time constants swap places; Fisher error of k_inh 8.5 % (predicted 6.7 %, profile 11.8 %); again EEG does not improve prediction of the ratings; α = 0.79 with a CI containing 0 (F-H3 not supported); no group difference in k_inh (+0.14 log, CI −0.20…0.47). Comparison table of the datasets: `python main.py osf3uszv compare` → `outputs/paper/comparison/`. Summary for the advisor (Vietnamese): [`outputs/paper/osf3uszv/TOM_TAT_GUI_THAY.md`](outputs/paper/osf3uszv/TOM_TAT_GUI_THAY.md). Raw numbers: `outputs/results/osf3uszv/`.

Added at the advisor's request: the meditation EEG dataset of Rodriguez-Larios et al. 2021 (*NeuroImage*; OSF 3uszv, CC0), 29 long-term meditators + 29 novices, each ~57 min of breath-focus meditation with 40 probes (2258 probes, 55 hours of EEG, 21 channels, Nexus-32, 512 Hz) — a laboratory independent of ds001787 and enough power for the group comparison (MDE 0.37 log). Same model, same code (`model/realdata.py` parametrised), gates F0–F3 and its own preregistration ([`preregistration/predictions_osf3uszv.md`](preregistration/predictions_osf3uszv.md), locked 3 Nov 2026 09:21 UTC; the files were downloaded before the lock but only the trigger column was read — declared in the file).

```bash
python main.py osf3uszv fetch --conditions task med rest   # 174 files, 15.35 GB from OSF, MD5-checked, resumable (done)
python main.py osf3uszv ratings        # F0 ✅ 2233/2258 valid probes (98.9 %); rating = ±confidence, −7…7
python main.py osf3uszv design-crb     # F1 ✅ rank 10/10; CRB(k_inh) 6.7 % pooled, 9.4 % per group
python main.py osf3uszv preregister --yes   # locked
python main.py osf3uszv preprocess     # 58 sessions (reads 1 in 4 repeated rows → 512 Hz, downsample to 256 Hz, ICA + ICLabel, features)
python main.py osf3uszv fit | boot | check | paper   # F2, F3 → outputs/results/osf3uszv, outputs/paper/osf3uszv
python main.py osf3uszv compare        # datasets side by side, replication checks R1–R3 → outputs/paper/comparison/
```

### Third dataset: ds007216 ([`Q1_pipeline.md`](Q1_pipeline.md) §17, v2.5) — D0–D3 PASS, written up in paper 2 (13 Dec 2026)

Resting thought sampling during simultaneous EEG–fMRI (Kucyi et al., CC0), 24 non-meditators, two sessions each, three runs of about 11 min per session. Preregistration [`preregistration/predictions_ds007216.md`](preregistration/predictions_ds007216.md), locked 30 Nov 2026 02:30 UTC, before the first EEG file was downloaded; deviations in [`preregistration/deviations_ds007216.md`](preregistration/deviations_ds007216.md). Results: 45/47 sessions and 778 rated probes retained; 1/k_inh = 0.38 min (0.26–0.59); Fisher error of k_inh 15.0 % (predicted 10.0 %, profile 20.4 %); β = 0.48 (0.12–0.83), the sign predicted by BQI, while α is undetermined; EEG again does not improve out-of-sample prediction of the ratings; stability of k_inh between sessions undecided (LR p = 0.033). Every number: `outputs/paper/ds007216/summary.json`; raw numbers: `outputs/results/ds007216/` (the `*_run1.json` files keep the first, failed D2 attempt).

```bash
python main.py ds007216 fetch | ratings | design-crb     # metadata, D0 ✅ 97.2 % of markers aligned, D1 ✅ CRB(k_inh) 10 %
python main.py ds007216 preregister --yes               # locked 30 Nov 2026
python main.py ds007216 fetch --kind eeg                # 3.6 GB, refuses before the lock
python main.py ds007216 preprocess | fit | boot | check | paper   # D2, D3 → outputs/results/ds007216, outputs/paper/ds007216
```

### Two more datasets — pre-lock gates PASS, not locked, EEG not downloaded (30 Nov 2026)

The advisor asked for more experiments. PhysioNet has no meditation EEG dataset with self-reports, so a PhysioNet sleep dataset is used to test the Φ proxy and another dataset for M1:

| Dataset | What it tests | Gates passed | Preregistration | EEG |
|---|---|---|---|---|
| L-FAME (focused-attention meditation before/after 6 weeks, CC BY-NC) | the EEG part of M1: k_inh in meditation > at rest (BQI eq. 51), after training > before (T5) | L0 ✅ 118/118 sessions; L1 ✅ CRB(k_inh) 13.6 % | [`predictions_lfame.md`](preregistration/predictions_lfame.md) | 13.7 GB |
| Sleep-EDF Expanded (PhysioNet) | LZc wake > REM > N3 as PCI in Table 4 of BQI, raw and spectrally whitened | S0 ✅ 78 nights; S1 ✅ 60 subjects with W/R/N3 | [`predictions_sleepedf.md`](preregistration/predictions_sleepedf.md) | ≈ 3.6 GB |

```bash
python main.py lfame fetch | blocks | design-crb        # L0, L1 (done); then preregister, fetch --kind eeg, preprocess, fit, boot
python main.py sleepedf fetch | hypnograms              # S0, S1 (done); then preregister, fetch --kind eeg, preprocess, analyze
```

### Next direction: "neural design" — fixed-point neural circuit + VHDL ([`hw/README.md`](hw/README.md))

The Kalman + LQG closed loop of package 4 is rewritten as a 3-layer neural circuit of 6 linear neurons (rounding + saturation), run once per 10-s epoch, and modelled in VHDL for real-time neurofeedback on an FPGA.

```bash
python main.py model hardware            # sweep bit widths (Q4.6 … Q4.18), choose the format, generate hw/vhdl/gen/{lqg_params_pkg.vhd, vectors.txt}
python -m pytest tests/test_hardware.py  # bit-exact Python version: 5 tests
powershell -ExecutionPolicy Bypass -File hw\run_ghdl.ps1         # VHDL simulation, bit-by-bit comparison with Python (requires GHDL)
powershell -ExecutionPolicy Bypass -File hw\run_ghdl.ps1 -Wave   # as above + waveforms hw\vhdl\work\*.vcd, *.ghw
```

Results 15 Oct 2026: the **Q4.8 (13-bit)** format suffices, with a closed-loop cost only 0.8 % above floating point; below 8 fractional bits performance degrades quickly (6 bits: +40 %). The VHDL code (`hw/vhdl/`) was simulated with GHDL 6.0.0: **270/270 epochs match Python bit for bit**. Installing GHDL, viewing waveforms with Surfer, and the remaining work (testing the saturation branch, FPGA synthesis, replacing the DMN equation by a neural network learned from data): see [`hw/README.md`](hw/README.md).

---

## Project structure

```
bqi_project/
├── main.py                        Central CLI: generate-data / run-experiments / test / all / dashboard / model / gates / realdata / osf3uszv / ds007216 / lfame / sleepedf
├── Q1_pipeline_model.md           ★ Paper 1 pipeline: methods, settings, gates, outline
├── Q1_pipeline.md                 ★ Real-data pipeline (ds001787, OSF 3uszv, ds007216, L-FAME, Sleep-EDF)
├── model/                         ★ Paper 1 — 5 result packages + gates M0–M2
│   ├── config.py                  Single source of every experimental setting
│   ├── fisher.py                  Exact expected Fisher information, CRB, Rothenberg spectrum
│   ├── theory.py                  Package 1: P1–P5, gate M0
│   ├── identifiability.py         Package 2: parameter identifiability (Table 2)
│   ├── design.py                  Package 3: design map, MLE recovery, gate M1
│   ├── control.py                 Package 4: LQG vs bang-bang, robustness, gate M2
│   ├── sensitivity.py             Package 5: Sobol (QMC, log, bootstrap)
│   ├── hardware.py                ★ Neural design: bit-exact fixed-point neural circuit, VHDL generation
│   ├── realdata.py                ★ Real data ds001787: E1, fit/boot/check (E2, E3), LOSO, meta-analysis
│   ├── osf_pipeline.py            ★ OSF 3uszv pipeline (F0–F3)
│   └── ds007216_pipeline.py       ★ ds007216 pipeline (D0–D3)
├── hw/                            ★ Neural design — see hw/README.md
│   ├── vhdl/                      neuron_pkg, dmn_lqg_core, testbench; gen/ = generated constants + vectors
│   └── run_ghdl.ps1 / .sh         GHDL simulation (option -Wave: export waveforms)
├── template_latex/                ★ Paper 1: paper_reference.tex (EN), paper_reference_vi.tex (VI), HUONG_DAN_BIEN_DICH.md
├── ACCESS_latex_template_20260513/  ★ Paper 2 (IEEE Access): access.tex (EN), access_vi.tex (VI), sections/, sections_vi/, figures/
├── bqi/                           Core algorithm package (reproduction of the BQI paper)
│   ├── predictive_coding.py       Sec 3.1 — Bayesian Predictive Coding
│   ├── attention.py               Sec 3.3 — SNIS attention (Definition 3.4)
│   ├── bqi_algorithm.py           Sec 4.5 — Algorithm 1 (BQI belief update)
│   ├── com_algorithm.py           Sec 8.2 — Algorithm 2 (COM)
│   ├── iit_phi.py                 Sec 5.1 — Integrated Information Φ
│   ├── pci.py                     Sec 5.2 — Perturbational Complexity Index
│   ├── dmn_ode.py                 Sec 7.2 — DMN/Φ/QoC ODE system
│   ├── meta_analysis.py           Sec 7.3 — Random-effects meta-analysis
│   ├── hopfield.py                Sec 9.2 — Classic/modern Hopfield capacity
│   ├── spectral_graph.py          Sec 4.4/9.4 — Graph theory + Kuramoto
│   └── quantum_decoherence.py     Sec 6 — Open quantum system / Orch-OR
├── datasets/
│   ├── generate_datasets.py       Generates all synthetic datasets (CSV)
│   └── generated/                 Output CSVs (created on first run)
├── experiments/
│   ├── run_all.py                 Runs every algorithm, saves figures + JSON summary (BQI part)
│   ├── run_model_paper.py         ★ Exports the 8 figures + 3 tables of paper 1 → outputs/paper/model
│   ├── run_realdata.py            ★ Figures, tables, summary.json per real dataset → outputs/paper/{realdata_ds001787, osf3uszv, ds007216}
│   ├── compare_realdata.py        ★ Datasets side by side, replication checks → outputs/paper/comparison
│   └── eeg_paper_figs.py          ★ Figs. 1–2 of paper 2 → outputs/paper/eeg
├── eeg/                           EEG: loaders/ (ds001787, osf3uszv, ds007216, lfame, sleepedf), fetch.py, feature extraction,
│                                  model_fit.py (Kalman with variable steps), gates.py; the v1.0 part (axis, metrics) is unchanged
├── preregistration/               predictions_*.md and their SHA-256 .lock files; deviations_ds007216.md; predictions.md (v1.0, postponed)
├── ds001787/, data/               OpenNeuro metadata (clone) and downloaded data of every dataset — both outside git
├── tests/                         pytest (131 tests: model, hardware, ds001787, OSF 3uszv, comparison, new datasets, ...)
├── dashboard/                     Streamlit dashboard (python main.py dashboard)
│   ├── app.py                     Entry point: navigation between pages
│   ├── core.py                    Shared: module registry, colours, CLI/pytest runners, scorecard
│   └── views/                     overview · lab · data · experiments · tests · model (★ paper 1)
├── outputs/
│   ├── paper/model/               ★ PAPER 1 RESULTS: fig1–fig8, table1–table3, TOM_TAT_GUI_THAY.md
│   ├── paper/realdata_ds001787/, osf3uszv/, ds007216/, comparison/, eeg/   ★ PAPER 2 RESULTS: figures, tables, summary.json
│   ├── results/model/             ★ raw numbers of the 5 packages + config_snapshot.json
│   ├── results/realdata/, osf3uszv/, ds007216/   ★ raw fits, bootstrap, checks, design CRBs
│   ├── gates/                     ★ M0–M2, E0–E3, F0–F3, D0–D3, ... (PASS/FAIL + timestamp + details)
│   ├── figures/                   PNG figures reproducing the paper's plots (BQI part)
│   └── results/summary.json       All numeric results of the BQI part
├── requirements.txt
└── README.md
```

## Quickstart (via `main.py`, recommended)

`main.py` is the central entry point. It covers three jobs — generating data, running
experiments and running tests — all controlled by command-line arguments.

```bash
pip install -r requirements.txt

# Show help / available options
python main.py info

# Run the WHOLE pipeline: generate data -> run experiments -> run tests
python main.py all --seed 42

# Only generate the synthetic data (all datasets), with a custom seed
python main.py generate-data --seed 123

# Only some datasets + custom sample sizes
python main.py generate-data --only pci,ode --n-subjects-per-state 60 --n-ode-subjects 1000

# Run all 10 experiments/algorithms, save PNG figures + summary.json
python main.py run-experiments --seed 7

# Only some experiments
python main.py run-experiments --only bqi,com,hopfield --print-summary

# Run the test suite (pytest) — all, or filtered by file/keyword
python main.py test
python main.py test --path tests/test_hopfield.py -k "modern" -v

# List the generated datasets, and preview one dataset with statistics
python main.py list-data
python main.py inspect-data --name pci_synthetic_subjects.csv --group-by state

# Open the dashboard in the browser (http://localhost:8501)
python main.py dashboard

# Paper 1 — model pipeline (Q1_pipeline_model.md): 5 result packages, gates M0–M2
#   M0 (theory)  : wrong steady states in the original model, M1 consistent   -> outputs/gates/M0.json
#   M1 (design)  : does the CRB predict the actual MLE error (24 cells, hours) -> outputs/gates/M1.json
#   M2 (control) : LQG beats bang-bang / no control                            -> outputs/gates/M2.json
python main.py model theory | identifiability | design | control | sensitivity | figures | all \
       [--seed 42] [--fast] [--n-base 256] [--n-reps 5] [--n-starts 2] [--profiles]
python main.py gates          # status of all gates; numbers: outputs/results/model; figures: outputs/paper/model
```

### Main arguments

| Subcommand | Argument | Meaning |
|---|---|---|
| `generate-data` | `--seed` | Global random seed (default 42) |
| | `--only` | Comma-separated datasets: `pci,ode,meta,kuramoto,quantum,reference_tables` |
| | `--out-dir` | Output folder for the CSVs (default `datasets/generated`) |
| | `--n-subjects-per-state`, `--n-ode-subjects`, `--n-bootstrap`, `--n-kuramoto-trials`, `--n-quantum-trials` | Size of each dataset |
| `run-experiments` | `--seed` | Global random seed |
| | `--only` | Experiments: `bpc,bqi,com,phi,pci,ode,meta,hopfield,spectral,quantum` |
| | `--fig-dir`, `--res-dir` | Folders for figures / summary.json |
| | `--no-figures` | Write JSON only, no PNG (faster) |
| `test` | `--path` | Specific test file/folder (default `tests/`) |
| | `-k/--keyword` | Filter tests by keyword (as `pytest -k`) |
| | `-x/--stop-on-fail` | Stop at the first failing test |
| `inspect-data` | `--name` (required) | CSV file name in the data folder |
| | `--group-by` | Column to group by when averaging (e.g. `state`) |
| `all` | (arguments of `generate-data` + `run-experiments`) | `--skip-tests` skips the test step |
| `dashboard` | `--port` | HTTP port of the dashboard (default 8501) |
| | `--headless` | Do not open the browser (e.g. on a server) |

### Running without `main.py`

The original scripts still run on their own:

```bash
python datasets/generate_datasets.py --seed 42 --only pci,ode
python experiments/run_all.py --seed 42 --only bqi,com
pytest tests/ -v
```

## Dashboard (Streamlit)

A web interface to run the whole pipeline and inspect the results without typing commands.
The dashboard calls the same `main.py` / `pytest` CLI as above, so the results are identical to the command line.

### Installation

`requirements.txt` already includes `streamlit>=1.50` and `plotly`. If the environment has an older Streamlit
(e.g. Anaconda ships 1.45), upgrade it, because the dashboard uses the newer API:

```bash
pip install -U "streamlit>=1.50" plotly
pip install pytest-cov        # optional: enables coverage on the Tests page
```

### Starting

```bash
python main.py dashboard                      # opens http://localhost:8501
python main.py dashboard --port 8600          # different port
python main.py dashboard --headless           # do not open the browser

# or call Streamlit directly (run inside dashboard/ so that .streamlit/config.toml is picked up)
cd dashboard && streamlit run app.py
```

`python main.py dashboard` opens the browser itself. When `streamlit run` is called directly, `config.toml` sets
`headless = true`, so the browser does not open — go to http://localhost:8501.

Stop the dashboard with `Ctrl+C` in the terminal.

### Pages

The page names in the interface are in Vietnamese; the English meaning is given here.

| Page | Purpose |
|---|---|
| **Tổng quan** (Overview) | Project figures, architecture diagram, scorecard of the paper's claims (computed directly from `bqi/`), module table |
| **Phòng thí nghiệm** (Lab) | Tune parameters and run each algorithm of the 11 modules directly, interactive charts |
| **Datasets** | Regenerate the data (= `generate-data`) with a live log; charts, tables, statistics and download of each CSV |
| **Thực nghiệm** (Experiments) | Run all or some experiments (= `run-experiments`), main results, PCI compared with the paper, figure gallery, `summary.json` |
| **Kiểm thử** (Tests) | Run pytest by file / keyword, failing tests with details, slowest tests, coverage, run history |
| **Bài Q1 · Pipeline mô hình** (Paper 1 · model pipeline) | The paper 1 pipeline compared with the original BQI, status of gates M0–M2, run each `model …` step, results of the 5 packages (steady states & Bode, Rothenberg + CRB, design map, interactive LQG vs bang-bang, Sobol) |

Notes:

- When **some** experiments are run from the dashboard, the new results are merged into `outputs/results/summary.json`
  (the CLI `run-experiments --only` overwrites the whole file).
- The test run history is stored in `outputs/results/test_history.json` (last 200 runs).
- On Windows, if the terminal raises `UnicodeEncodeError` when printing Vietnamese text, set the environment variable
  `PYTHONIOENCODING=utf-8` before running.


## Module-by-module summary

| Module | Paper section | What it implements |
|---|---|---|
| `predictive_coding.py` | 3.1 | Single-level & hierarchical variational free energy, gradient flow, exponential-convergence bound |
| `attention.py` | 3.3 | Scaled dot-product SNIS attention Σ(Q,K,V), multi-head attention |
| `bqi_algorithm.py` | 4.5 | **Algorithm 1**: Phase 1 (prediction errors) → Phase 2 (free-energy minimisation) → Phase 3 (SNIS query & decode) |
| `com_algorithm.py` | 8.2 | **Algorithm 2**: Phase 1 (DMN suppression via closed-loop BCI) → Phase 2 (Φ↑ via free-energy descent) → Phase 3 (SNIS query expansion → QoC) |
| `iit_phi.py` | 5.1 | Brute-force φ(M,P) over all bipartitions via a causal-cut TPM + Earth Mover's Distance; NP-hardness partition counter |
| `pci.py` | 5.2 | LZ76 Lempel-Ziv complexity, PCI = K(s)/L(s), synthetic TMS-EEG generator calibrated per consciousness state |
| `dmn_ode.py` | 7.2 | 3-state ODE system (scipy `solve_ivp`), closed-form steady states, control-vs-meditator simulation |
| `meta_analysis.py` | 7.3 | DerSimonian-Laird random-effects pooling, I² heterogeneity, the 16 published studies as reference data, bootstrap resampling |
| `hopfield.py` | 9.2 | Classic Hebbian Hopfield (linear capacity ~0.14n), modern softmax Hopfield (~e^{n/2}), Transformer-attention equivalence |
| `spectral_graph.py` | 4.4, 9.4 | Watts-Strogatz brain graph, Fiedler value, small-world index σ, global efficiency, Kuramoto synchrony simulation |
| `quantum_decoherence.py` | 6 | Von Neumann entropy S(ρ) under Lindblad dephasing, Orch-OR collapse timescale τ = ℏ/E_G |

## Datasets generated

Running `datasets/generate_datasets.py` produces, in `datasets/generated/`:

- `pci_synthetic_subjects.csv` — per-subject PCI values (9 states × 40 subjects) from simulated TMS-EEG + real LZ-complexity computation
- `ode_params_synthetic_subjects.csv` — 500 synthetic subjects' ODE parameter estimates sampled around the published CIs
- `dmn_meta_analysis_bootstrap.csv` — 5000 bootstrap-resampled pooled effect sizes
- `kuramoto_synthetic_trials.csv` — Kuramoto order-parameter trials across 6 states × 3 frequency bands
- `quantum_decoherence_synthetic.csv` — entropy trajectories across Hilbert-space dimensions × decoherence rates
- `reasoning_taxonomy_reference.csv`, `psychiatric_disorders_reference.csv` — structured reference tables
- `*_paper_reference.csv` — the paper's own published table values, for side-by-side comparison

## Validating against the paper

`experiments/run_all.py` prints/saves, for each algorithm, a sanity check
against the paper's qualitative claims, e.g.:

- Hierarchical BPC prediction-error energy → 0 (belief converges)
- BQI Algorithm 1's free energy F decreases monotonically to a minimum
- COM Algorithm 2: DMN activity ↓, Φ ↑, QoC → target
- Simulated PCI: Coma < Propofol > NREM < wakefulness ≈ meditation ≈ NDE (ordering, not magnitude)
- Meta-analysis: pooled Cohen's d ≈ 1.5–1.7 (paper reports 1.70), I² in the 30–45% range (paper reports 31%)
- Modern Hopfield / Transformer attention retrieval error stays ~0 far beyond classic Hopfield's collapse point
- Meditation-transformed graph has higher global efficiency than baseline
- Entropy S(ρ) rises monotonically toward ln(dim) under decoherence, faster for larger γ

## Caveats

- `iit_phi.py` is exponential in system size (`2^n` partitions) and is only
  intended for small demonstration systems (n ≤ ~8), exactly as the paper's
  own NP-hardness proposition predicts.
- All "biological" parameter values (precisions, coupling strengths, decay
  rates) are either taken directly from the paper's tables or chosen to
  produce paper-consistent qualitative behaviour; they are not fit to real
  neuroimaging data.
