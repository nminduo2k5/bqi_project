"""
Single source of truth for every experimental setting of the model paper
(Q1_pipeline_model.md). All five packages, the figure script, the dashboard
and the tests read these values; nothing is hard-coded elsewhere. Every
`run()` writes `config_snapshot.json` next to its results so each output
carries the settings it was produced with.

Changing a value here changes it everywhere; the pipeline then has to be rerun
(`python main.py model all`) so that gates, tables and figures stay consistent.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

SEED = 42                       # global seed; per-item seeds are deterministic functions of it
EPOCH_S = 10.0                  # EEG epoch length (s)
DT = EPOCH_S / 60.0             # epoch length in minutes (model rates are per minute)

# Nominal parameters = defaults of bqi.dmn_ode.StateSpaceDMN (kept there so the
# model class is self-contained); listed here for the snapshot and the paper.
NOMINAL = dict(k_inh=0.20, A0=0.60, sigma_A=0.10, k_int=0.081, k_d=0.034, sigma_Phi=0.05,
               alpha=2.34, beta=1.87, gamma0=0.0, r_A=0.10, r_Phi=0.10, r_Q=0.30, A_max=1.0)

KEY_PARAMS = ["k_inh", "A0", "alpha", "beta"]   # parameters reported in design/control analyses
TARGET_REL_ERROR = 0.20                           # "adequate design" = relative CRB / RMSE <= 20 %


@dataclass(frozen=True)
class ReferenceDesign:
    """ds001787-like experience-sampling design used as the common reference
    (identifiability table, CRB design cell, sensitivity output, control horizon)."""
    n_subjects: int = 12
    session_min: float = 45.0
    probe_every_min: float = 2.0
    r_obs: float = 0.10                # r_A = r_Phi
    config: str = "d"                  # rating + y_A + y_Phi

    @property
    def n_epochs(self) -> int:
        return int(round(self.session_min / DT))

    @property
    def probe_every(self) -> int:
        return max(1, int(round(self.probe_every_min / DT)))


REFERENCE = ReferenceDesign()


@dataclass(frozen=True)
class StructuralDesign:
    """Long, densely probed session for the Rothenberg rank analysis; gamma0 is
    set to a generic non-zero value so that no symmetry is hidden by 0."""
    session_min: float = 90.0
    probe_every_min: float = 1.0
    gamma0_generic: float = 0.3
    eig_tol: float = 1e-7


STRUCTURAL = StructuralDesign()


@dataclass(frozen=True)
class DesignGrid:
    """Full CRB grid (Sec 6) and the 24 representative cells for MLE recovery."""
    n_subjects: tuple = (6, 12, 24, 48)
    session_min: tuple = (20, 45, 90)
    probe_every_min: tuple = (0.5, 1.0, 2.0, 4.0)
    r_obs: tuple = (0.05, 0.10, 0.20)
    n_reps: int = 5                   # recoveries per representative cell
    n_starts: int = 2                 # L-BFGS-B restarts per fit
    init_jitter_log_sd: float = 0.3   # initial guess = truth * exp(N(0, sd))
    representative_cells: tuple = (
        (6, 20, 0.5, 0.05), (6, 20, 2.0, 0.10), (6, 45, 1.0, 0.10), (6, 90, 1.0, 0.05),
        (12, 20, 1.0, 0.10), (12, 20, 2.0, 0.20), (12, 45, 2.0, 0.10), (12, 45, 0.5, 0.05),
        (12, 90, 1.0, 0.10), (12, 90, 4.0, 0.20),
        (24, 20, 0.5, 0.05), (24, 20, 2.0, 0.10), (24, 45, 1.0, 0.10), (24, 45, 4.0, 0.20),
        (24, 90, 1.0, 0.05), (24, 90, 2.0, 0.10),
        (48, 20, 1.0, 0.10), (48, 20, 4.0, 0.20), (48, 45, 0.5, 0.05), (48, 45, 2.0, 0.10),
        (48, 90, 1.0, 0.05), (48, 90, 2.0, 0.10), (48, 90, 4.0, 0.20), (48, 90, 0.5, 0.05),
    )

    def cells(self) -> list[dict]:
        return [{"N": n, "session_min": s, "probe_every_min": p, "r_obs": r} for n, s, p, r in self.representative_cells]


GRID = DesignGrid()


@dataclass(frozen=True)
class ProbeSchedule:
    """Ds-optimality search over schedule families (Sec 6)."""
    power_exponents: tuple = tuple(round(x, 3) for x in [0.4 + i * (2.5 - 0.4) / 14 for i in range(15)])
    pair_gaps: tuple = (1, 2, 3, 6, 12)


SCHEDULE = ProbeSchedule()


@dataclass(frozen=True)
class Control:
    """LQG / bang-bang settings (Sec 7). Horizon = reference session."""
    target_qoc: float = 2.0
    u_max: float = 2.0
    b_control: float = 1.0
    Q_cost: float = 1.0
    R_cost: float = 0.1
    n_epochs: int = REFERENCE.n_epochs        # 270
    n_trials: int = 20                        # policy comparison
    n_trials_robustness: int = 10
    stationary_n_epochs: int = 4000           # closed-form check: long run
    stationary_burn_in: int = 1000
    analytic_tol: float = 0.20                # gate M2


CONTROL = Control()


@dataclass(frozen=True)
class Sensitivity:
    """Sobol/Saltelli settings (Sec 8)."""
    params: tuple = ("k_inh", "A0", "cv_A", "k_int", "k_d", "sigma_Phi", "alpha", "beta")
    factor_range: tuple = (0.25, 4.0)         # log-uniform multiplicative range
    cv_A_range: tuple = (0.05, 0.40)          # stationary CV of A instead of sigma_A
    n_base_fast: int = 16
    n_base_default: int = 64
    n_base_paper: int = 256
    sampler: str = "sobol_qmc"                # scrambled Sobol sequence (scipy.stats.qmc), n_base = power of 2
    # outputs analysed on log scale: they vary multiplicatively over the range, and on the
    # raw scale a few extreme samples dominate the variance (indices clip at 1, S1 << ST)
    log_outputs: tuple = ("qoc_variance", "crb_k_inh", "lqg_efficiency")
    n_boot: int = 1000                        # bootstrap resamples (rows) for index confidence intervals


SENSITIVITY = Sensitivity()


@dataclass(frozen=True)
class RealData:
    """Real-data section (Q1_pipeline.md v2.0): ds001787, M1 in deviation form."""
    dataset: str = "ds001787"
    bids_dir: str = "ds001787"                 # git clone of the OpenNeuro metadata (events, json, annex pointers)
    data_dir: str = os.path.join("data", "ds001787")   # downloaded BDF, code/, derivatives/
    s3_base: str = "https://s3.amazonaws.com/openneuro.org/ds001787"
    epoch_s: float = EPOCH_S
    time_resolution_s: float = 0.1             # observation times rounded to this (bounds the F/Q cache)
    probe_pad_after_s: float = 3.0             # mask: probe onset .. last response + pad
    probe_no_response_s: float = 15.0          # mask length when a probe has no response
    min_probes_per_session: int = 8
    max_missing_frac: float = 0.40
    # nominal deviation-form parameters (k_int plays kappa = k_int / A_max)
    nominal_dev: tuple = (("k_inh", 0.20), ("k_int", 0.081), ("k_d", 0.034), ("sigma_A", 0.10), ("sigma_Phi", 0.05),
                          ("alpha", 2.34), ("beta", 1.87), ("r_A", 0.10), ("r_Phi", 0.10), ("r_Q", 0.30))
    rho_generic: float = 0.2                   # for the 11-parameter rank check (not hidden by 0)
    key_params: tuple = ("k_inh", "k_d", "alpha", "beta")
    n_starts: int = 6
    n_boot: int = 200
    n_boot_fast: int = 12
    n_loso_boot: int = 2000
    profile_params: tuple = ("k_inh", "k_int", "k_d")
    # EEG features (Sec 5): primary pair and the three locked alternatives
    feature_y_A: str = "alpha_post"
    feature_y_Phi: str = "lzc_si"
    feature_alternatives: tuple = ("alpha_specparam", "theta_front", "exponent_neg")
    posterior_channels: tuple = ("Pz", "POz", "P3", "P4", "PO3", "PO4", "O1", "O2", "Oz")
    frontal_channels: tuple = ("AFz", "Fz", "FCz", "Cz")
    alpha_band: tuple = (8.0, 12.0)
    theta_band: tuple = (4.0, 7.0)
    n_surrogates: int = 20
    l_freq: float = 1.0
    h_freq: float = 40.0
    notch_hz: float = 50.0
    reject_uv: float = 150.0
    # gates
    e0_min_match: float = 0.95
    e0_min_known: float = 0.90
    e0_max_offset_s: float = 0.5
    e1_eig_tol: float = 1e-7
    e2_ratio_bounds: tuple = (0.5, 2.0)
    e2_min_params: int = 3
    e3_min_lb_p: float = 0.01

    def nominal(self) -> dict:
        return dict(self.nominal_dev)


REALDATA = RealData()


@dataclass(frozen=True)
class OsfData:
    """Second real dataset (Q1_pipeline.md v2.4): OSF 3uszv / v8msp, Rodriguez-Larios
    et al. 2021, 29 experienced meditators + 29 novices, breath-focus meditation
    with experience sampling. Everything not listed here (epoch, features, bands,
    starts, bootstrap, gates E2/E3 thresholds, nominal parameters) is shared with
    ds001787 through REALDATA."""
    dataset: str = "osf3uszv"
    data_dir: str = os.path.join("data", "osf3uszv")         # raw/*.txt.cpgz, docs/, derivatives/
    results_dir: str = os.path.join("outputs", "results", "osf3uszv")
    target_sfreq: float = 256.0                # EEG resampled from 512 Hz so that LZc is computed as in ds001787
    # ratings: r = +confidence when the answer is "breath focus" (1), -confidence when
    # "thinking about something else" (2) or "distracted by something else" (3)
    answers_focus: tuple = (1,)
    answers_away: tuple = (2, 3)
    confidence_range: tuple = (1, 7)
    rating_range: int = 7                      # ordinal levels -7..7 for the posterior predictive check
    probe_window_s: float = 60.0               # responses later than this after the bell are logged, not used
    artifact_rule: str = "adaptive"            # primary epoch rule (ds001787 Sec 4 v2.2); "locked" = fixed 150 uV, a sensitivity variant
    # gate F0 (probe decoding from the trigger column)
    f0_min_decoded: float = 0.90               # bells with a valid answer + confidence
    f0_min_sessions: int = 40
    group_names: tuple = (("m", "expert"), ("c", "novice"))


OSF = OsfData()


@dataclass(frozen=True)
class Ds007216Data:
    """Third real dataset (Q1_pipeline.md v2.5): OpenNeuro ds007216 / NEMAR on007216,
    Kucyi lab, simultaneous EEG-fMRI with resting-state experience sampling, 24
    adults, two scanning sessions of three runs, six probes per run (13 items, 1-9).
    EEG = the shared derivative after MR-gradient (BERGEN) and carbon-wire-loop
    regression (`_Bergen_CWreg`), 250 Hz, resampled to 256 Hz. Everything not
    listed is shared with ds001787 through REALDATA. Gates D0-D3."""
    dataset: str = "ds007216"
    data_dir: str = os.path.join("data", "ds007216")         # meta/, raw/ (events, sidecars), derivatives/eeg, features
    results_dir: str = os.path.join("outputs", "results", "ds007216")
    base_url: str = "https://data.nemar.org/on007216/v1.0.0"
    eeg_suffix: str = "_Bergen_CWreg"          # gradient + CWL-regression corrected derivative
    task: str = "ExperienceSampling"
    target_sfreq: float = 256.0
    notch_hz: float = 60.0                     # US mains (Philadelphia)
    # ratings: primary = 10 - att (1 = completely mental ... 9 = completely physical);
    # att = 0 ("mind blank" key) or outside 1..9 -> missing
    rating_item: str = "att"
    rating_reverse_from: int = 10
    items: tuple = ("att", "past", "fut", "self", "ppl", "arou", "aff", "eng", "mvmt", "delib", "image", "ling", "conf")
    rating_range: int = 4                      # deviations of a 1..9 scale lie in -8..8; PPC levels -4..4 after centring
    run_gap_min: float = 60.0                  # runs of one session are joined with this gap (>> every time constant)
    max_missing_frac: float = 0.75             # the probe sequences (13 items) take ~40 % of every run
    min_probes_per_session: int = 8
    artifact_rule: str = "adaptive"            # primary: session-adaptive threshold (MR-residual EEG); 150 uV = sensitivity
    # gate D0 (probe decoding from func events + alignment to the EEG markers)
    d0_min_decoded: float = 0.90
    d0_min_sessions: int = 40
    d0_max_offset_s: float = 0.1               # observed item-marker offsets ~ 17 ms
    d0_min_match: float = 0.95


DS007216 = Ds007216Data()


@dataclass(frozen=True)
class LfameData:
    """Fourth dataset (Q1_pipeline.md v2.5): L-FAME (Li et al. 2026, Hugging Face,
    CC BY-NC 4.0), 64-channel EEG of 74 novices randomised to three focused-
    attention practices, 44 re-recorded after six weeks of daily practice. No
    in-session ratings: the EEG part of M1 only (alpha, beta and r_Q dropped).
    Blocks per session: restOE 120 s, restCE01 240 s, Medita 480 s (overt),
    restCE02 240 s, slMedita 480 s (silent, eyes closed). Gates L0-L3."""
    dataset: str = "lfame"
    data_dir: str = os.path.join("data", "lfame")
    results_dir: str = os.path.join("outputs", "results", "lfame")
    repo: str = "L-FAME-Dataset-Benchmark/L-FAME"
    sessions: tuple = ("ses-premedita", "ses-posmedita")
    block_codes: tuple = (("Medita", 1), ("restCE01", 2), ("restCE02", 3), ("restOE", 4), ("slMedita", 5))
    block_s: tuple = (("restOE", 120.0), ("restCE01", 240.0), ("Medita", 480.0), ("restCE02", 240.0), ("slMedita", 480.0))
    rest_blocks: tuple = ("restCE01", "restCE02")    # eyes closed rest
    med_block: str = "slMedita"                       # silent, eyes closed meditation
    notch_hz: float = 60.0
    target_sfreq: float = 250.0                # recorded at 250 Hz (LZc surrogates keep the spectrum)
    max_missing_frac: float = 0.40
    artifact_rule: str = "adaptive"
    eeg_free: tuple = ("k_inh", "k_int", "k_d", "sigma_A", "sigma_Phi", "r_A", "r_Phi")
    l0_min_blocks: float = 0.90                # fraction of sessions with all five block markers


LFAME = LfameData()


@dataclass(frozen=True)
class SleepEdfData:
    """Fifth dataset (Q1_pipeline.md v2.5): Sleep-EDF Expanded, Sleep Cassette
    (PhysioNet, ODC-By), first night of every subject: test of the ordering of
    the integration proxy across states in BQI Table 4 (wake > REM > N3).
    Fpz-Cz and Pz-Oz at 100 Hz, R&K hypnograms in 30-s epochs. Gates S0-S2."""
    dataset: str = "sleepedf"
    data_dir: str = os.path.join("data", "sleepedf")
    results_dir: str = os.path.join("outputs", "results", "sleepedf")
    base_url: str = "https://physionet.org/files/sleep-edfx/1.0.0"
    channels: tuple = ("EEG Fpz-Cz", "EEG Pz-Oz")
    epoch_s: float = 30.0
    wake_margin_min: float = 30.0              # wake kept from 30 min before sleep onset to 30 min after the last sleep epoch
    stage_map: tuple = (("Sleep stage W", "W"), ("Sleep stage R", "R"), ("Sleep stage 1", "N1"),
                        ("Sleep stage 2", "N2"), ("Sleep stage 3", "N3"), ("Sleep stage 4", "N3"))
    l_freq: float = 0.5
    h_freq: float = 40.0
    reject_uv: float = 500.0                   # epochs above this peak-to-peak on either channel are dropped
    n_surrogates: int = 20
    min_epochs_per_stage: int = 10             # a subject enters a contrast with >= 10 epochs in both stages
    s0_min_scored: float = 0.90                # scored fraction of the analysed window


SLEEPEDF = SleepEdfData()


@dataclass(frozen=True)
class Gates:
    m0_residual_tol: float = 1e-6
    m0_p2_min_attenuation: float = 1e4
    m0_p2_max_amp_err: float = 0.01
    m0_p5_min_ks_p: float = 0.01
    m0_p5_thin_time_constants: float = 5.0
    m1_ratio_bounds: tuple = (0.5, 2.0)       # RMSE / CRB
    m1_min_fraction: float = 0.8
    m2_analytic_tol: float = CONTROL.analytic_tol


GATES = Gates()

# Theory checks (Sec 4): frequencies (rad/min) for the sinusoidal verification of P2
P2_OMEGAS = (0.05, 0.2, 1.0)
P2_STEP_XI = 2.0
P2_T_END_MIN = 600.0
P5_N_SAMPLES = 2000                           # thinned samples for the KS test, pooled over independent chains
P5_N_CHAINS = 5                               # seeds SEED, SEED+1, ... (a single path can drift for 100s of samples)

# Profile likelihood (Fig. 3): parameters and log-range around the truth
PROFILE_PARAMS = ("k_inh", "k_int", "k_d")
PROFILE_LOG_HALF_RANGE = 0.8
PROFILE_N_GRID = 9


def as_dict() -> dict:
    return {"seed": SEED, "epoch_s": EPOCH_S, "dt_min": DT, "nominal": NOMINAL, "key_params": KEY_PARAMS,
            "target_rel_error": TARGET_REL_ERROR, "reference": asdict(REFERENCE), "structural": asdict(STRUCTURAL),
            "grid": asdict(GRID), "schedule": asdict(SCHEDULE), "control": asdict(CONTROL),
            "sensitivity": asdict(SENSITIVITY), "gates": asdict(GATES), "realdata": asdict(REALDATA),
            "osf": asdict(OSF),
            "theory": {"p2_omegas": P2_OMEGAS, "p2_step_xi": P2_STEP_XI, "p2_t_end_min": P2_T_END_MIN,
                       "p5_n_samples": P5_N_SAMPLES, "p5_n_chains": P5_N_CHAINS},
            "profiles": {"params": PROFILE_PARAMS, "log_half_range": PROFILE_LOG_HALF_RANGE, "n_grid": PROFILE_N_GRID}}


def snapshot(output_dir: str | None) -> str | None:
    """Write config_snapshot.json next to the results (idempotent)."""
    if not output_dir:
        return None
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "config_snapshot.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(as_dict(), f, indent=2, default=str)
    return path


def check_nominal_matches_model() -> None:
    """Fail loudly if StateSpaceDMN defaults drift away from NOMINAL."""
    from bqi.dmn_ode import StateSpaceDMN
    m = StateSpaceDMN()
    bad = {k: (getattr(m, k), v) for k, v in NOMINAL.items() if abs(getattr(m, k) - v) > 1e-12}
    if bad:
        raise RuntimeError(f"model/config.NOMINAL khác StateSpaceDMN mặc định: {bad}")
