import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bqi.dmn_ode import StateSpaceDMN
from eeg.model_fit import fit, kalman_loglik, kalman_loglik_dense, kalman_loglik_irregular


def test_sequential_kalman_matches_joint_update():
    m = StateSpaceDMN()
    sess = [m.simulate(120, 1 / 6, probe_every=10, seed=s) for s in range(3)]
    sess[0]["y"][7, 1] = np.nan
    sess[1]["y"][3, :] = np.nan
    assert abs(kalman_loglik(m, sess, 1 / 6) - kalman_loglik_dense(m, sess, 1 / 6)) < 1e-8


def test_true_parameters_beat_wrong_ones():
    m = StateSpaceDMN()
    sess = [m.simulate(270, 1 / 6, probe_every=12, seed=s) for s in range(6)]
    ll_true = kalman_loglik(m, sess, 1 / 6)
    for wrong in (dict(alpha=0.5), dict(beta=4.0), dict(A0=0.1), dict(k_inh=2.0)):
        assert kalman_loglik(m.with_params(**wrong), sess, 1 / 6) < ll_true


def test_fit_handles_overflow_in_line_search():
    """Unconstrained L-BFGS-B must recover cleanly if an objective evaluation hits OverflowError."""
    m = StateSpaceDMN()
    sim = m.simulate(60, 1 / 6, probe_every=10, seed=0)
    pidx = np.flatnonzero(np.isfinite(sim["rating"]))
    sess = [{"t": sim["t"], "y": sim["y"], "t_probe": sim["t"][pidx], "rating": sim["rating"][pidx]}]

    def exploding_loglik(model, sessions, dt=None):
        if model.sigma_Phi > 1e150:
            _ = model.sigma_Phi ** 2  # triggers OverflowError as in discretize_many
        return kalman_loglik_irregular(model, sessions, dt)

    # First call forces an initial huge step? Test directly via nll wrapper by starting from an
    # overflowing sigma_Phi and also verifying fit recovers from a normal start when probe explodes.
    r = fit(sess, 1 / 6, init=m, names=["sigma_Phi"], n_starts=1, loglik=exploding_loglik)
    assert np.isfinite(r["loglik"])
    r_bad_start = fit(sess, 1 / 6, init=m.with_params(sigma_Phi=1e200), names=["sigma_Phi"],
                      n_starts=1, loglik=exploding_loglik)
    assert r_bad_start["loglik"] == -1e12
