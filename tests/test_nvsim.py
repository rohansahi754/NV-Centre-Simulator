"""Validation tests: run with `pytest -q` from the repository root."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from nvsim import NVParameters, NVModel, experiments as ex, rate_equations as rq  # noqa: E402
from nvsim.model import SX3, SY3, SZ3, GROUND, G0, GM, trajectory, thermal_ground_state  # noqa: E402

P = NVParameters()


# ---------------------------------------------------------- operators ----
def test_spin1_commutation():
    """[Sx, Sy] = i Sz and S^2 = s(s+1) = 2 for the hand-built spin-1 matrices."""
    assert np.allclose(SX3 @ SY3 - SY3 @ SX3, 1j * SZ3)
    S2 = SX3 @ SX3 + SY3 @ SY3 + SZ3 @ SZ3
    assert np.allclose(S2, 2 * np.eye(3))


# ------------------------------------------------------- solver checks ----
@pytest.mark.parametrize("frame,kw", [("rotating", dict(B=5, rabi=2, f_mw=2730)),
                                      ("lab", dict(B=80, theta=10))])
def test_steady_state_matches_qutip(frame, kw):
    m = NVModel(P, beta=0.3, frame=frame, **kw)
    assert np.allclose(m.steady_state(), m.steady_state_qutip().full(), atol=1e-10)


def test_density_matrix_physical():
    m = NVModel(P, B=5, beta=0.5, rabi=3, f_mw=2735)
    rho = m.steady_state()
    assert np.isclose(np.trace(rho).real, 1.0)
    assert np.allclose(rho, rho.conj().T)
    assert np.linalg.eigvalsh(rho).min() > -1e-12


def test_trace_preserved_in_time():
    m = NVModel(P, beta=1.0, frame="lab", B=30, theta=20)
    rhos = trajectory(m.liouvillian(), thermal_ground_state(), np.linspace(0, 2, 50))
    assert max(abs(np.trace(r).real - 1) for r in rhos) < 1e-10


# ------------------------------------------------------- independent model -
def test_lindblad_equals_rate_equations_for_aligned_field():
    """With B along the N-V axis there is no spin mixing, so populations obey
    classical rate equations exactly."""
    for B in (0.0, 30.0, 300.0):
        m = NVModel(P, B=B, beta=0.2, frame="lab")
        rho = m.steady_state()
        n, pl, _ = rq.steady_state(P, B, 0.0, 0.2)
        assert np.isclose(m.pl_rate(rho), pl, rtol=1e-9)
        assert np.isclose(m.ground_polarisation(rho), n[np.argmax(np.abs(rq.eigenbasis(P, B, 0)[0, :3]))] /
                          n[:3].sum(), rtol=1e-9)


def test_lindblad_close_to_rate_equations_off_axis():
    """Off axis, the rate model neglects coherences; agreement within 2 %."""
    for B, th in ((20, 60), (51, 5), (150, 20)):
        m = NVModel(P, B=B, theta=th, beta=0.1, frame="lab")
        _, pl, _ = rq.steady_state(P, B, th, 0.1)
        assert abs(m.pl_rate(m.steady_state()) / pl - 1) < 0.02


# ---------------------------------------------------------------- ODMR ----
def test_zero_field_resonance_at_D():
    f = np.linspace(2860, 2880, 401)
    pl, _ = ex.odmr_spectrum(f, P, B=0, beta=0.1, rabi=1)
    assert abs(f[np.argmin(pl)] - P.D_gs) < 0.1


def test_zeeman_splitting():
    B = 10.0
    for sign in (+1, -1):
        f0 = P.D_gs + sign * P.gamma_e * B
        fit = ex.fit_dip(np.linspace(f0 - 15, f0 + 15, 301),
                         ex.odmr_spectrum(np.linspace(f0 - 15, f0 + 15, 301), P, B=B, beta=0.1, rabi=1)[0], f0)
        assert abs(fit["f0"] - f0) < 0.01


def test_low_power_linewidth_approaches_T2star_limit():
    """As laser and MW powers -> 0 the FWHM -> 1/(pi T2*).

    The MW drive must also be far below saturation, (2 pi Omega)^2 << Gamma_1 Gamma_2,
    where Gamma_1 is the (tiny) optical repolarisation rate - otherwise the
    line is power broadened even though both powers look 'small'.
    """
    fit = ex.resonance_line(P, beta=1e-4, rabi=1e-3, span=6)
    assert np.isclose(fit["fwhm"], 1 / (np.pi * P.T2star), rtol=0.05)


def test_power_broadening_monotonic():
    w = [ex.resonance_line(P, beta=0.1, rabi=r)["fwhm"] for r in (0.5, 2, 8)]
    assert w[0] < w[1] < w[2]


def test_no_contrast_without_microwaves():
    pl, off = ex.odmr_spectrum(np.linspace(2700, 2760, 7), P, B=5, beta=0.1, rabi=0.0)
    assert np.allclose(pl, off)


# ------------------------------------------------------------ pumping ----
def test_polarisation_limits():
    pol = ex.polarisation_vs_pump([1e-9, 1.0], P)
    assert np.isclose(pol[0], 1 / 3, atol=1e-3)      # no laser -> thermal
    assert pol[1] > 0.6                               # laser -> polarised into ms=0


def test_readout_contrast_positive():
    """ms=+-1 is darker than ms=0 (spin-dependent intersystem crossing)."""
    c = ex.readout_contrast(P, beta=1.0)
    assert 0.2 < c < 0.7


def test_no_polarisation_if_isc_is_spin_independent():
    q = P.with_(k_e0_S=40.0, k_e1_S=40.0, k_S_g0=2.0, k_S_g1=2.0)
    assert np.isclose(ex.polarisation_vs_pump([1.0], q)[0], 1 / 3, atol=1e-6)


# --------------------------------------------------------------- Rabi ----
@pytest.mark.parametrize("rabi,det", [(5.0, 0.0), (2.0, 0.0), (5.0, 4.0)])
def test_rabi_frequency(rabi, det):
    taus = np.linspace(0, 1.5, 151)
    fit = ex.fit_rabi(taus, ex.rabi_experiment(taus, P, rabi=rabi, detuning=det))
    assert np.isclose(fit["freq"], np.hypot(rabi, det), rtol=0.01)


# -------------------------------------------------------------- field ----
def test_aligned_field_does_not_change_pl():
    pl = ex.pl_vs_field([0, 51, 102, 300], 0.0, P)
    assert np.allclose(pl, pl[0])


def test_lac_dips_for_small_misalignment():
    B = np.linspace(30, 130, 201)
    pl = ex.pl_vs_field(B, 1.0, P)
    lo, hi = B < 75, B >= 75
    assert abs(B[lo][np.argmin(pl[lo])] - P.eslac_field) < 2
    assert abs(B[hi][np.argmin(pl[hi])] - P.gslac_field) < 2


# -------------------------------------------------------------- maser ----
def test_maser_frequency_and_inversion():
    Bm = (9200 + P.D_gs) / P.gamma_e
    r = ex.maser_transition(P, B=Bm, beta=0.01)
    assert np.isclose(r["frequency"], 9200, atol=1e-6)
    assert r["upper_is_ms0"] and r["inversion"] > 0


def test_no_inversion_below_gslac():
    r = ex.maser_transition(P, B=50.0, beta=0.01)
    assert not r["upper_is_ms0"] and r["inversion"] < 0      # absorptive, not gain


def test_misalignment_reduces_inversion():
    Bm = (9200 + P.D_gs) / P.gamma_e
    inv = [ex.maser_transition(P, B=Bm, theta=t, beta=0.01)["norm_inversion"] for t in (0, 5, 10)]
    assert inv[0] > inv[1] > inv[2] > 0
