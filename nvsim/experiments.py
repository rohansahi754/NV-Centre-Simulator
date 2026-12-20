"""Simulated experiments built on NVModel."""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from .model import (NVModel, steady_state_from_liouvillian, trajectory, evolve,
                    thermal_ground_state, pure_state, G0, GP, GM, EXCITED)
from .parameters import NVParameters


# ----------------------------------------------------------------- CW ODMR --
def odmr_spectrum(freqs, params=None, *, B=0.0, beta=0.1, rabi=1.0):
    """Continuous-wave ODMR: steady-state PL vs microwave frequency.

    Returns (pl, pl_off) where pl_off is the PL with the microwaves off.
    The Liouvillian is affine in f_mw, L(f) = L0 + f * L1, so it is built
    twice and reused for every frequency point.
    """
    p = params or NVParameters()
    m0 = NVModel(p, B=B, beta=beta, rabi=rabi, f_mw=0.0)
    m1 = NVModel(p, B=B, beta=beta, rabi=rabi, f_mw=1.0)
    L0 = m0.liouvillian()
    L1 = m1.liouvillian() - L0
    pl = np.array([m0.pl_rate(steady_state_from_liouvillian(L0 + f * L1)) for f in freqs])
    off = NVModel(p, B=B, beta=beta, rabi=0.0)
    pl_off = off.pl_rate(off.steady_state())
    return pl, pl_off


def lorentzian_dip(f, A, C, f0, fwhm):
    return A * (1 - C * (fwhm / 2) ** 2 / ((f - f0) ** 2 + (fwhm / 2) ** 2))


def fit_dip(freqs, pl, f0_guess):
    """Fit a single Lorentzian dip; returns dict(contrast, fwhm, f0)."""
    A0 = pl.max()
    C0 = 1 - pl.min() / A0
    popt, _ = curve_fit(lorentzian_dip, freqs, pl, p0=[A0, C0, f0_guess, 2.0], maxfev=20000)
    return {"A": popt[0], "contrast": popt[1], "f0": popt[2], "fwhm": abs(popt[3])}


def resonance_line(params=None, *, beta, rabi, B=5.0, span=None, n=161):
    """Contrast, linewidth and PL of the |0> <-> |-1> line for one (beta, rabi)."""
    p = params or NVParameters()
    f0 = p.D_gs - p.gamma_e * B
    if span is None:
        span = 12 * (rabi + beta * p.k_r * 0.3 + 1.0 / p.T2star)  # generous window
    f = np.linspace(f0 - span / 2, f0 + span / 2, n)
    pl, pl_off = odmr_spectrum(f, p, B=B, beta=beta, rabi=rabi)
    fit = fit_dip(f, pl, f0)
    fit["pl_off"] = pl_off
    return fit


def relative_sensitivity(contrast, fwhm, pl_rate):
    """Shot-noise-limited DC sensitivity, eta ~ fwhm / (C sqrt(R)) (arb. units).

    Prefactor 4/(3 sqrt 3) * h/(g mu_B) for a Lorentzian is the same for every
    point, so only relative values are meaningful (Dreau et al. PRB 2011).
    """
    return fwhm / (contrast * np.sqrt(pl_rate))


# ------------------------------------------------------ optical pumping ----
def polarisation_vs_pump(betas, params=None):
    p = params or NVParameters()
    out = []
    for b in betas:
        m = NVModel(p, beta=b, frame="lab")
        out.append(m.ground_polarisation(m.steady_state()))
    return np.array(out)


def polarisation_dynamics(times, params=None, *, beta=1.0):
    """Laser switched on at t=0 on an unpolarised ground state."""
    p = params or NVParameters()
    m = NVModel(p, beta=beta, frame="lab")
    rhos = trajectory(m.liouvillian(), thermal_ground_state(), times)
    pol = np.array([m.ground_polarisation(r) if np.real(r[[G0, GP, GM], [G0, GP, GM]]).sum() > 1e-9
                    else np.nan for r in rhos])
    pops = np.array([m.populations(r) for r in rhos])
    return pol, pops


def pl_transients(times, params=None, *, beta=1.0):
    """PL(t) after the laser is switched on, starting in |0> or in |-1>.

    This spin-dependent transient is how the NV spin is read out.
    """
    p = params or NVModel().p
    m = NVModel(p, beta=beta, frame="lab")
    L = m.liouvillian()
    out = {}
    for name, i in (("ms=0", G0), ("ms=-1", GM)):
        out[name] = np.array([m.pl_rate(r) for r in trajectory(L, pure_state(i), times)])
    return out


def readout_contrast(params=None, *, beta=1.0, window=0.3, dt=0.002):
    t = np.arange(0, window, dt)
    tr = pl_transients(t, params, beta=beta)
    s0, s1 = np.trapezoid(tr["ms=0"], t), np.trapezoid(tr["ms=-1"], t)
    return 1 - s1 / s0


# ------------------------------------------------------------- pulsed ----
def rabi_experiment(taus, params=None, *, B=5.0, rabi=5.0, beta=1.0,
                    init_time=5.0, wait=1.0, window=0.3, dt=0.002, detuning=0.0):
    """Pulsed ODMR / Rabi sequence on the |0> <-> |-1> transition.

    laser (init_time) -> dark wait (singlet empties) -> MW pulse tau -> laser
    readout; signal = photons in the first ``window`` us of the readout pulse.
    """
    p = params or NVParameters()
    f_res = p.D_gs - p.gamma_e * B + detuning
    laser = NVModel(p, B=B, beta=beta, rabi=0.0, f_mw=f_res).liouvillian(laser=True)
    dark = NVModel(p, B=B, beta=beta, rabi=0.0, f_mw=f_res).liouvillian(laser=False)
    mw_model = NVModel(p, B=B, beta=beta, rabi=rabi, f_mw=f_res)
    mw = mw_model.liouvillian(laser=False)

    rho = evolve(laser, thermal_ground_state(), init_time)
    rho = evolve(dark, rho, wait)
    t = np.arange(0, window, dt)
    signal = []
    for tau in taus:
        r = evolve(mw, rho, tau) if tau > 0 else rho
        pl = [mw_model.pl_rate(x) for x in trajectory(laser, r, t)]
        signal.append(np.trapezoid(pl, t))
    return np.array(signal)


def rabi_model(t, a, f, T, c, b, Tb):
    """Damped Rabi oscillation plus a slowly relaxing offset.

    Off resonance the time-averaged population of the driven level differs
    from its long-time value, so the mean signal drifts on its own timescale.
    """
    return c + a * np.cos(2 * np.pi * f * t) * np.exp(-t / T) + b * np.exp(-t / Tb)


def fit_rabi(taus, signal):
    a0 = (signal.max() - signal.min()) / 2
    spec = np.abs(np.fft.rfft(signal - signal.mean()))          # FFT frequency guess
    fr = np.fft.rfftfreq(len(taus), taus[1] - taus[0])
    f0 = fr[np.argmax(spec[1:]) + 1]
    p0 = [a0, f0, 2.0, signal.mean(), 0.0, 1.0]
    popt, _ = curve_fit(rabi_model, taus, signal, p0=p0, maxfev=40000,
                        bounds=([-np.inf, 0, 1e-3, -np.inf, -np.inf, 1e-3],
                                [np.inf, np.inf, 1e3, np.inf, np.inf, 1e3]))
    return {"amplitude": popt[0], "freq": popt[1], "T_decay": popt[2], "offset": popt[3],
            "params": popt}


# ------------------------------------------------ field dependence ----
def pl_vs_field(fields, theta, params=None, *, beta=0.1):
    """Steady-state PL vs field magnitude at fixed angle (lab frame, no MW)."""
    p = params or NVParameters()
    out = []
    for B in fields:
        m = NVModel(p, B=B, theta=theta, beta=beta, frame="lab")
        out.append(m.pl_rate(m.steady_state()))
    return np.array(out)


# ----------------------------------------------------------- maser ----
def maser_transition(params=None, *, B, theta=0.0, beta=0.01):
    """Population inversion on the |0> <-> |-1> transition above the GSLAC.

    Above B = D/gamma (~102 mT, aligned field) the |-1> level drops below |0>,
    so optical pumping into |0> inverts the |0> -> |-1> microwave transition.
    This is the gain mechanism of the CW diamond maser (Breeze et al. 2018).

    Returns dict: frequency (MHz), p_upper, p_lower, inversion (p_up - p_low),
    normalised inversion (p_up - p_low)/(p_up + p_low).
    """
    p = params or NVParameters()
    m = NVModel(p, B=B, theta=theta, beta=beta, frame="lab")
    rho = m.steady_state()
    E, pops, W = m.ground_eigen_populations(rho)
    # identify eigenstates by overlap with |0> (row 0) and |-1> (row 2)
    i0 = int(np.argmax(W[0])); im = int(np.argmax(W[2]))
    up, lo = (i0, im) if E[i0] > E[im] else (im, i0)
    inv = pops[up] - pops[lo]
    return {"frequency": E[up] - E[lo], "p_upper": pops[up], "p_lower": pops[lo],
            "inversion": inv, "norm_inversion": inv / (pops[up] + pops[lo]),
            "upper_is_ms0": up == i0}
