"""Generate every figure in figures/ and print the headline numbers.

    python scripts/make_figures.py
"""
import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nvsim import NVParameters, NVModel, experiments as ex, rate_equations as rq  # noqa: E402
from nvsim.model import spin_hamiltonian_3x3  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.bbox": "tight"})
C = ["#1f5fa8", "#d1495b", "#edae49", "#2a9d8f", "#6c4f9c"]
p = NVParameters()
results = {}


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- Fig 1 ----
def fig_levels():
    B = np.linspace(0, 500, 1001)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, D, title in ((ax[0], p.D_gs, "Ground state $^3A_2$"), (ax[1], p.D_es, "Excited state $^3E$ (room T)")):
        for th, ls in ((0, "-"), (5, "--")):
            E = np.array([np.linalg.eigvalsh(spin_hamiltonian_3x3(D, p.gamma_e, b, th)) for b in B])
            for k in range(3):
                a.plot(B, E[:, k] / 1e3, ls, color=C[k], lw=1.4,
                       label=(f"$\\theta$ = {th}°" if k == 0 else None))
        a.axvline(D / p.gamma_e, color="grey", ls=":")
        a.set_xlabel("B (mT)"); a.set_ylabel("Energy / h (GHz)"); a.set_title(title)
        a.legend(loc="upper left")
    ax[0].text(p.gslac_field + 5, -6, f"GSLAC\n{p.gslac_field:.1f} mT", fontsize=9)
    ax[1].text(p.eslac_field + 5, -3.5, f"ESLAC\n{p.eslac_field:.1f} mT", fontsize=9)
    ax[1].set_xlim(0, 200); ax[1].set_ylim(-5, 8)
    Bm = (9200 + p.D_gs) / p.gamma_e
    ax[0].annotate("", xy=(Bm, (p.D_gs - p.gamma_e * Bm) / 1e3), xytext=(Bm, 0),
                   arrowprops=dict(arrowstyle="<->", color="k"))
    ax[0].text(Bm - 140, -4.5, f"9.2 GHz maser\ntransition at {Bm:.0f} mT", fontsize=9)
    fig.suptitle("NV$^-$ spin sublevels vs magnetic field (solid: aligned, dashed: 5° off-axis)")
    save(fig, "fig1_energy_levels.png")
    results["gslac_mT"] = p.gslac_field; results["eslac_mT"] = p.eslac_field
    results["maser_field_mT_for_9p2GHz"] = Bm


# ---------------------------------------------------------------- Fig 2 ----
def fig_odmr():
    f = np.linspace(2550, 3190, 2201)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for i, B in enumerate([0, 2, 5, 10]):
        pl, off = ex.odmr_spectrum(f, p, B=B, beta=0.1, rabi=1.0)
        ax[0].plot(f, pl / off - 0.2 * i, color=C[i], label=f"B = {B} mT")
    ax[0].set_xlabel("Microwave frequency (MHz)"); ax[0].set_ylabel("Normalised PL (offset)")
    ax[0].set_title("CW ODMR, aligned field ($\\beta$ = 0.1, $\\Omega_R$ = 1 MHz)")
    ax[0].legend(loc="upper center", ncol=4, fontsize=8); ax[0].set_ylim(0.2, 1.12)

    f0 = p.D_gs - p.gamma_e * 5
    ff = np.linspace(f0 - 15, f0 + 15, 301)
    pl, off = ex.odmr_spectrum(ff, p, B=5, beta=0.1, rabi=1.0)
    fit = ex.fit_dip(ff, pl, f0)
    ax[1].plot(ff, pl / off, "o", ms=3, color=C[1], label="Lindblad steady state")
    ax[1].plot(ff, ex.lorentzian_dip(ff, fit["A"], fit["contrast"], fit["f0"], fit["fwhm"]) / off,
               "k-", lw=1, label="Lorentzian fit")
    ax[1].set_title(f"$|0\\rangle\\leftrightarrow|-1\\rangle$ at 5 mT: C = {100*fit['contrast']:.1f} %, "
                    f"FWHM = {fit['fwhm']:.2f} MHz", fontsize=9)
    ax[1].set_xlabel("Microwave frequency (MHz)"); ax[1].legend(fontsize=8)
    save(fig, "fig2_cw_odmr.png")
    results["odmr_5mT"] = {"f0_MHz": fit["f0"], "expected_f0_MHz": f0,
                           "contrast": fit["contrast"], "fwhm_MHz": fit["fwhm"]}
    # Zeeman splitting check
    pl, off = ex.odmr_spectrum(f, p, B=10, beta=0.1, rabi=1.0)
    lo = f[f < p.D_gs][np.argmin(pl[f < p.D_gs])]; hi = f[f > p.D_gs][np.argmin(pl[f > p.D_gs])]
    results["zeeman_splitting_10mT_MHz"] = {"simulated": hi - lo, "expected_2gammaB": 2 * p.gamma_e * 10}


# ---------------------------------------------------------------- Fig 3 ----
def fig_power_map():
    betas = np.logspace(-2.3, 0.3, 14)
    rabis = np.logspace(-1, 1.3, 14)
    Cm = np.zeros((len(betas), len(rabis))); Wm = np.zeros_like(Cm); Rm = np.zeros_like(Cm)
    for i, b in enumerate(betas):
        for j, r in enumerate(rabis):
            fit = ex.resonance_line(p, beta=b, rabi=r)
            Cm[i, j], Wm[i, j], Rm[i, j] = fit["contrast"], fit["fwhm"], fit["pl_off"]
    eta = ex.relative_sensitivity(Cm, Wm, Rm)
    eta /= eta.min()
    ib, ir = np.unravel_index(np.argmin(eta), eta.shape)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    X, Y = np.meshgrid(rabis, betas)
    for a, Z, title, cmap, norm in (
            (ax[0], 100 * Cm, "ODMR contrast (%)", "viridis", None),
            (ax[1], Wm, "Linewidth FWHM (MHz)", "magma", matplotlib.colors.LogNorm()),
            (ax[2], eta, "Relative DC sensitivity $\\eta/\\eta_{min}$", "cividis_r",
             matplotlib.colors.LogNorm(vmin=1, vmax=30))):
        pc = a.pcolormesh(X, Y, Z, shading="nearest", cmap=cmap, norm=norm)
        fig.colorbar(pc, ax=a); a.set_xscale("log"); a.set_yscale("log"); a.grid(False)
        a.set_xlabel("MW Rabi frequency $\\Omega_R$ (MHz)"); a.set_ylabel("Optical pump $\\beta$")
        a.set_title(title)
    ax[2].plot(rabis[ir], betas[ib], "r*", ms=14)
    fig.suptitle("CW ODMR trade-off: laser power broadens the line, MW power broadens it too, "
                 "but both are needed for contrast")
    save(fig, "fig3_power_broadening.png")
    results["sensitivity_optimum"] = {"beta": betas[ib], "rabi_MHz": rabis[ir],
                                      "contrast": Cm[ib, ir], "fwhm_MHz": Wm[ib, ir]}
    results["min_linewidth_MHz"] = Wm.min()
    results["T2star_limit_FWHM_MHz"] = 1 / (np.pi * p.T2star)


# ---------------------------------------------------------------- Fig 4 ----
def fig_pumping():
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9))
    betas = np.logspace(-8, 1, 80)
    pol = ex.polarisation_vs_pump(betas, p)
    ax[0].semilogx(betas * p.k_r * 1e6, 100 * pol, color=C[0])
    ax[0].axvline(1e6 / p.T1, color="grey", ls=":"); ax[0].text(1.3e6 / p.T1, 40, "1/$T_1$", fontsize=9)
    ax[0].axhline(100 / 3, color="grey", ls="--", lw=0.8)
    ax[0].set_xlabel("Optical pump rate per NV (s$^{-1}$)"); ax[0].set_ylabel("$m_s=0$ population (%)")
    ax[0].set_title("Steady-state polarisation")

    t = np.linspace(0, 3, 601)
    for b, c in ((0.03, C[2]), (0.3, C[1]), (3.0, C[0])):
        polt, _ = ex.polarisation_dynamics(t, p, beta=b)
        ax[1].plot(t, 100 * polt, color=c, label=f"$\\beta$ = {b}")
    ax[1].set_xlabel("Time after laser on ($\\mu$s)"); ax[1].set_ylabel("$m_s=0$ fraction of ground (%)")
    ax[1].set_title("Optical pumping dynamics"); ax[1].legend(fontsize=8)

    t = np.linspace(0, 2, 1001)
    tr = ex.pl_transients(t, p, beta=1.0)
    ax[2].plot(t * 1e3, tr["ms=0"], color=C[0], label="start in $m_s=0$")
    ax[2].plot(t * 1e3, tr["ms=-1"], color=C[1], label="start in $m_s=-1$")
    ax[2].axvspan(0, 300, color="grey", alpha=0.15, label="readout window")
    cr = ex.readout_contrast(p, beta=1.0)
    ax[2].set_xlabel("Time after laser on (ns)"); ax[2].set_ylabel("PL rate (photons / $\\mu$s)")
    ax[2].set_title(f"Spin readout: contrast {100*cr:.0f} % in 300 ns"); ax[2].legend(fontsize=8)

    # sensitivity of polarisation to the (debated) singlet branching ratio
    ratios = np.linspace(0.2, 0.9, 30)
    ktot = p.k_S_g0 + 2 * p.k_S_g1
    pols = []
    for r in ratios:
        q = p.with_(k_S_g0=r * ktot, k_S_g1=(1 - r) * ktot / 2)
        m = NVModel(q, beta=1.0, frame="lab")
        pols.append(m.ground_polarisation(m.steady_state()))
    ax[3].plot(ratios, 100 * np.array(pols), color=C[3])
    r0 = p.k_S_g0 / ktot
    ax[3].plot(r0, 100 * ex.polarisation_vs_pump([1.0], p)[0], "ko")
    ax[3].text(r0 + 0.02, 100 * ex.polarisation_vs_pump([1.0], p)[0] - 4, "Tetienne 2012", fontsize=8)
    ax[3].set_xlabel("Singlet branching ratio to $m_s=0$"); ax[3].set_ylabel("$m_s=0$ population (%)")
    ax[3].set_title("Sensitivity to singlet decay")
    save(fig, "fig4_optical_pumping.png")
    results["polarisation_saturated"] = float(pol[-1])
    results["readout_contrast_300ns"] = cr


# ---------------------------------------------------------------- Fig 5 ----
def fig_rabi():
    taus = np.linspace(0, 1.5, 151)
    tf = np.linspace(0, 1.5, 1500)
    cases = ((5.0, 0.0), (5.0, 4.0), (2.0, 0.0))
    fig, ax = plt.subplots(len(cases), 1, figsize=(8, 6.5), sharex=True)
    out = {}
    for a, (rabi, det), c in zip(ax, cases, C):
        s = ex.rabi_experiment(taus, p, rabi=rabi, detuning=det)
        fit = ex.fit_rabi(taus, s)
        expected = np.sqrt(rabi ** 2 + det ** 2)
        model = ex.rabi_model(tf, *fit["params"])
        a.plot(taus * 1e3, s / s[0], "o", ms=3, color=c, label="simulated sequence")
        a.plot(tf * 1e3, model / s[0], "k-", lw=0.8, label="damped-cosine fit")
        a.set_title(f"$\\Omega_R$ = {rabi} MHz, detuning $\\delta$ = {det} MHz:  fitted {fit['freq']:.3f} MHz, "
                    f"expected $\\sqrt{{\\Omega_R^2+\\delta^2}}$ = {expected:.3f} MHz", fontsize=9)
        a.set_ylabel("PL (norm.)")
        out[f"rabi{rabi}_det{det}"] = {"fit_MHz": fit["freq"], "expected_MHz": expected}
    ax[0].legend(fontsize=8, loc="lower right")
    ax[-1].set_xlabel("MW pulse length $\\tau$ (ns)")
    fig.suptitle("Pulsed ODMR: laser init -> MW pulse -> 300 ns laser readout")
    fig.tight_layout()
    save(fig, "fig5_rabi.png")
    results["rabi"] = out


# ---------------------------------------------------------------- Fig 6 ----
def fig_misalignment():
    B = np.linspace(0, 200, 401)
    Bs = np.linspace(0, 200, 21)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ref = ex.pl_vs_field([0.0], 0, p)[0]
    maxdev = 0.0
    for th, c in zip((0, 1, 5, 20, 60), C):
        pl = ex.pl_vs_field(B, th, p) / ref
        ax.plot(B, pl, color=c, label=f"$\\theta$ = {th}°")
        r = np.array([rq.steady_state(p, b, th, 0.1)[1] for b in Bs]) / ref
        ax.plot(Bs, r, "o", mfc="none", color=c, ms=5)
        maxdev = max(maxdev, np.max(np.abs(np.interp(Bs, B, pl) - r)))
    ax.axvline(p.eslac_field, color="grey", ls=":"); ax.axvline(p.gslac_field, color="grey", ls=":")
    ax.text(p.eslac_field + 1, 0.62, "ESLAC"); ax.text(p.gslac_field + 1, 0.62, "GSLAC")
    ax.set_xlabel("|B| (mT)"); ax.set_ylabel("PL / PL(B=0)")
    ax.set_title("Off-axis fields mix spin states and quench PL\n(lines: Lindblad; circles: Tetienne rate equations)")
    ax.legend(fontsize=8, loc="lower left"); ax.set_ylim(0.6, 1.03)
    save(fig, "fig6_field_misalignment.png")
    results["max_lindblad_vs_rate_eq_PL_diff"] = maxdev
    results["PL_at_100mT_60deg"] = float(ex.pl_vs_field([100.0], 60, p)[0] / ref)


# ---------------------------------------------------------------- Fig 7 ----
def fig_maser():
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    B = np.linspace(0, 500, 501)
    fr = p.D_gs - p.gamma_e * B
    ax[0].plot(B, np.abs(fr) / 1e3, color=C[0])
    ax[0].axvspan(p.gslac_field, 500, color=C[3], alpha=0.12, label="$|0\\rangle$ above $|-1\\rangle$: inverted")
    Bm = (9200 + p.D_gs) / p.gamma_e
    ax[0].plot(Bm, 9.2, "r*", ms=12, label=f"9.2 GHz at {Bm:.0f} mT")
    ax[0].set_xlabel("B along N-V axis (mT)"); ax[0].set_ylabel("$|0\\rangle\\leftrightarrow|-1\\rangle$ (GHz)")
    ax[0].set_title("Maser transition frequency"); ax[0].legend(fontsize=8)

    rates = np.logspace(0, 7, 60)     # pump rate per NV in s^-1
    for T1, c in ((5000.0, C[0]), (1000.0, C[1]), (200.0, C[2])):
        q = p.with_(T1=T1)
        inv = [ex.maser_transition(q, B=Bm, beta=r * 1e-6 / p.k_r)["norm_inversion"] for r in rates]
        ax[1].semilogx(rates, inv, color=c, label=f"$T_1$ = {T1/1000:g} ms")
    ax[1].set_xlabel("Optical pump rate per NV (s$^{-1}$)")
    ax[1].set_ylabel("$(n_{up}-n_{low})/(n_{up}+n_{low})$")
    ax[1].set_title(f"Inversion at {Bm:.0f} mT vs pump rate"); ax[1].legend(fontsize=8)

    th = np.linspace(0, 20, 81)
    for Bx, c in ((150.0, C[3]), (Bm, C[0]), (1000.0, C[4])):
        inv = [ex.maser_transition(p, B=Bx, theta=t, beta=0.01)["norm_inversion"] for t in th]
        ax[2].plot(th, inv, color=c, label=f"B = {Bx:.0f} mT")
    ax[2].set_xlabel("Field misalignment $\\theta$ (deg)"); ax[2].set_ylabel("Normalised inversion")
    ax[2].set_title("Alignment tolerance of the gain medium"); ax[2].legend(fontsize=8)
    save(fig, "fig7_maser_inversion.png")
    r_half = None
    inv5 = np.array([ex.maser_transition(p, B=Bm, beta=r * 1e-6 / p.k_r)["norm_inversion"] for r in rates])
    r_half = float(np.interp(inv5[-1] / 2, inv5, rates))
    results["maser"] = {
        "field_mT": Bm,
        "norm_inversion_saturated": float(inv5[-1]),
        "pump_rate_for_half_inversion_s-1_T1_5ms": r_half,
        "norm_inversion_at_5deg": ex.maser_transition(p, B=Bm, theta=5, beta=0.01)["norm_inversion"],
        "norm_inversion_at_10deg": ex.maser_transition(p, B=Bm, theta=10, beta=0.01)["norm_inversion"],
    }


if __name__ == "__main__":
    t0 = time.time()
    for f in (fig_levels, fig_odmr, fig_power_map, fig_pumping, fig_rabi, fig_misalignment, fig_maser):
        f()
    (ROOT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))
    print(f"done in {time.time()-t0:.1f} s")
