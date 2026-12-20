"""Seven-level Lindblad model of the NV- centre.

Basis (index : label)
    0 : |g, 0>      1 : |g, +1>     2 : |g, -1>      ground-state triplet 3A2
    3 : |e, 0>      4 : |e, +1>     5 : |e, -1>      excited-state triplet 3E
    6 : |S>                                          metastable singlet (lumped)

Spin labels refer to the zero-field (S_z, along the N-V axis) basis.
Optical transitions are spin-conserving in that basis; any spin mixing comes
from the Hamiltonian (e.g. an off-axis magnetic field), exactly as in the
seven-level model of Tetienne et al. (2012).

Two frames are provided:

* ``frame="lab"``      - full static Hamiltonian with an arbitrary field angle,
                          no microwave drive. Used for field-dependent
                          photodynamics and the maser-inversion calculation.
* ``frame="rotating"`` - frame rotating at the microwave frequency, rotating-
                          wave approximation, axial field only. Used for ODMR
                          and Rabi oscillations.

The master equation is
    d rho/dt = -i [H, rho] + sum_k ( L_k rho L_k^+ - 1/2 {L_k^+ L_k, rho} )
with H in angular units (2*pi*MHz) and time in microseconds.
"""
from __future__ import annotations

import numpy as np
import qutip as qt
from scipy.linalg import expm

from .parameters import NVParameters

N = 7
G0, GP, GM, E0, EP, EM, S = range(N)
GROUND = (G0, GP, GM)
EXCITED = (E0, EP, EM)
LABELS = ["g0", "g+1", "g-1", "e0", "e+1", "e-1", "S"]
TWO_PI = 2 * np.pi


def ket(i: int) -> qt.Qobj:
    return qt.basis(N, i)


def proj(i: int) -> qt.Qobj:
    return ket(i) * ket(i).dag()


def op(i: int, j: int) -> qt.Qobj:
    """|i><j|"""
    return ket(i) * ket(j).dag()


# Spin-1 operators in the (0, +1, -1) ordering used above -------------------
_s = 1 / np.sqrt(2)
SZ3 = np.diag([0.0, 1.0, -1.0])
SX3 = np.array([[0, _s, _s], [_s, 0, 0], [_s, 0, 0]], dtype=complex)
SY3 = np.array([[0, 1j * _s, -1j * _s], [-1j * _s, 0, 0], [1j * _s, 0, 0]], dtype=complex)
# check: SY3 is Hermitian, and [Sx, Sy] = i Sz holds (tested in tests/).


def spin_hamiltonian_3x3(D: float, gamma: float, B: float, theta_deg: float) -> np.ndarray:
    """Spin-1 Hamiltonian D Sz^2 + gamma B (cos t Sz + sin t Sx), in MHz (not angular)."""
    th = np.deg2rad(theta_deg)
    return D * SZ3 @ SZ3 + gamma * B * (np.cos(th) * SZ3 + np.sin(th) * SX3)


class NVModel:
    """Build and solve the NV- master equation.

    Parameters
    ----------
    params : NVParameters
    B : float            magnetic field magnitude (mT)
    theta : float        angle between field and N-V axis (degrees). Lab frame only.
    beta : float         optical pumping parameter; pump rate = beta * k_r
    rabi : float         microwave Rabi frequency (MHz). Rotating frame only.
    f_mw : float         microwave frequency (MHz). Rotating frame only.
    frame : "lab" | "rotating"
    """

    def __init__(self, params: NVParameters | None = None, *, B: float = 0.0,
                 theta: float = 0.0, beta: float = 0.1, rabi: float = 0.0,
                 f_mw: float = 2870.0, frame: str = "rotating"):
        self.p = params or NVParameters()
        self.B, self.theta, self.beta = B, theta, beta
        self.rabi, self.f_mw, self.frame = rabi, f_mw, frame
        if frame not in ("lab", "rotating"):
            raise ValueError("frame must be 'lab' or 'rotating'")
        if frame == "rotating" and abs(theta) > 0:
            raise ValueError("rotating frame assumes an axial field (theta = 0)")

    # ------------------------------------------------------------------ H ----
    def hamiltonian(self) -> qt.Qobj:
        """Hamiltonian in angular units (rad / us)."""
        p = self.p
        H = np.zeros((N, N), dtype=complex)
        if self.frame == "lab":
            H[:3, :3] = spin_hamiltonian_3x3(p.D_gs, p.gamma_e, self.B, self.theta)
            H[3:6, 3:6] = spin_hamiltonian_3x3(p.D_es, p.gamma_e, self.B, self.theta)
        else:
            # Frame rotating at f_mw for every |+-1> level (ground AND excited,
            # so the spin-conserving optical jump operators stay time-independent).
            zb = p.gamma_e * self.B
            H[GP, GP] = p.D_gs - self.f_mw + zb
            H[GM, GM] = p.D_gs - self.f_mw - zb
            H[EP, EP] = p.D_es - self.f_mw + zb
            H[EM, EM] = p.D_es - self.f_mw - zb
            # Linearly polarised MW field perpendicular to the N-V axis, RWA.
            # Coupling Omega/2 on each |0> <-> |+-1> transition gives a
            # resonant Rabi frequency Omega for an isolated transition.
            for m in (GP, GM):
                H[G0, m] = H[m, G0] = self.rabi / 2
        return qt.Qobj(TWO_PI * H)

    # ------------------------------------------------------------ c_ops ----
    def collapse_operators(self, laser: bool = True) -> list[qt.Qobj]:
        p = self.p
        c = []
        pump = self.beta * p.k_r if laser else 0.0
        for g, e in zip(GROUND, EXCITED):
            c.append(np.sqrt(p.k_r) * op(g, e))                 # radiative decay
            if pump > 0:
                c.append(np.sqrt(pump) * op(e, g))              # optical pumping
        c.append(np.sqrt(p.k_e0_S) * op(S, E0))                 # ISC from ms=0
        c.append(np.sqrt(p.k_e1_S) * op(S, EP))                 # ISC from ms=+1
        c.append(np.sqrt(p.k_e1_S) * op(S, EM))                 # ISC from ms=-1
        c.append(np.sqrt(p.k_S_g0) * op(G0, S))                 # singlet -> ms=0
        c.append(np.sqrt(p.k_S_g1) * op(GP, S))                 # singlet -> ms=+1
        c.append(np.sqrt(p.k_S_g1) * op(GM, S))                 # singlet -> ms=-1
        # ground-state spin-lattice relaxation (each |0> <-> |+-1> at 1/T1)
        g1 = 1.0 / p.T1
        for m in (GP, GM):
            c.append(np.sqrt(g1) * op(G0, m))
            c.append(np.sqrt(g1) * op(m, G0))
        # pure dephasing: rho_{0,+-1} decays at 1/T2*
        gphi = 2.0 / p.T2star
        for m in (GP, GM):
            c.append(np.sqrt(gphi) * proj(m))
        return c

    # ----------------------------------------------------- Liouvillian ----
    def liouvillian(self, laser: bool = True) -> np.ndarray:
        return qt.liouvillian(self.hamiltonian(), self.collapse_operators(laser)).full()

    # ---------------------------------------------------------- solvers ----
    def steady_state(self) -> np.ndarray:
        """Steady-state density matrix (7x7 numpy array)."""
        return steady_state_from_liouvillian(self.liouvillian(laser=True))

    def steady_state_qutip(self) -> qt.Qobj:
        """Reference solution using qutip.steadystate (used in tests)."""
        return qt.steadystate(self.hamiltonian(), self.collapse_operators())

    # -------------------------------------------------------- observables --
    def pl_rate(self, rho: np.ndarray) -> float:
        """Photon emission rate (photons / us) = k_r * excited-state population."""
        return self.p.k_r * float(np.real(sum(rho[i, i] for i in EXCITED)))

    @staticmethod
    def populations(rho: np.ndarray) -> np.ndarray:
        return np.real(np.diag(rho))

    @staticmethod
    def ground_polarisation(rho: np.ndarray) -> float:
        """Fraction of the ground-state population in ms = 0."""
        pop = np.real(np.diag(rho))
        return pop[G0] / pop[list(GROUND)].sum()

    def ground_eigen_populations(self, rho: np.ndarray):
        """Populations of the ground-state *energy eigenstates* (lab frame).

        Returns (energies_MHz, populations, overlap_with_Sz_basis) sorted by
        energy.  Needed when an off-axis field mixes the Sz states.
        """
        Hg = spin_hamiltonian_3x3(self.p.D_gs, self.p.gamma_e, self.B, self.theta)
        E, V = np.linalg.eigh(Hg)
        rg = rho[:3, :3]
        pops = np.real(np.einsum("ik,ij,jk->k", V.conj(), rg, V))
        return E, pops, np.abs(V) ** 2


# ---------------------------------------------------------------------------
# Fast linear-algebra helpers (7 levels -> 49x49 Liouvillian)
# ---------------------------------------------------------------------------
def _vec(rho: np.ndarray) -> np.ndarray:
    return rho.reshape(-1, order="F")            # QuTiP uses column stacking


def _unvec(v: np.ndarray) -> np.ndarray:
    return v.reshape(N, N, order="F")


_TRACE_ROW = _vec(np.eye(N)).conj()


def steady_state_from_liouvillian(L: np.ndarray) -> np.ndarray:
    """Solve L vec(rho) = 0 subject to Tr(rho) = 1."""
    A = L.copy()
    b = np.zeros(N * N, dtype=complex)
    A[0, :] = _TRACE_ROW                          # replace one equation by the trace
    b[0] = 1.0
    rho = _unvec(np.linalg.solve(A, b))
    return 0.5 * (rho + rho.conj().T)


def evolve(L: np.ndarray, rho0: np.ndarray, t: float) -> np.ndarray:
    """rho(t) = exp(L t) rho0."""
    return _unvec(expm(L * t) @ _vec(rho0))


def trajectory(L: np.ndarray, rho0: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    """rho at each time on a uniform grid (uses one matrix exponential)."""
    dt = times[1] - times[0]
    if not np.allclose(np.diff(times), dt):
        raise ValueError("times must be uniformly spaced")
    U = expm(L * dt)
    v = _vec(evolve(L, rho0, times[0]) if times[0] != 0 else rho0)
    out = []
    for _ in times:
        out.append(_unvec(v))
        v = U @ v
    return out


def thermal_ground_state() -> np.ndarray:
    """Unpolarised ground state (room temperature: kT >> hD)."""
    rho = np.zeros((N, N), dtype=complex)
    for g in GROUND:
        rho[g, g] = 1 / 3
    return rho


def pure_state(i: int) -> np.ndarray:
    rho = np.zeros((N, N), dtype=complex)
    rho[i, i] = 1.0
    return rho
