"""Classical rate-equation model (Tetienne et al. 2012), used as an
independent cross-check of the Lindblad solver.

In this approach the Hamiltonian is diagonalised first; the zero-field
(spin-conserving) rates k0_{pq} are then mapped onto the field-dependent
eigenstates |i>, |j> by
        k_{ij} = sum_{p,q} |<i|p0>|^2 |<j|q0>|^2 k0_{pq},
and populations obey dn_i/dt = sum_j (k_{ji} n_j - k_{ij} n_i).
Coherences are ignored, so the model is exact for an aligned field but
only approximate where levels anticross.
"""
from __future__ import annotations

import numpy as np

from .model import N, G0, GP, GM, E0, EP, EM, S, spin_hamiltonian_3x3
from .parameters import NVParameters


def zero_field_rate_matrix(p: NVParameters, beta: float) -> np.ndarray:
    """k0[i, j] = rate from zero-field state i to zero-field state j (MHz)."""
    k = np.zeros((N, N))
    for g, e in ((G0, E0), (GP, EP), (GM, EM)):
        k[e, g] = p.k_r
        k[g, e] = beta * p.k_r
    k[E0, S] = p.k_e0_S
    k[EP, S] = k[EM, S] = p.k_e1_S
    k[S, G0] = p.k_S_g0
    k[S, GP] = k[S, GM] = p.k_S_g1
    for m in (GP, GM):
        k[G0, m] = k[m, G0] = 1.0 / p.T1
    return k


def eigenbasis(p: NVParameters, B: float, theta: float) -> np.ndarray:
    """7x7 matrix whose columns are the field-dependent eigenstates."""
    V = np.zeros((N, N), dtype=complex)
    _, V[:3, :3] = np.linalg.eigh(spin_hamiltonian_3x3(p.D_gs, p.gamma_e, B, theta))
    _, V[3:6, 3:6] = np.linalg.eigh(spin_hamiltonian_3x3(p.D_es, p.gamma_e, B, theta))
    V[S, S] = 1.0
    return V


def steady_state(p: NVParameters, B: float, theta: float, beta: float):
    """Return (eigen-state populations, PL rate in photons/us, eigenbasis V)."""
    V = eigenbasis(p, B, theta)
    W = np.abs(V) ** 2                      # W[p, i] = |<p0|i>|^2
    k = W.T @ zero_field_rate_matrix(p, beta) @ W
    np.fill_diagonal(k, 0.0)
    M = k.T - np.diag(k.sum(axis=1))         # dn/dt = M n
    A = M.copy()
    A[0, :] = 1.0
    b = np.zeros(N); b[0] = 1.0
    n = np.linalg.solve(A, b)
    # PL = sum over excited eigenstates i and ground eigenstates j of k_ij n_i
    exc, gnd = range(3, 6), range(3)
    pl = sum(k[i, j] * n[i] for i in exc for j in gnd)
    return n, pl, V
