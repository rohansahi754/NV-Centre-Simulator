"""Physical parameters of the NV- centre.

Photodynamic rates are the room-temperature single-NV values of
Tetienne et al., New J. Phys. 14, 103033 (2012), Table 1 (0-field values,
labelled k_r, k_47, k_57 = k_67, k_71, k_72 = k_73 in that paper).
"""
from dataclasses import dataclass, replace

GAMMA_E = 28.025          # electron gyromagnetic ratio, MHz / mT  (g = 2.0028)


@dataclass(frozen=True)
class NVParameters:
    # --- spin Hamiltonian ---------------------------------------------------
    D_gs: float = 2870.0     # ground-state zero-field splitting (MHz)
    D_es: float = 1420.0     # excited-state zero-field splitting, room T (MHz)
    gamma_e: float = GAMMA_E  # MHz / mT

    # --- optical cycle (MHz = 1/us) -----------------------------------------
    k_r: float = 63.2        # radiative decay 3E -> 3A2 (spin conserving)
    k_e0_S: float = 12.6     # ISC  |e, 0>   -> singlet
    k_e1_S: float = 80.0     # ISC  |e, +-1> -> singlet
    k_S_g0: float = 3.1      # singlet -> |g, 0>
    k_S_g1: float = 2.6      # singlet -> |g, +-1>  (each)

    # --- ground-state spin relaxation ---------------------------------------
    T1: float = 5000.0       # spin-lattice relaxation time (us) ~ 5 ms
    T2star: float = 1.0      # inhomogeneous dephasing time (us)

    def with_(self, **kw) -> "NVParameters":
        """Return a copy with some fields changed."""
        return replace(self, **kw)

    @property
    def singlet_lifetime(self) -> float:
        return 1.0 / (self.k_S_g0 + 2 * self.k_S_g1)

    @property
    def gslac_field(self) -> float:
        """Ground-state level anticrossing field (mT): |0> and |-1> cross."""
        return self.D_gs / self.gamma_e

    @property
    def eslac_field(self) -> float:
        """Excited-state level anticrossing field (mT)."""
        return self.D_es / self.gamma_e
