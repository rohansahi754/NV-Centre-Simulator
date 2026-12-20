# NV-Centre Simulator

A Lindblad master-equation simulator for the negatively charged nitrogen-vacancy (NV⁻) centre in diamond, built with [QuTiP](https://qutip.org). It models the full optical cycle, including spin-dependent intersystem crossing through the metastable singlet. From that it reproduces:

- **CW optically detected magnetic resonance (ODMR)** spectra, including the contrast, linewidth and power-broadening trade-off
- **Optical spin polarisation** into `ms = 0`, and the **spin-dependent fluorescence** used for readout
- **Pulsed ODMR / Rabi oscillations** with a full laser-init → microwave pulse → laser-readout sequence
- **Field-misalignment photodynamics**: PL quenching and the dips at the excited- and ground-state level anticrossings (Tetienne *et al.* 2012)
- **Population inversion for the CW diamond maser**: the 9.2 GHz `|0⟩ → |−1⟩` transition above the ground-state level anticrossing (Breeze *et al.*, Nature 2018)

It follows on from my [Qubit Decoherence Simulator](https://github.com/rohansahi754/Qubit-Decoherence-Simulator) (a single qubit with T₁/T₂) and [Maser Rate-Equation Simulator](https://github.com/rohansahi754/Maser-Rate-Equation-Simulator) (pentacene maser). This one is a multi-level spin system where optical pumping, not thermal equilibrium, sets the spin state.

![ODMR](figures/fig2_cw_odmr.png)

---

## Physics

### The seven-level model

| index | state | description |
|---|---|---|
| 0, 1, 2 | `\|g, 0⟩, \|g, +1⟩, \|g, −1⟩` | ³A₂ ground-state spin triplet |
| 3, 4, 5 | `\|e, 0⟩, \|e, +1⟩, \|e, −1⟩` | ³E excited-state spin triplet |
| 6 | `\|S⟩` | metastable singlet (¹A₁/¹E lumped) |

The density matrix evolves under the Lindblad master equation

$$\dot\rho = -i[H,\rho] + \sum_k \left(L_k\rho L_k^\dagger - \tfrac12\{L_k^\dagger L_k,\rho\}\right)$$

**Hamiltonian.** Each triplet has the spin-1 Hamiltonian $H = D S_z^2 + \gamma_e B(\cos\theta\, S_z + \sin\theta\, S_x)$, with $D_{gs} = 2.87$ GHz, $D_{es} = 1.42$ GHz and $\gamma_e = 28.0$ MHz/mT. For ODMR it moves to the frame rotating at the microwave frequency and uses the rotating-wave approximation, with the drive coupling `|0⟩ ↔ |±1⟩` at $\Omega_R/2$.

**Jump operators $L_k$.**

| process | operator | rate (MHz) |
|---|---|---|
| optical pumping (spin-conserving) | `\|e,m⟩⟨g,m\|` | β·k_r |
| radiative decay (spin-conserving) | `\|g,m⟩⟨e,m\|` | k_r = 63.2 |
| ISC from `ms = 0` | `\|S⟩⟨e,0\|` | 12.6 |
| ISC from `ms = ±1` | `\|S⟩⟨e,±1\|` | 80.0 |
| singlet → `ms = 0` | `\|g,0⟩⟨S\|` | 3.1 |
| singlet → `ms = ±1` | `\|g,±1⟩⟨S\|` | 2.6 each |
| spin-lattice relaxation | `\|g,0⟩⟨g,±1\|` and reverse | 1/T₁ (T₁ = 5 ms) |
| pure dephasing | `\|g,±1⟩⟨g,±1\|` | 2/T₂* (T₂* = 1 µs) |

The photodynamic rates are the room-temperature single-NV values from Tetienne *et al.*, NJP **14**, 103033 (2012). The model has only one way to polarise the spin. The `ms = ±1` excited states cross into the singlet about 6× faster than `ms = 0`, and the singlet decays preferentially to `ms = 0`. The same asymmetry makes `ms = ±1` darker, which is what lets you read out the spin optically.

### Numerical approach

- **Steady state.** I build the 49×49 Liouvillian with QuTiP and solve $\mathcal L\,\mathrm{vec}(\rho) = 0$ directly, replacing one row with the trace condition. In the rotating frame the Liouvillian is affine in the microwave frequency, $\mathcal L(f) = \mathcal L_0 + f\,\mathcal L_1$, so a full ODMR spectrum costs one linear solve per point. The whole 196-spectrum power map runs in about 2 s.
- **Time evolution.** Matrix exponentials of the Liouvillian on a uniform grid, for pumping dynamics and pulse sequences.
- **Independent cross-check.** A separate *classical rate-equation* model (`nvsim/rate_equations.py`, Tetienne's method) diagonalises H first, maps the zero-field rates onto the eigenstates, and ignores coherences entirely.

---

## Results

Run `python scripts/make_figures.py` to regenerate everything (about 7 s). The numbers below are in `results.json`.

| quantity | simulated | expected / reference |
|---|---|---|
| ODMR resonance at 5 mT | 2729.876 MHz | D − γB = 2729.875 MHz |
| Zeeman splitting at 10 mT | 560.3 MHz | 2γB = 560.5 MHz |
| Low-power linewidth | → 1/(πT₂*) within 5 % | T₂*-limited Lorentzian |
| Rabi frequency (Ω = 5 MHz, on resonance) | 4.996 MHz | 5.000 MHz |
| Generalised Rabi (Ω = 5, δ = 4 MHz) | 6.383 MHz | √(Ω² + δ²) = 6.403 MHz |
| PL quench, 100 mT at 60° | 0.69 × PL(0) | ~0.7 in Tetienne 2012 |
| Lindblad vs rate equations (PL) | max difference 1.6 % | exact for aligned field |
| Field for 9.2 GHz maser line | 430.7 mT | (9.2 GHz + D)/γ |

### 1. Energy levels and level anticrossings
![levels](figures/fig1_energy_levels.png)

The ground-state `|0⟩` and `|−1⟩` levels cross at **B = D/γ = 102.4 mT** (GSLAC), and the excited-state levels cross at **50.7 mT** (ESLAC). An off-axis field turns these crossings into anticrossings and mixes the spin states.

### 2. CW ODMR
At zero field there is one dip at D = 2.87 GHz. A field splits it into two lines at D ± γB. A single line at β = 0.1 and Ω_R = 1 MHz has 14.5 % contrast and a 4.4 MHz FWHM, a realistic single-NV value.

### 3. The power-broadening trade-off
![power](figures/fig3_power_broadening.png)

The simulation sweeps 14 × 14 combinations of laser power (β) and microwave Rabi frequency, fitting a Lorentzian at each point. More microwave power gives more contrast but a wider line. More laser power repolarises the spin faster, which also broadens the line and, at fixed MW power, lowers the contrast. The shot-noise-limited DC sensitivity η ∝ Δν / (C√R) (Dréau *et al.*, PRB **84**, 195204, 2011) is best at **β ≈ 0.02 and Ω_R ≈ 0.23 MHz**, where C = 11 % and FWHM = 1.25 MHz, so it pays to run both powers low.

### 4. Optical pumping and spin readout
![pumping](figures/fig4_optical_pumping.png)

- **Polarisation vs pump rate:** the spin stays thermal (1/3 in each level) until the pump rate per NV exceeds 1/T₁. It then saturates at **67 % in ms = 0** with these rates.
- **Dynamics:** at saturating power the spin polarises within ~100 ns. At low power it takes microseconds.
- **Readout:** a spin starting in `ms = −1` is about **47 % darker** over the first 300 ns, until the laser repolarises it. Real experiments see ~30 %, because the initial state is imperfect and collection adds background.
- **Sensitivity:** the steady-state polarisation depends strongly on the singlet branching ratio, which is the least certain parameter in the literature (published values run from ~45 % to above 90 %). The last panel quantifies how much that uncertainty matters.

### 5. Pulsed ODMR: Rabi oscillations
![rabi](figures/fig5_rabi.png)

This is a full experimental sequence: 5 µs laser initialisation, 1 µs dark wait for the singlet to empty, a microwave pulse of length τ, then a laser readout counting photons in a 300 ns window. The fitted frequencies match Ω_R and √(Ω_R² + δ²) to within 0.3 %. The oscillations decay from T₂* dephasing during the drive.

### 6. Off-axis magnetic fields
![misalignment](figures/fig6_field_misalignment.png)

An aligned field leaves the PL unchanged, because there is no spin mixing. A 1° misalignment gives sharp dips at the ESLAC and GSLAC. Large angles quench the PL by ~30 %, because the spin eigenstates become mixtures of `ms = 0` and `±1` and optical pumping no longer polarises them. This reproduces the mechanism behind all-optical magnetic imaging (Tetienne 2012). The circles are the independent rate-equation model, and they agree with the Lindblad solution to within 1.6 %. The small differences sit where levels anticross, which is where coherences matter.

### 7. Population inversion for the diamond maser
![maser](figures/fig7_maser_inversion.png)

Above the GSLAC, `|−1⟩` lies **below** `|0⟩`. Optical pumping into `|0⟩` then produces a **population inversion** on the `|0⟩ → |−1⟩` microwave transition. This is the gain mechanism of the room-temperature CW diamond maser (Breeze, Salvadori, Sathian, Alford and Kay, Nature **555**, 493, 2018; Imperial Department of Materials). With the field along the N-V axis:

- The 9.2 GHz maser frequency needs **430.7 mT**.
- Normalised inversion (n_up − n_low)/(n_up + n_low) saturates at **0.60**. Pumping must beat spin-lattice relaxation: with T₁ = 5 ms, half the maximum inversion needs a pump rate of about **1.5 × 10³ s⁻¹ per NV**.
- **Alignment tolerance:** at 431 mT the inversion falls to 0.47 at 5° misalignment and 0.27 at 10°. A tilted field rotates the quantisation axis away from the N-V axis, so optical pumping starts filling the lower level. This is why the field must be aligned along the N-V axis.

---

## Validation (`pytest`, 23 tests)

```
pytest -q
```

- Spin-1 operators satisfy [Sx, Sy] = iSz and S² = 2.
- The custom steady-state solver matches `qutip.steadystate` to 1e-10 in both frames.
- ρ stays Hermitian, positive and trace 1, and the trace is conserved during time evolution.
- For an aligned field, the Lindblad result equals the classical rate-equation model **exactly** (to 1e-9). Off axis, they agree within 2 %.
- The resonance sits at D at zero field and shifts by ±γB.
- At vanishing laser and MW power the linewidth tends to 1/(πT₂*). Linewidth grows monotonically with MW power. There is no contrast without microwaves.
- Polarisation is thermal with no laser and disappears if the ISC is made spin-independent, a control showing that the asymmetry alone causes it.
- Rabi frequencies match Ω and √(Ω² + δ²) within 1 %.
- PL is field-independent for an aligned field, and the dips sit at the ESLAC and GSLAC for a 1° tilt.
- The maser line is at 9.2 GHz with `ms = 0` as the upper level. There is no inversion below the GSLAC, and inversion falls with misalignment.

---

## Limitations (what this model does **not** include)

- **No ¹⁴N hyperfine structure.** Real ODMR lines split into three, 2.16 MHz apart, and nuclear polarisation at the ESLAC is missing.
- **No strain or electric-field terms (E Sx²−Sy²).** That is why the zero-field line is a single dip rather than a split doublet.
- **Single NV, with no ensemble effects:** no four crystallographic orientations, no inhomogeneous broadening from P1 centres, no cavity. For the maser, I compute the *gain medium's* inversion, not the oscillator's threshold or output power. That part is covered by the rate-equation approach in my maser repo.
- **Charge state fixed at NV⁻.** There is no photo-ionisation to NV⁰, which matters at high laser power.
- The singlet is lumped into one level with a single lifetime of ~120 ns.
- Rates are room-temperature literature values. Low-temperature excited-state physics (orbital doublet, resolved optical lines) is not modelled.

## Possible extensions
- Add the ¹⁴N nuclear spin (21 levels), then reproduce hyperfine-resolved ODMR and ESLAC nuclear polarisation.
- Ramsey and Hahn-echo sequences, to extract T₂* and T₂ from simulated data.
- Ensemble ODMR with four NV orientations and vector magnetometry.
- Couple the inverted ensemble to a cavity mode (Tavis–Cummings) to estimate the maser threshold.

---

## Usage

```bash
pip install -r requirements.txt
python scripts/make_figures.py     # all figures + results.json
pytest -q                          # validation suite
```

```python
from nvsim import NVParameters, NVModel, experiments as ex
import numpy as np

p = NVParameters()                                    # Tetienne 2012 rates
f = np.linspace(2700, 2760, 301)
pl, pl_off = ex.odmr_spectrum(f, p, B=5, beta=0.1, rabi=1.0)

m = NVModel(p, B=100, theta=20, beta=0.1, frame="lab")
rho = m.steady_state()
print(m.pl_rate(rho), m.ground_polarisation(rho))
```

## Repository structure
```
nvsim/
  parameters.py      physical constants and photodynamic rates
  model.py           7-level Hamiltonian, jump operators, Liouvillian, solvers
  rate_equations.py  independent classical rate model (Tetienne 2012)
  experiments.py     ODMR, power maps, pumping, Rabi sequence, field sweeps, maser
scripts/make_figures.py
tests/test_nvsim.py
figures/            generated figures
```

## References
1. J.-P. Tetienne *et al.*, "Magnetic-field-dependent photodynamics of single NV defects in diamond", *New J. Phys.* **14**, 103033 (2012).
2. A. Dréau *et al.*, "Avoiding power broadening in optically detected magnetic resonance of single NV defects for enhanced dc magnetic field sensitivity", *Phys. Rev. B* **84**, 195204 (2011).
3. J. D. Breeze, E. Salvadori, J. Sathian, N. McN. Alford, C. W. M. Kay, "Continuous-wave room-temperature diamond maser", *Nature* **555**, 493 (2018).
4. L. Robledo *et al.*, "Spin dynamics in the optical cycle of single nitrogen-vacancy centres in diamond", *New J. Phys.* **13**, 025013 (2011).
5. M. W. Doherty *et al.*, "The nitrogen-vacancy colour centre in diamond", *Phys. Rep.* **528**, 1 (2013).
6. J. R. Johansson, P. D. Nation, F. Nori, "QuTiP 2", *Comput. Phys. Commun.* **184**, 1234 (2013).

## License
MIT
