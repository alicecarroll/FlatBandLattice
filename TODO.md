# TODO

Issues found while building the flat-band / pairing / superfluid-weight analysis in
`claude/` (kept local, git-ignored). Line numbers refer to the `flatband-projector` branch.

## tblib: bugs

- [ ] **Out-of-bounds write in `self_consistency_loop` when `Nmax` is reached.**
  `save_dels`, `save_ns` and `save_mus` have `Nmax+1` columns ([sc_AHM.py:160](tblib/sc_AHM.py#L160)).
  The loop runs up to `c = Nmax-1` ([sc_AHM.py:178](tblib/sc_AHM.py#L178)) and writes column
  `c+2 = Nmax+1` ([sc_AHM.py:190](tblib/sc_AHM.py#L190)). numba does not check bounds, so a run
  that hits `Nmax` silently writes past the arrays. Fix: allocate `Nmax+3` columns, or index with `c+1`.
- [ ] **`HF=False` does not remove the Hartree shift.** `H_0` always adds `-0.5*U*ns` with whatever
  `ns` was passed in ([hamiltonian_opti.py:79](tblib/hamiltonian_opti.py#L79)); `HF=False` only
  stops updating it. A truly non-interacting normal state currently needs `ns=0` as well. Fix: skip
  the term when HF is off, or document it.
- [ ] **μ is not fixed by default.** μ is re-adjusted every iteration whenever `nu != 0`
  ([sc_AHM.py:228-245](tblib/sc_AHM.py#L228-L245)), and `dDSLmodel` defaults to `nu=3.0`
  ([hamiltonian.py:244](tblib/hamiltonian.py#L244)). Fixed-μ runs need `nu=0`. Fix: an explicit
  `fix_mu` / fixed-filling switch instead of overloading `nu`.
- [ ] **`nu` does not enforce the filling.** The μ update ([sc_AHM.py:228-245](tblib/sc_AHM.py#L228-L245))
  has the fixed point μ = (U/4n)(ν − 2n − N_e). If the filling were right (N_e = ν), this gives
  μ = −U/2 for *every* ν: the update only cancels the average Hartree shift and never drives N_e
  toward ν. It is right at half filling, where particle–hole symmetry gives nᵢ = 1. Checked: N = 3
  dDSL, U = 0.5t, ν = 6 converges to N_e = 6.227. Fix: adjust μ to the filling explicitly
  (`claude/selfconsistency.py:solve_hartree` puts μ in the fixed-point vector with update
  μ ← μ + (ν − N_e)/χ).
- [ ] **μ update assumes uniform U.** It uses `U[0]` only ([sc_AHM.py:236](tblib/sc_AHM.py#L236),
  [sc_AHM.py:238](tblib/sc_AHM.py#L238)).
- [ ] **Occupations assume a ±E-symmetric BdG spectrum at every k.**
  - At T = 0, `cooper` and `hatree` take the n lowest BdG states at each k as occupied
    ([sc_AHM.py:25](tblib/sc_AHM.py#L25), [sc_AHM.py:51](tblib/sc_AHM.py#L51)).
  - At T > 0 they weight the j-th lowest state with the occupation of the j-th highest
    ([sc_AHM.py:26-45](tblib/sc_AHM.py#L26-L45), [sc_AHM.py:52-71](tblib/sc_AHM.py#L52-L71)).
  - Both are only correct when the spectrum is ±E symmetric at each k, which needs time-reversal
    symmetry and real Δ. They fail with flux, complex hoppings or complex Δ (off by 1.5t in a toy
    model). Fix: weight every eigenstate with f(E) directly.
- [ ] **Superfluid tensor assumes D_yy = D_xx.** `det_SFWs` computes only xx and xy and builds
  `[[xx, xy], [xy, xx]]` ([superfluid.py:180-187](tblib/superfluid.py#L180-L187)). That is fine for
  the dDSL's x↔y mirror symmetry, but wrong for states that break C4 or the mirror. Fix: also
  compute yy (and yx).
- [ ] **Conventional/geometric split is basis-dependent at band degeneracies.**
  - The band bases `evec_up` and `evec_down` come straight from `eigh`
    ([superfluid.py:95-100](tblib/superfluid.py#L95-L100)), and inside a degenerate subspace the
    band-diagonal velocities depend on that arbitrary basis.
  - Example: in the N = 3 dDSL two dispersive bands sit at E = 0 on the whole line kx + ky = π
    (plus the flat band at V₀ = 0). Grids that hit this line (e.g. even nk on a shifted grid) give
    grid- and basis-dependent conv/geom values; the default odd nk = 41 grid avoids it.
  - The total is unaffected.
  - Fix: rotate degenerate subspaces to diagonalize a generic velocity combination, as
    `claude/superfluid_weight.py:band_basis` does.
- [ ] **Conventional/geometric split uses the hopping-only band basis.** `SFW_complete` takes the
  bands from `H_kin`, which excludes −μ and the Hartree shift −U·nᵢ/2
  ([superfluid.py:93-100](tblib/superfluid.py#L93-L100)). With site-dependent Hartree shifts (HF
  on, non-uniform densities) or site-dependent μ, these are not the normal-state bands, so the split
  is inconsistent. The total is unaffected.

## tblib: limitations and pitfalls

- [ ] **Paramagnetic restriction.** There is one density array `ns` (total nᵢ), applied identically
  to both spin blocks ([hamiltonian_opti.py:94-106](tblib/hamiltonian_opti.py#L94-L106)), and the
  density is computed as 2·n↑ ([sc_AHM.py:146](tblib/sc_AHM.py#L146)). There is no spin-polarized
  Hartree and no Fock (spin-flip) channel, so magnetic solutions are impossible by construction.
- [ ] **Half k-mesh, if added to tblib:** the pair amplitude may use the {k, −k} half mesh (exact for
  spin-degenerate H and on-site singlet pairing). The density must then be summed as n↑(k) + n↓(k),
  not 2·n↑(k); the latter is only even in k with time-reversal symmetry.
- [ ] **`hopping_kernel` derivative is right for first derivatives only.**
  [hamiltonian_opti.py:35-37](tblib/hamiltonian_opti.py#L35-L37): for `dnx + dny > 1` the
  product-rule cross term is missing and the 1/N factors are wrong. Only first derivatives are used
  now, and the docstring says so; add an assertion.
- [ ] **numba compilation of the superfluid weight takes ~400 s on the first call** of every session
  (a compiled call takes ~1 s at 21²). Consider `@njit(cache=True)`.
- [ ] **Naming:** tblib's `delta` is the pair amplitude −⟨c↓c↑⟩, and the BdG pairing term is
  |U|·delta ([hamiltonian_opti.py:98](tblib/hamiltonian_opti.py#L98)). Document this, or rename.
- [ ] **Unit-cell choice:** the dDSL flat-band compact states straddle tblib's `[0, N)²` cell, so the
  flat bands are k-dependent in that cell's periodic gauge (they are k-independent in shifted cells;
  `tblib/flatbands.py`). Keep this in mind for any cell-local reasoning.
- [ ] **Superfluid-weight formula keeps Δ fixed under the phase twist.** It is exact only for orbital
  positions where ∂Δ/∂q = 0, e.g. when fixed by symmetry; otherwise the minimal-quantum-metric
  correction applies (Huhtinen et al., PRB 106, 014518 (2022)). Check this for the dDSL.

## Flat-band projector

- [ ] **μ update ignores V₀P.** The μ step in `self_consistency_loop` uses only −μ − U·nᵢ/2 on the
  diagonal, not the constant V₀·Tr P that `add_flat_band_shift` adds. Use fixed μ (`nu=0`) with V₀ ≠ 0
  until the filling fix above is done.
- [ ] **Non-local projectors are not supported.** `projector_terms` needs P(k) to be a finite Fourier
  sum (k-independent Gram matrix, true for the dDSL) and raises otherwise.
- [ ] `tblib/flatbands.py`: the set of candidate unit cells is finite (shifted squares and diagonal
  parallelograms), and the independent-set search is greedy (a lower bound; it reached the full
  count for N ≤ 12).

## claude/: follow-ups

- [ ] `selfconsistency.py`: no Hartree term yet. To add it, use the spin-symmetric shift and the
  n↑ + n↓ half-mesh density.
- [ ] `superfluid_weight.py`: on the half mesh the conventional/geometric split needs time-reversal
  symmetry (it falls back to the full mesh with a warning otherwise); the total is exact in either
  case.
- [ ] **V₀ = 4t pairing is out of reach of finite grids for U < 1t.** Δ is exponentially small there
  (`gap_infinite_grid.py`), so a finite-k-grid T = 0 superfluid weight cannot resolve it. A
  finite-T or analytic (Fermi-surface) treatment is needed.
- [ ] **The conventional/geometric split is ill-conditioned with Hartree at V₀ = 4t.** Without
  Hartree, two dispersive bands are exactly degenerate on the Fermi line kx + ky = π. The
  site-dependent Hartree shifts split them by δ ≈ 0.05t (U = 1.2t) to 0.07t (U = 1.6t), one band on
  each side of μ: a hybridization gap that removes most of the Fermi line (DOS at μ falls from 0.75
  to 0.09 per cell per t at U = 1.2t). Pairing across this small gap is interband, so it is booked
  as "geometric" (D∥,geom ≈ 0.12–0.14, nearly independent of Δ), and D∥ exceeds the Hartree
  normal-state Drude weight. The total D is unaffected and grid-converged, but the conv/geom labels
  say little here. A split that treats near-degenerate bands at the Fermi level as one group
  (e.g. |E_n − E_m| < few·Δ) would be more informative.
- [ ] **At V₀ = 0, D∥ converges slowly at small U.** The conventional part needs Δ above the grid's
  level spacing (U = 0.1t: 0.024, 0.084, 0.225, 0.391 on 41², 81², 161², 321², against the clean
  limit 0.483). Use `fermi_surface_drude` as the clean-limit value, or go to much larger grids.
