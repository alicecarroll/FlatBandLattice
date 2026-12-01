"""Flat-band identification, triviality check and flat-band projectors for tblib models.

Typical use goes through ``Model.add_flat_band_shift(V0)``, which runs
``analyze_flat_bands`` on the lattice hoppings and adds V0 * P to the model as extra
hoppings (``projector_terms``).

Conventions
-----------
tblib builds the Bloch Hamiltonian in the *position* gauge (see
``hamiltonian_opti.hopping_kernel``):

    H_pos[a, b](k) = -t * sum_hops exp(i k.(r_b - r_a) / N),

with r_a the 2D position vector of orbital a (r_b of the hopped-to image of b) and k the
supercell momentum (BZ = [0, 2pi)^2).  For the orbitals of tblib's own [0, N)^2 cell,
r_a = ``lat.map_sites[a]``.  H_pos(k + 2pi G) != H_pos(k), and even a perfectly compact
state picks up the phases exp(-i k.r_a / N).  "The wavefunction does not vary with k" is
therefore only meaningful in a *periodic* gauge.  A periodic gauge requires choosing a
home position, the 2D vector h_a = r_a + N s_a (s_a an integer 2-vector), for every
orbital a, i.e. a unit cell (fundamental domain).  In the code h is the (n, 2) array
``home``:

    H_cell(k) = W(k) H_pos(k) W(k)^dagger,     W(k) = diag(exp(i k.h_a / N)).

A flat band at energy E is trivial in that cell if it is spanned by a constant vector
c with H_cell(k) c = E c for all k.  Writing H_cell(k) = sum_R H_R exp(i k.R) this is
the exact, finite algebraic condition

    (H_0 - E) c = 0   and   H_R c = 0   for all R != 0,

i.e. c lies in the null space of the stacked matrix [H_0 - E; H_R ...].  This works on
the Hamiltonian rather than on eigenvectors from ``eigh``, so it is insensitive to
(a) degeneracies between several flat bands (eigh returns an arbitrary k-dependent
mixture inside the degenerate subspace), and (b) dispersive bands crossing the
flat-band energy (where eigh mixes flat and dispersive states).

Whether a compact localized state (CLS) is k-independent depends on the unit cell: a
CLS that straddles the boundary of the cell used in tblib ([0, N)^2) is k-dependent
there but k-independent in a shifted cell.  ``analyze_flat_bands`` therefore scans many
fundamental domains, collects all k-independent eigenvectors and counts how many
linearly independent bands they span *at every k* (a singular flat band, e.g. Lieb,
has Bloch states built from CLSs that become linearly dependent at a band-touching
point; those do not count as trivial).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

# Columns span the superlattice (in units of N).  Square cells plus the parallelograms
# whose edges follow the (anti)diagonal stripes of the DSL-type lattices.
DEFAULT_CELL_BASES = (
    ((1, 0), (0, 1)),
    ((1, 1), (1, 0)),
    ((1, 1), (0, 1)),
    ((1, -1), (1, 0)),
    ((1, -1), (0, 1)),
)
# Offset of the cell corner, chosen so that no cell edge passes through a lattice site.
_CELL_OFFSET = np.array([0.437, 0.291])


@dataclass
class FlatBand:
    energy: float
    multiplicity: int  # number of flat bands at this energy (generic-k degeneracy)
    bandwidth: float  # max |E_n(k) - energy| of the matched eigenvalues over the sampled k


@dataclass
class TrivialState:
    """A k-independent flat-band eigenvector c in the cell with home positions ``home``.

    In tblib's position gauge it reads u_a(k) = c_a exp(-i k.h_a / N) (``bloch_vectors``),
    with h_a = ``home[a]`` the 2D home position of orbital a.
    """
    home: np.ndarray
    c: np.ndarray


@dataclass
class FlatBandReport:
    energy: float
    multiplicity: int
    bandwidth: float
    n_trivial_code_cell: int  # k-independent in tblib's own [0, N)^2 cell
    n_trivial: int  # k-independent in some cell, linearly independent at every k
    min_singular_value: float  # certificate for n_trivial (> 0 <=> no singular point)
    trivial_states: list = field(default_factory=list, repr=False)

    @property
    def all_trivial(self):
        return self.n_trivial == self.multiplicity


### Hamiltonians and gauges ###

def site_positions(model):
    return np.array([model.lat.map_sites[i] for i in range(model.n)], dtype=float)


def memoize_k(H):
    """Cache H(kx, ky); the cell scan evaluates the same k-points many times."""
    cache = {}

    def Hm(kx, ky):
        key = (float(kx), float(ky))
        if key not in cache:
            cache[key] = H(kx, ky)
        return cache[key]
    return Hm


def cell_gauge_hamiltonian(H_pos, home, N):
    """Periodic-gauge Hamiltonian for the unit cell with orbital home positions ``home``."""
    home = np.asarray(home, dtype=float)

    def H(kx, ky):
        w = np.exp(1j * home @ np.array([kx, ky]) / N)
        return w[:, None] * H_pos(kx, ky) * w.conj()[None, :]
    return H


def fundamental_domains(positions, N, bases=DEFAULT_CELL_BASES):
    """Yield distinct home-position arrays, one per shifted parallelogram unit cell."""
    positions = np.asarray(positions, dtype=float)
    seen = set()
    for b in bases:
        B = N * np.array(b, dtype=float).T
        Binv = np.linalg.inv(B)
        for i in range(N):
            for j in range(N):
                offset = B @ np.array([i, j]) / N + _CELL_OFFSET
                shift = np.floor((positions - offset) @ Binv.T)
                home = positions - shift @ B.T
                key = tuple(np.rint(home).astype(int).ravel())
                if key not in seen:
                    seen.add(key)
                    yield np.rint(home)


### Flat-band identification ###

def random_kpoints(nk, seed=0):
    return np.random.default_rng(seed).uniform(0, 2 * np.pi, size=(nk, 2))


def _cluster(values, atol):
    values = np.sort(values)
    groups = np.split(values, np.where(np.diff(values) > atol)[0] + 1)
    return [g.mean() for g in groups]


def find_flat_bands(H, nk=64, tol=1e-8, seed=0):
    """Find all flat bands of H(kx, ky) and their degeneracies.

    The number of flat bands at energy E is the minimum over generic k of the number of
    eigenvalues equal to E.  Taking the minimum discards dispersive bands that happen to
    pass through E at isolated k-points, which defeats a "sorted band index has zero
    bandwidth" test.  Degenerate flat bands are counted with their multiplicity.
    """
    ks = random_kpoints(nk, seed)
    E = np.array([np.linalg.eigvalsh(H(*k)) for k in ks])
    atol = tol * max(1.0, np.abs(E).max())

    flat = []
    for e0 in _cluster(E[0], atol):
        mult = np.sum(np.abs(E - e0) < atol, axis=1).min()
        if mult == 0:
            continue
        idx = np.argsort(np.abs(E - e0), axis=1)[:, :mult]
        matched = np.take_along_axis(E, idx, axis=1)
        energy = matched.mean()
        flat.append(FlatBand(energy, int(mult), np.abs(matched - energy).max()))
    return flat


### Triviality: k-independent eigenvectors ###

def fourier_components(H, n, M=4, max_M=64, tol=1e-9, seed=7):
    """Fourier components H_R of a 2pi-periodic H(k) = sum_R H_R exp(i k.R).

    The grid is doubled until the reconstruction matches H at random k-points, so long
    range hoppings (or cell choices that stretch hoppings over several cells) are safe.
    """
    check = random_kpoints(5, seed)
    while M <= max_M:
        ks = 2 * np.pi * np.arange(M) / M
        Hk = np.array([[H(kx, ky) for ky in ks] for kx in ks])
        C = np.fft.fft2(Hk, axes=(0, 1)) / M**2
        comps = {}
        for p in range(M):
            for q in range(M):
                R = (p - M if p > M // 2 else p, q - M if q > M // 2 else q)
                if R == (0, 0) or np.abs(C[p, q]).max() > tol:
                    comps[R] = C[p, q]
        err = max(np.abs(H(*k) - sum(HR * np.exp(1j * np.dot(k, R)) for R, HR in comps.items())).max()
                  for k in check)
        if err < tol * max(1.0, np.abs(Hk).max()):
            return comps
        M *= 2
    raise RuntimeError("H(k) is not periodic or has hoppings longer than the Fourier grid")


def common_eigenspace(comps, E, tol=1e-8):
    """Orthonormal basis (columns) of all c with H(k) c = E c for every k."""
    n = comps[(0, 0)].shape[0]
    A = np.vstack([HR - E * np.eye(n) if R == (0, 0) else HR for R, HR in comps.items()])
    _, s, vh = np.linalg.svd(A)
    rank = np.sum(s > tol * max(1.0, s[0]))
    return vh[rank:].conj().T


def kindependent_subspace_projector(H, E, m, nk=200, seed=1, tol=1e-6, flat_tol=1e-8, gap_tol=1e-6):
    """Independent cross-check of ``common_eigenspace`` that uses eigenvectors.

    The flat-band projector P(k) onto the m eigenvectors closest to E is gauge invariant
    inside the degenerate flat subspace.  k-points where another eigenvalue comes within
    ``gap_tol`` of E (a dispersive band crossing) are skipped because the flat subspace is
    ill-defined there.  A vector is k-independent iff it lies in range P(k) for all k,
    i.e. iff it is an eigenvector of the k-average of P(k) with eigenvalue 1.
    Returns (basis, number of k-points used).
    """
    n = H(0.0, 0.0).shape[0]
    Pbar = np.zeros((n, n), dtype=complex)
    used = 0
    for k in random_kpoints(nk, seed):
        w, v = np.linalg.eigh(H(*k))
        d = np.abs(w - E)
        order = np.argsort(d)
        if d[order[m - 1]] > flat_tol or (m < n and d[order[m]] < gap_tol):
            continue
        V = v[:, order[:m]]
        Pbar += V @ V.conj().T
        used += 1
    lam, U = np.linalg.eigh(Pbar / used)
    return U[:, lam > 1 - tol], used


def bloch_vectors(state, kpts, N):
    """Position-gauge Bloch vectors of ``state`` at many k-points, shape (nk, n)."""
    return state.c[None, :] * np.exp(-1j * np.atleast_2d(kpts) @ state.home.T / N)


def _min_sv_batch(blochs):
    """sigma_min of the matrix [u_1(k) ... u_j(k)] for every k (blochs: list of (nk, n))."""
    return np.linalg.svd(np.stack(blochs, axis=2), compute_uv=False).min(axis=1)


def _min_sv(states, k, N):
    return _min_sv_batch([bloch_vectors(s, k, N) for s in states])[0]


def check_kpoints(n_grid=12, n_random=40, seed=3):
    """Uniform grid (contains Gamma, X, M, where touchings usually sit) plus random points."""
    g = 2 * np.pi * np.arange(n_grid) / n_grid
    grid = np.array([(a, b) for a in g for b in g])
    return np.vstack([grid, random_kpoints(n_random, seed)])


def min_singular_value(states, N, kpts=None, refine=3):
    """min_k sigma_min of the Bloch vectors: zero iff the states become dependent somewhere."""
    if not states:
        return np.nan
    kpts = check_kpoints() if kpts is None else kpts
    svs = _min_sv_batch([bloch_vectors(s, kpts, N) for s in states])
    best = svs.min()
    for i in np.argsort(svs)[:refine]:
        res = minimize(lambda k: _min_sv(states, k, N), kpts[i], method='Nelder-Mead',
                       options={'xatol': 1e-6, 'fatol': 1e-12})
        best = min(best, res.fun)
    return best


def select_independent(states, N, m, thresholds=(1e-1, 1e-2, 1e-3, 1e-4, 1e-6), restarts=5, seed=0):
    """Pick up to m states whose Bloch vectors stay linearly independent at every k.

    First-fit greedy (candidate order randomised on restarts) that accepts a state if
    sigma_min > threshold on the check k-points.  Thresholds go from strict to loose, so
    the returned set is as well conditioned as the search manages; the largest set found
    is returned.
    """
    kpts = check_kpoints()
    rng = np.random.default_rng(seed)
    best = []
    for thr in thresholds:
        for r in range(restarts):
            order = np.arange(len(states)) if r == 0 else rng.permutation(len(states))
            chosen, chosen_bloch = [], []
            for i in order:
                b = bloch_vectors(states[i], kpts, N)
                if _min_sv_batch(chosen_bloch + [b]).min() > thr:
                    chosen.append(states[i])
                    chosen_bloch.append(b)
                    if len(chosen) == m:
                        return chosen
            if len(chosen) > len(best):
                best = chosen
    return best


def flat_band_projector(states, N):
    """Projector onto the span of the (k-independent) flat-band states, position gauge.

    P(k) = U (U^dagger U)^{-1} U^dagger with U(k) = [u_1(k) ... u_m(k)], so the states need
    not be orthonormal.  It is smooth over the whole BZ because the states are linearly
    independent at every k (``min_singular_value`` > 0), unlike the eigenvector projector,
    which is ill-defined where dispersive bands touch the flat band.  If the Gram matrix
    U^dagger U is k-independent, P(k) is a trigonometric polynomial, i.e. a strictly local
    operator in real space.
    """
    def P(kx, ky):
        U = np.stack([bloch_vectors(s, (kx, ky), N)[0] for s in states], axis=1)
        return U @ np.linalg.solve(U.conj().T @ U, U.conj().T)
    return P


def total_projector(reports, N):
    """P(k) = sum of the projectors onto the trivial flat-band states of all ``reports``.

    Flat bands at different energies are orthogonal, so this is again a projector.
    """
    projectors = [flat_band_projector(r.trivial_states, N) for r in reports if r.trivial_states]
    n = len(reports[0].trivial_states[0].c) if projectors else 0

    def P(kx, ky):
        Pk = np.zeros((n, n), dtype=complex)
        for p in projectors:
            Pk += p(kx, ky)
        return Pk
    return P


def projector_perturbed_hamiltonian(H_pos, reports, N, V0):
    """H(k) + V0 * P(k), with P the projector onto all trivial flat-band states in ``reports``."""
    P = total_projector(reports, N)

    def H(kx, ky):
        return H_pos(kx, ky) + V0 * P(kx, ky)
    return H


def projector_terms(reports, positions, N, V0, tol=1e-10):
    """V0 * P as a list of real-space hoppings (a, b, R, amplitude) in tblib's convention.

    In tblib's [0, N)^2 cell gauge, P_cell(k) = sum_R P_R exp(i k.R), and the position-gauge
    P(k)[a, b] = sum_R P_R[a, b] exp(i k.(r_b - r_a)/N) exp(i k.R), which is exactly the form
    of a tblib bond (a, b) with lattice vector R (``hamiltonian_opti.hopping_kernel``).
    Raises (via ``fourier_components``) if P is not a finite Fourier sum, i.e. if the Gram
    matrix of the flat-band states depends on k.  Only trivial flat-band states are included;
    a warning is printed for flat bands that are not fully trivial.
    """
    for r in reports:
        if not r.all_trivial:
            print(f"flatbands.projector_terms: flat band at E = {r.energy:.6g} has only "
                  f"{r.n_trivial} of {r.multiplicity} trivial states; P covers only those.")
    if not any(r.trivial_states for r in reports):
        return []
    positions = np.asarray(positions, dtype=float)
    P_cell = cell_gauge_hamiltonian(total_projector(reports, N), positions, N)
    comps = fourier_components(P_cell, len(positions), tol=tol)
    terms = []
    for R, PR in comps.items():
        for a, b in zip(*np.nonzero(np.abs(PR) > tol)):
            terms.append((int(a), int(b), R, V0 * PR[a, b]))
    return terms


def trivial_states(H_pos, positions, N, E, domains=None):
    """All k-independent flat-band eigenvectors at energy E, over the given unit cells."""
    n = len(positions)
    domains = fundamental_domains(positions, N) if domains is None else domains
    states = []
    for home in domains:
        comps = fourier_components(cell_gauge_hamiltonian(H_pos, home, N), n)
        for c in common_eigenspace(comps, E).T:
            states.append(TrivialState(np.asarray(home, float), c))
    return states


def analyze_flat_bands(H_pos, positions, N, domains=None, nk=64, tol=1e-8):
    """Find the flat bands of H_pos and count how many of them are trivial.

    H_pos: Bloch Hamiltonian in tblib's position gauge; positions: (n, 2) site positions
    of tblib's unit cell; N: supercell size (k.r is divided by N in the phases).
    """
    H_pos = memoize_k(H_pos)
    positions = np.asarray(positions, dtype=float)
    domains = list(fundamental_domains(positions, N)) if domains is None else list(domains)
    H_code = cell_gauge_hamiltonian(H_pos, positions, N)
    comps_code = fourier_components(H_code, len(positions))

    reports = []
    for fb in find_flat_bands(H_pos, nk=nk, tol=tol):
        states = trivial_states(H_pos, positions, N, fb.energy, domains)
        chosen = select_independent(states, N, fb.multiplicity)
        reports.append(FlatBandReport(
            energy=fb.energy,
            multiplicity=fb.multiplicity,
            bandwidth=fb.bandwidth,
            n_trivial_code_cell=common_eigenspace(comps_code, fb.energy).shape[1],
            n_trivial=len(chosen),
            min_singular_value=min_singular_value(chosen, N),
            trivial_states=chosen,
        ))
    return reports


def analyze_model(model, **kwargs):
    """``analyze_flat_bands`` for a tblib Model (lattice hoppings only, ``Model.get_Hlat``)."""
    return analyze_flat_bands(model.get_Hlat(), site_positions(model), model.lat.N, **kwargs)
