"""Checks for Model.add_flat_band_shift (V0 * P as extra hoppings).

Run with ``python tests/test_flatband_projector.py`` (or ``pytest tests/``).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tblib import flatbands as fb
from tblib import hamiltonian

V0 = 4.0
KPTS = np.random.default_rng(11).uniform(0, 2 * np.pi, size=(20, 2))


def dDSL(N=3):
    model = hamiltonian.dDSLmodel(N=N, nu=0.0)
    reports = model.add_flat_band_shift(V0)
    return model, reports


def test_matches_closure_projector():
    """The numba hoppings reproduce H + V0 P built directly from the compact states."""
    for N in (3, 4):
        model, reports = dDSL(N)
        assert all(r.all_trivial for r in reports)
        ref = fb.projector_perturbed_hamiltonian(model.get_Hlat(), reports, N, V0)
        H = model.get_H0()
        err = max(np.abs(H(*k) - ref(*k)).max() for k in KPTS)
        assert err < 1e-9, (N, err)


def test_flat_bands_shift_rigidly():
    model, reports = dDSL(3)
    m = sum(r.multiplicity for r in reports)
    for k in KPTS:
        E0 = np.linalg.eigvalsh(model.get_Hlat()(*k))
        E1 = np.linalg.eigvalsh(model.get_H0()(*k))
        shifted = np.sort(np.concatenate([np.delete(E0, np.argsort(np.abs(E0))[:m]),
                                          np.full(m, V0)]))
        # at V0 = 0 the N = 3 flat band sits at E = 0 (other bands may touch it); compare spectra
        assert np.allclose(np.sort(E1), shifted, atol=1e-9)


def test_velocity_includes_projector():
    """get_Hkin(dnx/dny = 1) is the k-derivative of H + V0 P (central finite difference)."""
    model, _ = dDSL(3)
    n, h = model.n, 1e-5
    H = model.get_H0()
    for dnx, dny in ((1, 0), (0, 1)):
        dH = model.get_Hkin(dnx, dny)
        for kx, ky in KPTS[:5]:
            fd = (H(kx + h * dnx, ky + h * dny) - H(kx - h * dnx, ky - h * dny)) / (2 * h)
            assert np.abs(dH(kx, ky)[:n, :n] - fd).max() < 1e-7


def test_hermitian_and_clear():
    model, _ = dDSL(3)
    for k in KPTS[:5]:
        Hk = model.get_H0()(*k)
        assert np.abs(Hk - Hk.conj().T).max() < 1e-12
    model.clear_extra_terms()
    assert all(np.abs(model.get_H0()(*k) - model.get_Hlat()(*k)).max() < 1e-14 for k in KPTS[:5])


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print(f'{name}: ok')
