from . import lattice
import numpy as np
from . import hamiltonian_opti
from . import sc_AHM
from . import superfluid
from . import flatbands
from importlib import reload
reload(hamiltonian_opti)
reload(sc_AHM)
reload(superfluid)
reload(flatbands)


class Model:
    def __init__(self, lat=lattice.Lattice(sites=[]), **kwargs):
        
        # Lattice and dimensional parameters
        self.lat = lat
        self.dim = 0    # BdG Hamiltonian dimension
        self.n = 0      # Number of sites per u.c.
        self.N = 0 # number of atoms until next u.c. along x-axis for example


        # Extra one-body terms H[a, b] += amp exp(i k.(r_b - r_a)/N) exp(i k.R) as (a, b, R, amp),
        # e.g. the flat-band shift V0 * P (``add_flat_band_shift``)
        self.extra_terms = []

        # Physical parameters
        self.t = kwargs.get('t', 1.0)

        self.mu = None
        self.delta = None
        self.ns = None
        self.U = None
        self.T = None
        self.nu = None


    
    def prep_lat_params(self, extra=True):
        """Flatten all hopping terms into arrays for the numba kernels.

        Bond (a, b) collects every term H[a, b] += A exp(i k.(r_b - r_a)/N) exp(i k.R), with
        r_a the 2D position of orbital a in the [0, N)^2 cell (``lat.map_sites[a]``): the
        lattice bonds (A = -t) and, if ``extra``, the terms in ``self.extra_terms``.
        Each (a, b) pair appears once, so the kernels can fill H in parallel over bonds.
        """
        bonds = {}  # (a, b) -> {R: amplitude}

        def add(a, b, R, amp):
            terms = bonds.setdefault((a, b), {})
            R = (int(R[0]), int(R[1]))
            terms[R] = terms.get(R, 0.0) + amp

        for site, nns in self.lat.nn.items():
            a = self.lat.map_indices[site]
            for nn, Rs in nns.items():
                b = self.lat.map_indices[nn]
                for R in Rs:
                    add(a, b, R, -self.t)
        if extra:
            for a, b, R, amp in self.extra_terms:
                add(a, b, R, amp)

        s_idx = []
        n_idx = []
        sx = []
        sy = []
        nx = []
        ny = []
        R_flat = []
        A_flat = []
        R_ptr = [0]

        for (a, b), terms in bonds.items():
            site = self.lat.map_sites[a]
            nn = self.lat.map_sites[b]
            for R, amp in terms.items():
                R_flat.append(R)
                A_flat.append(amp)
            R_ptr.append(len(R_flat))

            s_idx.append(b)
            n_idx.append(a)
            sx.append(site[0])
            sy.append(site[1])
            nx.append(nn[0])
            ny.append(nn[1])

        return [
            np.array(s_idx, dtype=np.int64),
            np.array(n_idx, dtype=np.int64),
            np.array(sx, dtype=np.int64),
            np.array(sy, dtype=np.int64),
            np.array(nx, dtype=np.int64),
            np.array(ny, dtype=np.int64),
            np.array(R_ptr,   dtype=np.int64),
            np.array(R_flat,  dtype=np.int64).reshape(-1, 2),
            np.array(A_flat,  dtype=np.complex128),
        ]

    def site_positions(self):
        """(n, 2) positions of the orbitals in tblib's [0, N)^2 cell, in orbital-index order."""
        return np.array([self.lat.map_sites[i] for i in range(self.n)], dtype=float)

    def get_Hlat(self):
        """Lattice-hopping Hamiltonian only: no extra terms (V0 P), no mu, no Hartree shift."""
        lparams = self.prep_lat_params(extra=False)
        sparams, _ = self.prep_en_params()
        zero = np.zeros(self.n, dtype=complex)

        def H(kx, ky):
            Hk = np.zeros((self.n, self.n), dtype=complex)
            return hamiltonian_opti.H_0(Hk, kx, ky, 0, 0, *lparams, *sparams, zero, zero, zero)

        return H

    def add_flat_band_shift(self, V0, reports=None):
        """Add V0 * P to the normal-state Hamiltonian, P the projector onto the flat bands.

        P projects onto the trivial (compact, k-independent in some unit cell) flat-band states
        of the lattice hoppings (``get_Hlat``), found by ``flatbands.analyze_flat_bands``.
        It must be a finite Fourier sum (k-independent Gram matrix, true for the dDSL), so V0 P
        is stored as extra hoppings and enters every Hamiltonian, the self-consistency loop and
        the superfluid weight (including the velocity operators dH/dk).

        Returns the flat-band reports; pass them back in to skip the analysis on later calls.
        Calling it again adds another V0 P; use ``clear_extra_terms`` first to replace it.
        """
        if reports is None:
            reports = flatbands.analyze_flat_bands(self.get_Hlat(), self.site_positions(), self.lat.N)
        self.extra_terms += flatbands.projector_terms(reports, self.site_positions(), self.lat.N, V0)
        return reports

    def clear_extra_terms(self):
        self.extra_terms = []
    
    def prep_en_params(self):
        small = [self.n, self.lat.N, self.t, self.nu, self.T]
        big = np.array([self.U, self.ns, self.mu, self.delta], dtype=complex)
        return small, big

    def get_H0(self, dnx=0, dny=0):
        """Get basic normal state Hamiltonian."""
        
        lparams = self.prep_lat_params()
        sparams, bparams = self.prep_en_params()
        U, ns, mu = bparams[:-1]

        def H0(kx, ky):
            H = np.zeros((self.n, self.n), dtype=complex)
            H_0 = hamiltonian_opti.H_0(H, kx, ky, dnx, dny, *lparams, *sparams, U, ns, mu)
            return H_0
        
        return H0
    
    def get_Hkin(self, dnx=0, dny=0):
        """Get basic normal state Hamiltonian."""
        
        lparams = self.prep_lat_params()
        sparams, bparams = self.prep_en_params()

        def H0(kx, ky):
            H = np.zeros((self.n, self.n), dtype=complex)
            H_0 = hamiltonian_opti.H_kin(H, kx, ky, dnx, dny, *lparams, *sparams[:-2])
            return H_0
        
        return H0
    
    def get_HBdG(self, dnx=0, dny=0):
        """Get BdG Hamiltonian."""
        lparams = self.prep_lat_params()
        sparams, bparams = self.prep_en_params()
        U, ns, mu, delta= bparams

        def H_B(kx, ky):
            H = np.zeros((self.n, self.n), dtype=complex)
            H_bdg = hamiltonian_opti.HBdG(H, kx, ky, dnx, dny, *lparams, *sparams, U, ns, mu, delta)
            return H_bdg[0]
        
        return H_B

    def get_Hreduced(self, dnx=0, dny=0):
        """Get BdG Hamiltonian for one spin orientation."""
        lparams = self.prep_lat_params()
        sparams, bparams = self.prep_en_params()
        U, ns, mu, delta= bparams

        def H_B(kx, ky):
            H = np.zeros((self.n, self.n), dtype=complex)
            H_bdg = hamiltonian_opti.HBdG(H, kx, ky, dnx, dny, *lparams, *sparams, U, ns, mu, delta)
            return H_bdg[1]
        
        return H_B
<<<<<<< HEAD

    def get_projectedH0(self, P, V0=0, dnx=0, dny=0):
        lparams = self.prep_lat_params()
        sparams, bparams = self.prep_en_params()
        U, ns, mu = bparams[:-1]

        def H0(kx, ky):
            H = np.zeros((self.n, self.n), dtype=complex)
            H_0 = hamiltonian_opti.H_0(H, kx, ky, dnx, dny, *lparams, *sparams, U, ns, mu)
            H_0 = H_0+V0*P
            return H_0
        
        return H0


=======
>>>>>>> 9fb7587 (tlib files)
    
    def get_sc_params(self, nk=41, g=5e-7, HF=True, Nmax=300, Nmin=10, alpha=0.3):
        """Get selfconsistent pairing strength delta, 
        occupation numbers n and on-site energy mu (if filling factor is defined)"""

        lparams = self.prep_lat_params()
        sparams, bparams = self.prep_en_params()
        U, ns, mu, delta= bparams
        karr = np.linspace(0,2*np.pi, nk,endpoint=False)

        dels, ons, mus = sc_AHM.self_consistency_loop(*lparams, *sparams, U, ns, mu, delta, 
                              karr, g, HF, Nmax, Nmin, alpha)
        
        self.delta = dels[:,-1]
        self.ns = ons[:,-1]
        self.mu = mus[:,-1]
        
        return dels, ons, mus
    
    def get_SFW(self, nk=41):
        """Get total, conventional and geometrical Ds=sqrt{det(D_ij)} and tensors D_ij"""

        lparams = self.prep_lat_params()
        sparams, bparams = self.prep_en_params()
        U, ns, mu, delta= bparams
        karr = np.linspace(0,2*np.pi, nk,endpoint=False)

        return superfluid.det_SFWs(*lparams, *sparams, U, ns, mu, delta, karr)

### Model Initializations ###

def _init_square_base(self, N=1, **kwargs):
    """Base initialization for square-lattice-type models"""

    self.t = kwargs.get('t', 1.0)
    self.nu = kwargs.get('nu', 3.0)
    self.T = kwargs.get('T', 0.0)
    
    for param in ['mu', 'delta', 'ns', 'U']:
        value = kwargs.get(param, None)
        if value is None: value = np.zeros(self.n)
        assert np.asarray(value).shape == (self.n,), f"Parameter {param} must be of shape (n,)"
        setattr(self, param, value)


def _init_DSLmodel_base(self, N=1, **kwargs):
    """Base initialization for DSL-type models"""

    self.t = kwargs.get('t', 1.0)
    self.nu = kwargs.get('nu', 3.0)
    self.T = kwargs.get('T', 0.0)
    
    for param in ['mu', 'delta', 'ns', 'U']:
        value = kwargs.get(param, None)
        if value is None: value = np.zeros(self.n)
        assert np.asarray(value).shape == (self.n,), f"Parameter {param} must be of shape (n,)"
        setattr(self, param, value)

### Specific Models ###

class SquareLatticeModel(Model):
    def __init__(self, **kwargs):

        self.lat = lattice.SquareLattice()
        super().__init__(lat=self.lat)

        self.n = self.lat.N**2
        self.dim = 4 * self.n
        _init_square_base(self, 1, **kwargs)


class DSLmodel(Model):
    def __init__(self, N=1, **kwargs):

        self.lat = lattice.DiagonallyStripedLattice(N=N)
        super().__init__(lat=self.lat)

        self.n = self.lat.N**2
        self.dim = 4 * self.n
        _init_DSLmodel_base(self, N, **kwargs)

class dDSLmodel(Model):
    def __init__(self, N=1, **kwargs):

        self.lat = lattice.dDiagonallyStripedLattice(N=N)
        super().__init__(lat=self.lat)

        self.n = self.lat.N**2 - self.lat.N + 1
        self.dim = 4 * self.n
        _init_DSLmodel_base(self, N, **kwargs)

class LiebNmodel(Model):
    def __init__(self, N=1, **kwargs):

        self.lat = lattice.LiebNLattice(N=N)
        super().__init__(lat=self.lat)

        self.n = 2 * self.lat.N - 1
        self.N = self.lat.N
        self.dim = 4 * self.n
        
        _init_square_base(self, N, **kwargs)





