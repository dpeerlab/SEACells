"""The faster Frank-Wolfe updates of ``SEACellsModel`` against the a1173c8 updates.

* ``_K_dot`` (``K`` times a matrix with few non-zeros per column) is bitwise equal to
  the dense product SciPy computes;
* on the CPU, a fit with the sparse products, with or without ``incremental_fw``, gives
  bitwise the same ``A``, ``B`` and RSS at every iteration as the a1173c8 updates
  (``Reference`` below, copied verbatim). ``A`` and ``B`` are built from the vertices
  each Frank-Wolfe step picks, so equal ``A`` and ``B`` mean every step picked the same
  vertex;
* on the GPU (skipped without one), ``incremental_fw`` gives the same hard labels as the
  recomputed products.
"""

import os

import numpy as np
import pytest
import scanpy as sc

from SEACells.model import SEACellsModel

DATA = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "SEACells",
    "data",
    "sample_data.h5ad",
)

try:
    import cupy as cp  # noqa: F401

    _HAS_GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # noqa: BLE001
    _HAS_GPU = False

gpu_required = pytest.mark.skipif(not _HAS_GPU, reason="no CUDA GPU / cupy available")

K_SEACELLS = 30
N_ITERS = 20


class Reference(SEACellsModel):
    """``SEACellsModel`` with the a1173c8 Frank-Wolfe updates and RSS, verbatim."""

    def _updateA(self, B, A_prev):
        xp = self.xp
        n, k = B.shape
        A = A_prev
        t2 = (self.K.dot(B)).T
        t1 = t2.dot(B)
        cols = xp.arange(n)
        t = 0
        while t < self.max_FW_iter:
            G = 2.0 * (t1.dot(A) - t2) - self.l2_penalty * A
            amins = xp.argmin(G, axis=0)
            f = 2.0 / (t + 2.0)
            A = (1.0 - f) * A
            A[amins, cols] += f
            t += 1
        return A

    def _updateB(self, A, B_prev):
        xp = self.xp
        k, n = A.shape
        B = B_prev
        t1 = A.dot(A.T)
        t2 = self.K.dot(A.T)
        cols = xp.arange(k)
        t = 0
        while t < self.max_FW_iter:
            G = 2.0 * (self.K.dot(B).dot(t1) - t2)
            amins = xp.argmin(G, axis=0)
            f = 2.0 / (t + 2.0)
            B = (1.0 - f) * B
            B[amins, cols] += f
            t += 1
        return B

    def compute_RSS(self, A=None, B=None):
        A = self.A_ if A is None else A
        B = self.B_ if B is None else B
        KB = self.K.dot(B)
        cross = float(self._to_host((KB * A.T).sum()))
        C = B.T.dot(KB)
        D = A.dot(A.T)
        quad = float(self._to_host((C * D).sum()))
        return float(np.sqrt(max(self._Mnorm2 - 2.0 * cross + quad, 0.0)))


@pytest.fixture(scope="module")
def ad():
    return sc.read(DATA)


@pytest.fixture(scope="module")
def kernel(ad):
    m = SEACellsModel(ad.copy(), "X_pca", K_SEACELLS, use_gpu=False, verbose=False)
    m.construct_kernel_matrix()
    return m.kernel_matrix


def _init(M, seed):
    rng = np.random.RandomState(seed)
    n = M.shape[0]
    arch = rng.choice(n, K_SEACELLS, replace=False)
    A0 = rng.random((K_SEACELLS, n))
    A0 /= A0.sum(0)
    return arch, A0


def _model(cls, ad, M, use_gpu=False, **kw):
    m = cls(
        ad.copy(),
        "X_pca",
        K_SEACELLS,
        use_gpu=use_gpu,
        verbose=False,
        convergence_epsilon=1e-5,
        **kw,
    )
    m.add_precomputed_kernel_matrix(M)
    return m


def _lockstep(ref, new, arch, A0):
    """initialize both, then step both, comparing after every iteration"""
    ref.initialize(initial_archetypes=arch, initial_assignments=A0.copy())
    new.initialize(initial_archetypes=arch, initial_assignments=A0.copy())
    for it in range(N_ITERS + 1):
        if it:
            ref.step()
            new.step()
        assert np.array_equal(ref.A_, new.A_), f"A differs after iteration {it}"
        assert np.array_equal(ref.B_, new.B_), f"B differs after iteration {it}"
        assert (
            ref.RSS_iters[-1] == new.RSS_iters[-1]
        ), f"RSS differs after iteration {it}"


def test_sparse_products_are_bitwise(ad, kernel):
    m = _model(SEACellsModel, ad, kernel)
    rng = np.random.RandomState(0)
    n = kernel.shape[0]
    X = np.zeros((n, K_SEACELLS))
    # a few non-zeros per column, as Frank-Wolfe leaves them
    for c in range(K_SEACELLS):
        X[rng.choice(n, 5, replace=False), c] = rng.random(5)
    assert np.array_equal(m._K_dot(X), m.K.dot(X))
    assert np.array_equal(m._K_dot(np.ascontiguousarray(X[:, :3])), m.K.dot(X[:, :3]))


@pytest.mark.parametrize(
    "incremental_fw,fw_refresh", [(False, 0), (True, 0), (True, 10)]
)
@pytest.mark.parametrize("seed", [0, 1])
def test_cpu_fit_is_bitwise(ad, kernel, seed, incremental_fw, fw_refresh):
    arch, A0 = _init(kernel, seed)
    _lockstep(
        _model(Reference, ad, kernel),
        _model(
            SEACellsModel,
            ad,
            kernel,
            incremental_fw=incremental_fw,
            fw_refresh=fw_refresh,
        ),
        arch,
        A0,
    )


def test_archetype_cells_tie_exactly(ad, kernel):
    """While B is one-hot, an archetype's own cell has an exactly zero gradient for
    every archetype; the incremental A update must break that tie as t1 @ A does."""
    arch, A0 = _init(kernel, 0)
    m = _model(SEACellsModel, ad, kernel, incremental_fw=True)
    m.initialize(initial_archetypes=arch, initial_assignments=A0.copy())
    n = kernel.shape[0]
    B = np.zeros((n, K_SEACELLS))
    B[arch, np.arange(K_SEACELLS)] = 1.0
    t2 = m.K.dot(B).T
    assert np.all(2.0 * (t2.dot(B) - t2[:, arch]) == 0.0)
    ref = _model(Reference, ad, kernel)
    ref.initialize(initial_archetypes=arch, initial_assignments=A0.copy())
    assert np.array_equal(ref._updateA(B, A0.copy()), m._updateA(B, A0.copy()))


@gpu_required
def test_gpu_incremental_matches_recomputed(ad, kernel):
    arch, A0 = _init(kernel, 0)
    fits = []
    for incremental_fw in (False, True):
        m = _model(
            SEACellsModel, ad, kernel, use_gpu=True, incremental_fw=incremental_fw
        )
        # step rather than fit: fit raises when N_ITERS iterations do not converge
        m.initialize(initial_archetypes=arch, initial_assignments=A0.copy())
        for _ in range(N_ITERS):
            m.step()
        fits.append(m)
    labels = [m.get_hard_assignments()["SEACell"].values for m in fits]
    assert (labels[0] == labels[1]).mean() == 1.0
    assert (
        abs(fits[0].RSS_iters[-1] - fits[1].RSS_iters[-1])
        < 1e-6 * fits[0].RSS_iters[-1]
    )
