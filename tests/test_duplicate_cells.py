"""Exact copies of a cell must not put NaN in the kernel.

The adaptive bandwidth of a cell is its distance to its ``n_neighbors // 2``-th
neighbor (itself included), so a cell with that many exact copies has a zero
bandwidth, and ``0 / 0`` used to put NaN in the kernel: every cell then ended up in
one metacell.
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


@pytest.mark.parametrize("use_gpu", [False, pytest.param(True, marks=gpu_required)])
def test_exact_copies_give_a_finite_kernel(use_gpu):
    ad = sc.read(DATA)
    # on a grid of 1/8, squared distances are exact, so exact copies are at distance 0
    # rather than at a rounding error from each other
    X = np.round(np.asarray(ad.obsm["X_pca"], dtype=np.float32) * 8) / 8
    X[1:8] = X[0]  # cell 0 and 7 exact copies: neighbor 15 // 2 = 7 is at distance 0
    ad.obsm["X_pca"] = X
    np.random.seed(0)
    model = SEACellsModel(ad, "X_pca", 10, use_gpu=use_gpu, verbose=False)
    model.construct_kernel_matrix()
    assert np.isfinite(model._to_host(model.kernel_matrix.data)).all()
    model.fit(min_iter=5, max_iter=50)
    assert np.isfinite(model.RSS_iters).all()
    assert ad.obs["SEACell"].nunique() > 1
