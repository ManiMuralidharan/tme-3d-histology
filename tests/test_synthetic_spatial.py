import numpy as np

from tme3d.pipeline import run_sample
from tme3d.synthetic import make_synthetic_sample

CH = {"tumor": 0, "immune": 1, "vessel": 2}


def _feat(**kw):
    st, tr = make_synthetic_sample(**kw)
    return run_sample(st, CH, tr["voxel_size"], "s", "p")["features"].iloc[0]


def test_infiltration_continuum_orders_core_density():
    d = [_feat(infiltration=f, seed=1).immune_density_core_per_mm3 for f in (0.1, 0.5, 0.9)]
    assert d[0] < d[1] < d[2]


def test_tls_clusters_detected_without_false_positives():
    assert _feat(infiltration=0.9, n_tls=0, seed=7).n_tls_like_clusters == 0
    assert _feat(infiltration=0.5, n_tls=1, seed=2).n_tls_like_clusters >= 1
