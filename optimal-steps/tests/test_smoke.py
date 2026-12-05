"""Smoke test: the README example runs end to end on CPU, on a light setting.

Run from optimal-steps/:  pytest tests/
"""

import numpy as np

from optimal_steps import RegistrationConfig, load_example, register
from optimal_steps.metrics import chamfer_hd95


def test_vertebra_example_cpu():
    example = load_example("vertebra")
    config = RegistrationConfig(
        sigma_init=10.0,
        sigma_final=4.0,
        n_scales=2,
        outer_steps=2,
        use_fpfh=True,
        fpfh_weight=[0.1, 0.3],
        fpfh_radius=10.0,
        normal_weight=0.05,
        use_symmetric_correspondences=True,
        trust_symmetric=0.7,
        device="cpu",
    )
    result = register(
        example["source"],
        example["target"],
        target_label=example["target_label"],
        max_points=2000,
        config=config,
    )

    # Dense correspondences: same vertices and triangles as the source
    assert (
        result.deformed_points.shape
        == np.asarray(result.source_mesh.points).shape
    )
    assert np.array_equal(result.deformed_mesh.faces, result.source_mesh.faces)
    assert np.isfinite(result.deformed_points).all()

    # The registration brings the source closer to the target
    before, _ = chamfer_hd95(result.source_mesh, result.target_mesh)
    after, _ = chamfer_hd95(result.deformed_mesh, result.target_mesh)
    assert after < before
    assert after < 1.0  # mm; ~0.2 mm with the full setting of the paper
