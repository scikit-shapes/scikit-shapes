"""Point spacing of meshes and point clouds.

Run from optimal-steps/:  pytest tests/
"""

import numpy as np
import pyvista as pv

from optimal_steps import get_average_edge_length


def test_point_spacing_of_a_mesh_is_its_mean_edge_length():
    # Unit square split into two triangles: 4 sides of length 1 and a diagonal of sqrt(2)
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float
    )
    faces = np.hstack([[3, 0, 1, 2], [3, 0, 2, 3]])
    square = pv.PolyData(points, faces)
    assert np.isclose(get_average_edge_length(square), (4 + np.sqrt(2)) / 5)


def test_point_spacing_of_a_point_cloud_is_finite():
    # Regular grid of spacing 2: every point has a neighbour at distance 2
    x = np.arange(5) * 2.0
    grid = np.stack(np.meshgrid(x, x, x), axis=-1).reshape(-1, 3)
    spacing = get_average_edge_length(pv.PolyData(grid))
    assert np.isclose(spacing, 2.0)
