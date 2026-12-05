"""register(): pre-alignment and diffeomorphic registration of a source onto a target."""

import time
from dataclasses import dataclass, fields

import numpy as np
import pyvista as pv
import torch

from .alignment import align_rigid
from .config import RegistrationConfig
from .geometry import add_xy_tcoords_vtk
from .io import load_input
from .model import DiffeomorphicRegistration


@dataclass
class RegistrationResult:
    """Output of register().

    Attributes:
        deformed_points: (N, 3) array, the source vertices after registration.
        source_mesh: The source, after the rigid alignment and scaling if rigid_align=True.
        deformed_mesh: The source mesh with deformed_points as vertices; the triangulation
            is unchanged.
        rigid_transform: (4, 4) rigid transform of the pre-alignment, or None.
        scale_factors: (3,) anisotropic scale factors of the pre-alignment, or None.
        timings: Duration in seconds of each stage ("data_loading", "rigid_alignment",
            "non_rigid").
        trajectory_q: Positions of the source points along the registration, with
            return_history=True.
        model: The DiffeomorphicRegistration object, with return_history=True.
        target_mesh: The target, as loaded (e.g. extracted from a segmentation).
    """

    deformed_points: np.ndarray
    source_mesh: pv.PolyData
    deformed_mesh: pv.PolyData
    rigid_transform: np.ndarray | None
    scale_factors: np.ndarray | None
    timings: dict
    trajectory_q: np.ndarray | None = None
    model: DiffeomorphicRegistration | None = None  # with return_history=True
    target_mesh: pv.PolyData | None = None


def register(
    source: str | pv.PolyData,
    target: str | pv.PolyData,
    source_landmark_indices: np.ndarray | None = None,
    target_landmark_indices: np.ndarray | None = None,
    config: RegistrationConfig | None = None,
    source_label: int | None = None,
    target_label: int | None = None,
    max_points: int | None = None,
    rigid_align: bool = True,
    return_history: bool = False,
    source_features: np.ndarray | torch.Tensor | None = None,
    target_features: np.ndarray | torch.Tensor | None = None,
) -> RegistrationResult:
    """Register a source shape onto a target shape.

    The source is first aligned on the target (RANSAC on FPFH features, ICP, and
    anisotropic scaling), then deformed by the optimal steps of the paper, coarse to fine.

    Args:
        source: Source shape, typically a template: a file path or a pyvista.PolyData.
            Meshes and point clouds in any format read by PyVista (.ply, .vtk, .vtp, .stl,
            .obj, ...), point clouds in .xyz, .pts or .csv, and segmentations in .nii,
            .nii.gz, .mha or .mhd. A shape without faces is treated as a point cloud,
            for which FPFH features, normals and plane metrics are disabled.
        target: Target shape, same formats as source.
        source_landmark_indices, target_landmark_indices: Indices of corresponding source
            and target vertices, pulled together with weight config.landmark_weight.
        config: Registration parameters; RegistrationConfig() by default. The default
            kernel radii are in millimeters.
        source_label, target_label: Label to extract when the shape is a segmentation.
        max_points: Largest number of target points, when the target is a file: larger
            meshes are decimated, larger point clouds subsampled. The source is kept as is.
        rigid_align: Pre-align the source on the target.
        return_history: Also return the trajectory of the source points and the model.
        source_features, target_features: Optional (N, D) and (M, D) per-point features,
            added to the matching with weight config.feature_weight.

    Returns:
        A RegistrationResult; result.deformed_mesh is the registered source.
    """

    if config is None:
        config = RegistrationConfig()

    timings: dict = {}

    t0 = time.perf_counter()
    if isinstance(source, str):
        src_mesh, src_has_conn = load_input(
            source,
            label=source_label,
            max_points=None,  # we don't want to decimate the template
        )
    else:
        src_mesh = source
        src_has_conn = source.faces.size > 0  # False for a point cloud

    if isinstance(target, str):
        tgt_mesh, tgt_has_conn = load_input(
            target, label=target_label, max_points=max_points
        )
    else:
        tgt_mesh = target
        tgt_has_conn = target.faces.size > 0  # False for a point cloud

    timings["data_loading"] = time.perf_counter() - t0

    if src_has_conn:
        add_xy_tcoords_vtk(src_mesh)

    has_connectivity = src_has_conn and tgt_has_conn

    if not has_connectivity:
        import warnings

        warnings.warn(
            "Input is a raw point cloud: FPFH, normals and plane metrics disabled.",
            UserWarning,
        )
        config = RegistrationConfig(
            **{
                **{f.name: getattr(config, f.name) for f in fields(config)},
                "use_fpfh": False,
                "metric_type": "point2point",
                "normal_weight": 0.0,
            }
        )

    rigid_transform = None
    scale_factors = None
    if rigid_align:
        t0 = time.perf_counter()
        src_mesh, rigid_transform, scale_factors = align_rigid(src_mesh, tgt_mesh)
        timings["rigid_alignment"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    reg = DiffeomorphicRegistration(
        src_mesh,
        tgt_mesh,
        config,
        source_landmark_indices=source_landmark_indices,
        target_landmark_indices=target_landmark_indices,
        source_features=source_features,
        target_features=target_features,
    )
    result = reg.run(return_history=return_history)
    timings["non_rigid"] = time.perf_counter() - t0

    trajectory_q = None
    model = None
    if return_history:
        warped_pts_tensor, traj_q, traj_p = result
        trajectory_q = traj_q.detach().cpu().numpy()
        model = reg
    else:
        warped_pts_tensor = result

    warped_pts = warped_pts_tensor.detach().cpu().numpy()
    deformed_mesh = src_mesh.copy()
    deformed_mesh.points = warped_pts

    return RegistrationResult(
        deformed_points=warped_pts,
        source_mesh=src_mesh,
        deformed_mesh=deformed_mesh,
        rigid_transform=rigid_transform,
        scale_factors=scale_factors,
        timings=timings,
        trajectory_q=trajectory_q,
        model=model,
        target_mesh=tgt_mesh,
    )
