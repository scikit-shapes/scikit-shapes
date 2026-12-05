"""Plotly helpers for registration_examples.ipynb.

Plotly works in Jupyter, JupyterLab, VS Code and Colab without an X server. All views
use an orthographic projection; in the side-by-side plots, both views start from the
same camera.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SOURCE_COLOR = "rgb(217, 38, 38)"
TARGET_COLOR = "rgb(84, 155, 235)"
AV_COLORS = [[0, "rgb(217, 38, 38)"], [1, "rgb(40, 90, 200)"]]  # arteries / veins

ORTHO = dict(projection=dict(type="orthographic"))
SCENE = dict(
    aspectmode="data",
    xaxis_visible=False,
    yaxis_visible=False,
    zaxis_visible=False,
    camera=ORTHO,
)
# Frontal view of the lungs: x runs left-right, y from the apex to the base.
LUNG_CAMERA = dict(eye=dict(x=0, y=0, z=-1.6), up=dict(x=0, y=-1, z=0))


def mesh_trace(
    mesh,
    color=None,
    name=None,
    opacity=1.0,
    intensity=None,
    cell_values=False,
    colorscale="Viridis",
    cmin=None,
    cmax=None,
    colorbar_title=None,
    showscale=True,
):
    """A triangle mesh (pyvista.PolyData), in one color or colored by per-vertex/cell values."""
    faces = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
    pts = np.asarray(mesh.points)
    if intensity is None:
        kwargs = dict(color=color)
    else:
        kwargs = dict(
            intensity=intensity,
            intensitymode="cell" if cell_values else "vertex",
            colorscale=colorscale,
            cmin=cmin,
            cmax=cmax,
            showscale=showscale,
            colorbar=dict(title=colorbar_title, len=0.6),
        )
    return go.Mesh3d(
        x=pts[:, 0],
        y=pts[:, 1],
        z=pts[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        name=name,
        opacity=opacity,
        showlegend=name is not None,
        flatshading=False,
        lighting=dict(ambient=0.35, diffuse=0.8, specular=0.3, roughness=0.5),
        **kwargs,
    )


def cloud_trace(
    points,
    color=None,
    values=None,
    name=None,
    size=1.5,
    opacity=1.0,
    colorscale=AV_COLORS,
    showscale=False,
):
    """A point cloud, in one color or colored by per-point values."""
    marker = dict(size=size, opacity=opacity)
    if values is not None:
        marker.update(color=values, colorscale=colorscale, showscale=showscale)
    else:
        marker.update(color=color)
    return go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode="markers",
        marker=marker,
        name=name,
        showlegend=name is not None,
    )


def segments_trace(a, b, name=None, color="black", width=3):
    """Segments joining a[i] to b[i]."""
    seg = np.full((3 * len(a), 3), np.nan)  # NaN rows break the line between pairs
    seg[0::3], seg[1::3] = a, b
    return go.Scatter3d(
        x=seg[:, 0],
        y=seg[:, 1],
        z=seg[:, 2],
        mode="lines",
        line=dict(color=color, width=width),
        name=name,
    )


def show(traces, title=None, height=550):
    """One 3D view."""
    fig = go.Figure(traces)
    fig.update_layout(
        title=title,
        scene=SCENE,
        height=height,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(x=0.01, y=0.95),
    )
    fig.show()


def side_by_side(left, right, titles, title=None, height=550, camera=None):
    """Two 3D views starting from the same camera.

    Traces with the same name share one legend entry, which shows or hides them in
    both views.
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}] * 2],
        horizontal_spacing=0.02,
        subplot_titles=titles,
    )
    for col, traces in ((1, left), (2, right)):
        for t in traces:
            if t.name is not None:
                t.update(legendgroup=t.name, showlegend=col == 1)
            fig.add_trace(t, row=1, col=col)
    scene = dict(SCENE, camera=dict(ORTHO, **(camera or {})))
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=0, r=0, t=60, b=0),
        legend=dict(x=0.01, y=0.98),
        scene=scene,
        scene2=scene,
    )
    fig.show()


def slider(frames, fixed, title=None, height=600, camera=None):
    """A 3D view with a slider over frames.

    frames: list of (label, trace) pairs, the moving shape at each step.
    fixed: trace shown in every frame (the target).
    """
    labels = [label for label, _ in frames]
    fig = go.Figure(
        data=[frames[0][1], fixed],
        frames=[go.Frame(data=[trace, fixed], name=label) for label, trace in frames],
    )
    step_args = dict(mode="immediate", frame=dict(duration=0, redraw=True))
    fig.update_layout(
        scene=dict(SCENE, camera=dict(ORTHO, **(camera or {}))),
        height=height,
        margin=dict(l=0, r=0, t=40, b=0),
        title=title,
        legend=dict(x=0.01, y=0.95),
        sliders=[
            dict(
                steps=[
                    dict(method="animate", label=lab, args=[[lab], step_args])
                    for lab in labels
                ],
                currentvalue=dict(prefix=""),
                pad=dict(t=10),
            )
        ],
    )
    fig.show()
