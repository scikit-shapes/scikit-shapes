"""Example data, downloaded on first use and cached by pooch.

    from optimal_steps import register
    from optimal_steps.datasets import load_example

    example = load_example("vertebra")
    result = register(example["source"], example["target"], target_label=example["target_label"])

The files are those of the repository's ``data/`` folder, fetched from GitHub so that
the examples also work after ``pip install git+...`` (without a clone). Inside a clone,
the local copies are used and nothing is downloaded.
"""

from __future__ import annotations

from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/scikit-shapes/scikit-shapes/main/optimal-steps/"

# Path relative to optimal-steps/ -> sha256
_FILES = {
    "data/templates_vertebrae/template_7.ply":
        "7e79bd26f4685e467eca52cead3bda07026efedadcdc1c2dde57c7637ce7ae3e",
    "data/verse/dataset-01training/derivatives/sub-gl090/sub-gl090_dir-ax_seg-vert_msk.nii.gz":
        "0e27e9df7e6764e968026bcf265a2de0a33b901f15b87798f33f4e9e28952586",
    "data/lungs/lung250m4b_case_056.npz":
        "15dba7d6ceaa8fd8f6b85a5a19ac3ed92985eef72cea2a80e98ea5e2caeb60c1",
}

EXAMPLES = {
    # C7 template (BodyParts3D, CC BY 4.0) onto the C7 vertebra of VerSe scan sub-gl090 (CC BY-SA 4.0)
    "vertebra": {
        "source": "data/templates_vertebrae/template_7.ply",
        "target": "data/verse/dataset-01training/derivatives/sub-gl090/sub-gl090_dir-ax_seg-vert_msk.nii.gz",
        "target_label": 7,
    },
    # Lung250M-4B case 056: inspiration / expiration vessel trees and landmarks (see its license)
    "lungs": {
        "file": "data/lungs/lung250m4b_case_056.npz",
    },
}

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _fetch(relpath: str) -> str:
    local = _REPO_ROOT / relpath
    if local.exists():
        return str(local)

    import pooch

    return pooch.retrieve(
        BASE_URL + relpath,
        known_hash=f"sha256:{_FILES[relpath]}",
        fname=Path(relpath).name,
        path=pooch.os_cache("optimal_steps"),
        progressbar=False,
    )


def load_example(name: str = "vertebra") -> dict:
    """Paths of an example pair, downloaded on first use.

    Args:
        name: ``"vertebra"`` (source mesh + target segmentation, with ``target_label``)
            or ``"lungs"`` (one ``.npz`` file with both vessel trees, see
            ``notebooks/registration_examples.ipynb``).

    Returns:
        A dict of local file paths (``str``), plus ``target_label`` for ``"vertebra"``.
    """
    if name not in EXAMPLES:
        raise ValueError(f"Unknown example {name!r}; choose from {sorted(EXAMPLES)}.")
    return {
        key: _fetch(value) if isinstance(value, str) else value
        for key, value in EXAMPLES[name].items()
    }
