# ⚡ Optimal Steps for Fast Diffeomorphic Shape Registration

[![Tests](https://github.com/scikit-shapes/scikit-shapes/actions/workflows/optimal-steps.yml/badge.svg)](https://github.com/scikit-shapes/scikit-shapes/actions/workflows/optimal-steps.yml)
[![Project page](https://img.shields.io/badge/project%20page-interactive%203D-orange)](https://www.hadrienbigoballand.com/miccai-2026/index.html)
[![Paper](https://img.shields.io/badge/MICCAI%202026-paper-8a2be2)](https://papers.miccai.org/miccai-2026/0739-Paper3666.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/scikit-shapes/scikit-shapes/blob/main/optimal-steps/notebooks/registration_examples.ipynb)

> *Diffeomorphic registration of 3D shapes in about one second: no training data, no landmarks, and no tearing or folding.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/teaser_dark.png">
  <img alt="Left: a vertebra template (surface mesh) deformed onto a target vertebra in about one second. Right: registration of lung vessel trees (point clouds)" src="docs/images/teaser_light.png">
</picture>

This repository is the official implementation of the MICCAI 2026 paper
[**Optimal Steps for Fast Diffeomorphic Shape Registration**](https://papers.miccai.org/miccai-2026/0739-Paper3666.html)
by Hadrien Bigo-Balland, Tom Boeken, and Jean Feydy.
The paper is open access ([Springer version](https://doi.org/10.1007/978-3-032-38186-6_25)), and the
[project page](https://www.hadrienbigoballand.com/miccai-2026/index.html) shows the method and its results in interactive 3D.


## 🌟 Highlights

- **Fast.** Registering two vertebra surface meshes of 10,000 points takes 1.05 ± 0.10 s on an RTX 3090.
  This is about 40 times faster than [Deformetrica](https://www.deformetrica.org/),
  the reference point-based LDDMM implementation, with equal or better accuracy.
- **Topology-preserving.** As in LDDMM, the deformation is the flow of a smooth velocity field,
  i.e. a diffeomorphism of the ambient space: the source mesh is deformed without tearing or folding.
- **Dense correspondences.** The output is the source mesh with displaced vertices and an unchanged
  triangulation. Since all shapes registered from the same template share this triangulation,
  vertex-wise statistics and atlases can be computed directly.
- **No training, no landmarks.** The method requires neither a training set nor manually placed landmarks.
- **Shape-agnostic.** Inputs can be surface meshes, point clouds, or label segmentations.
- **A single function call.** `register()` goes from two raw files to the registered mesh,
  rigid pre-alignment included.


## ℹ️ Overview

`optimal_steps` deforms a source shape onto a target shape. The source is typically an annotated template,
and the target an organ segmented in a patient scan. The registration results can be used to transfer
annotations, landmarks, or measurements from the template to the patient, to compare patients vertex by vertex,
or to build a population atlas.

### How it works

The method is a fast, Gauss–Newton-like solver for Large Deformation Diffeomorphic Metric Mapping (LDDMM).
Rather than optimizing a single geodesic over many quasi-Newton iterations, it repeats three operations
at each kernel radius, from coarse to fine: it matches the source to the target, solves a linear equation
to regularize the resulting displacement field, and deforms the source along the regularized field.
For more details, we refer to Section 2 of the [paper](https://papers.miccai.org/miccai-2026/0739-Paper3666.html).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/approach_dark.png">
  <img alt="Coarse-to-fine optimal steps, compared with a single LDDMM geodesic in shape space" src="docs/images/approach_light.png" width="700">
</picture>
<br>
<em><b>Top:</b> the template before registration and at the end of each kernel radius.<br>
In blue, the kernel weights around one point; below, the 16 intermediate shapes, four per radius.<br>
<b>Bottom:</b> the 16 optimal steps through shape space (blue), versus a single costly LDDMM geodesic (red).</em>
</p>

### Results

| Benchmark | Result |
| --------- | ------ |
| [VerSe](https://github.com/anjany/verse) vertebrae (Table 1 of the paper): 757 surface meshes of 10k points | Chamfer 0.22 ± 0.08 mm, HD95 0.64 ± 0.40 mm, 1.05 s per pair |
| [Lung250M-4B](https://github.com/multimodallearning/Lung250M-4B) vessel trees: point clouds of ~40k points | Mean landmark error 3.08 mm (state of the art: ~2 mm), ~20 s per pair, without tuning or specialized preprocessing (proof of concept) |
| VerSe statistical shape model: 978 vertebrae, 24 levels | Mean shapes and modes of variation in 17 min on one workstation |

![Atlas of mean vertebrae built on the VerSe dataset, from C1 to L5](docs/images/atlas.png)

> [!NOTE]
> **Limitations.** The method registers complete shapes. Partial overlaps, such as a scan that misses half of an organ, are not yet supported.


### ✍️ Authors

[Hadrien Bigo-Balland](https://www.hadrienbigoballand.com/)¹, [Tom Boeken](https://www.aphp.fr/dr-boeken-tom)¹˒², and [Jean Feydy](https://www.jeanfeydy.com/)¹<br>
ORCID: [Bigo-Balland](https://orcid.org/0009-0009-2270-6227) · [Boeken](https://orcid.org/0000-0003-2990-5180) · [Feydy](https://orcid.org/0000-0001-6049-563X)

¹ Inria, Université Paris Cité, Inserm, HeKA<br>
² Department of Vascular and Oncological Interventional Radiology, Hôpital Européen Georges Pompidou, AP-HP


## 🚀 Usage

> 👉 **New here?** Run the experiments of the paper in the notebook [`notebooks/registration_examples.ipynb`](notebooks/registration_examples.ipynb),
> in Jupyter or [Google Colab](https://colab.research.google.com/github/scikit-shapes/scikit-shapes/blob/main/optimal-steps/notebooks/registration_examples.ipynb).

The following example registers a C7 vertebra template onto the C7 vertebra of a VerSe scan.

```py
from optimal_steps import register, load_example

# Download the example files: a template mesh (.ply) and a CT segmentation (.nii.gz)
example = load_example("vertebra")
print(example["source"], example["target"])  # local paths of the two files

# 7 is the label of C7 in the segmentation
result = register(example["source"], example["target"], target_label=7)
result.deformed_mesh.plot()  # pyvista.PolyData: the template deformed onto the target
```

<p align="center">
  <img alt="The C7 template (red) deforms through the registration steps until it matches the target vertebra (blue)" src="docs/images/registration_morph.webp" width="700">
</p>

To register your own shapes, pass the paths of your files, or `pyvista.PolyData` objects, to `register()`:

```py
result = register("my_template.ply", "my_seg.nii.gz", target_label=3)
```

Inputs can be surface meshes (`.ply`, `.vtk`, `.stl`, `.obj`, or any format read by PyVista),
point clouds (`.xyz`, `.pts`, `.csv`), or segmentations (`.nii`, `.nii.gz`, `.mha`, `.mhd`).

> [!WARNING]
> **Units.** The default kernel radii, `sigma_init=30` and `sigma_final=7`, are in millimeters.
> Shapes in meters, as produced by many photogrammetry pipelines, must be converted to millimeters,
> or the radii scaled accordingly. For vertebrae, the paper uses smaller radii:
>
> ```py
> from optimal_steps import RegistrationConfig
> result = register(source, target, config=RegistrationConfig(sigma_init=10, sigma_final=4))
> ```

All the parameters are documented in `help(register)` and `help(RegistrationConfig)`.
The same registration is available from the command line:

```bash
register-shapes --source my_template.ply --target my_seg.nii.gz --target_label 3
```


## ⬇️ Installation

```bash
pip install "git+https://github.com/scikit-shapes/scikit-shapes.git#subdirectory=optimal-steps"
```

This command installs the `optimal_steps` package and the `register-shapes` command.

**Requirements:** Python 3.10 or later, on Linux or macOS, with an NVIDIA GPU (CUDA) or on CPU.
Native Windows is untested: on Windows, use [WSL2](https://learn.microsoft.com/windows/wsl/install).
Kernel operations rely on [KeOps](https://www.kernel-operations.io/keops/).

- **GPU**: first install the [PyTorch build](https://pytorch.org/get-started/locally/) that matches your CUDA version.
- **First run**: KeOps compiles its kernels once per machine, which takes 1–2 min.
- **CPU**: registration is 10 to 100 times slower. Each run prints the device in use.
  Apple Silicon Macs run on CPU, because KeOps has no Metal backend.
- **Reproducing the paper**: clone the repository instead, as described [below](#-reproducing-the-experiments-of-the-paper).

<details>
<summary>macOS note</summary>

On macOS, importing `optimal_steps` configures the compiler that KeOps uses. Without this configuration,
compilation fails with `'cmath' file not found`. Scripts that also import `pykeops` must therefore import `optimal_steps` first.
</details>


## 💭 Feedback and Contributing

Please report bugs, shapes that do not register well, and feature requests as
[issues](https://github.com/scikit-shapes/scikit-shapes/issues).
Questions about the method and results on new kinds of data are welcome in the
[discussions](https://github.com/scikit-shapes/scikit-shapes/discussions).
To contribute code, see the [scikit-shapes contributing guide](https://scikit-shapes.github.io/scikit-shapes/contributing.html).


## 🔬 Reproducing the experiments of the paper

| Experiment | Script | Data | Time (RTX 3090) |
| ---------- | ------ | ---- | --------------- |
| One vertebra and one lung tree | `notebooks/registration_examples.ipynb` | Included | seconds |
| Vertebrae: Table 1 and atlases | `register_vertebrae.py` | VerSe'20 (see below) and 24 templates, downloaded automatically from [Zenodo](https://doi.org/10.5281/zenodo.22940731) | ~17 min for the 978 test vertebrae |
| Lung vessel trees: landmark error | `register_lungs.py` | [Lung250M-4B](https://github.com/multimodallearning/Lung250M-4B) `cloudsTs/` and `lms_validation.pth` | ~12 min for the 27 test cases |

Clone the repository and install the package:

```bash
git clone https://github.com/scikit-shapes/scikit-shapes.git
cd scikit-shapes/optimal-steps
conda env create -f environment.yml && conda activate diffeo_registration_env   # exact paper environment (optional)
pip install -e ".[notebook]"
```

**VerSe'20.** Only the segmentations (`derivatives/`) are needed, and can be downloaded with:

```bash
curl -O https://s3.bonescreen.de/public/VerSe-complete/dataset-verse20test.zip   # 14 GB
unzip dataset-verse20test.zip "dataset-03test/derivatives/*" -d data/verse
```

**Lung250M-4B.** Download the test point clouds (`cloudsTs/`) from the
[dataset page](https://cloud.imi.uni-luebeck.de/s/s64fqbPpXNexBPP), and the landmarks with:

```bash
curl -LO https://raw.githubusercontent.com/multimodallearning/Lung250M-4B/main/evaluation/lms_validation.pth
```

The experiments are then run with:

```bash
python register_vertebrae.py --dataset_root data/verse --parts dataset-03test           # all 24 labels
python register_vertebrae.py --labels 7 --skip_registration --n_modes 5                 # compute one atlas from existing registrations
python register_lungs.py --data_dir cloudsTs --landmarks lms_validation.pth            # lung trees
```

Results are in the `results/` folder:

- `results/vertebrae/L<label>/`: registrations, `results.csv`, `atlas_mean.ply`,
  `atlas_mode<k>_{minus,plus}2sd.ply`, and `atlas_pca.npz`;
- `results/lungs/`: `tre.csv` and the displacements of each case.

Interrupted runs can be restarted.

**Batch registration of your own shapes.** List the pairs in a CSV file such as
[`examples/manifest_example.csv`](examples/manifest_example.csv) and run `register_batch.py`
(`register_pair.py` for a single pair). For each pair, the script saves the deformed mesh and reports
the Chamfer distance, the HD95, and the variance of the log-Jacobian. Both scripts use the vertebra setting of the paper by default.


## 📝 Citation

If you use this code, please cite:

```bibtex
@InProceedings{BigHad_Optimal_MICCAI2026,
        author = { Bigo-Balland, Hadrien AND Boeken, Tom AND Feydy, Jean},
        title = { { Optimal Steps for Fast Diffeomorphic Shape Registration } },
        booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
        year = {2026},
        publisher = {Springer Nature Switzerland},
        volume = {LNCS 16889},
        month = {September},
        pages = {257 -- 267}
}
```


## ⚖️ License

The code is released under the MIT license (see [`LICENSE`](LICENSE)).

The vertebra templates, in `data/templates_vertebrae/` and in the Zenodo record, are derived from
[BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/desc.html)
(© The Database Center for Life Science, CC BY 4.0; Mitsuhashi et al., *Nucleic Acids Res.* 2008).
They were refined by Loop subdivision and uniform remeshing, and are distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The included data come from [VerSe](https://github.com/anjany/verse) (CC BY-SA 4.0) and
[Lung250M-4B](https://github.com/multimodallearning/Lung250M-4B) (see its license).
Please cite the corresponding papers when using them.
