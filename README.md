# Spectrome Extension: Learning Spectral Graph Models

**Harshil Shah**

An extension of the Spectral Graph Model (SGM) investigating learnable spectral filters for modeling whole-brain neural dynamics.

## Overview

The Spectral Graph Model (SGM) provides a low-dimensional, analytical framework for predicting the brain's functional activity from its structural connectome. By combining spectral graph theory with a model of neural dynamics, the SGM relates the structural organization of the brain to its observed frequency spectra.

This project investigates the extent to which the analytical components of the SGM can be generalized through machine learning while retaining its underlying graph-theoretic structure.

In particular, the research explores the following questions:

- How much of the model's predictive performance is attributable to its analytical filter formulation?
- Can learned spectral filters better capture empirical neural activity?
- What are the trade-offs between analytical constraints, model expressivity, generalization, and interpretability?
- How does predictive performance change as progressively fewer constraints are imposed on the filter?

To investigate these questions, this repository extends the original SGM with a differentiable PyTorch implementation and a family of learnable frequency-domain filters.

## Learned Spectral Graph Model

The original SGM incorporates analytically defined filters governing local and graph-level neural dynamics.

The differentiable implementation enables these components to be replaced with trainable functions while preserving the remaining mathematical structure of the model.

The experiments learn the excitatory graph filter, the local filter, or both. A filter that is not learned keeps its analytical form, which isolates the effect of the learned one.

### Filter architectures

| Filter              | Description                                                     |
| ------------------- | --------------------------------------------------------------- |
| Analytical          | Original analytical SGM filter                                  |
| Gamma               | Fixed-shape gamma filter with a learnable time constant         |
| Gamma with gain     | Gamma filter with a learnable time constant and amplitude       |
| Generalized Gamma   | Gamma filter with learnable time constant, shape, and amplitude |
| MLP                 | Neural network parameterization of the frequency response       |
| Free complex filter | Independently learnable complex values at each frequency bin    |
| Correction          | Analytical filter × (1 + a learned MLP or per-bin change), starting at the analytical model |

These architectures provide different levels of flexibility, ranging from physiologically motivated analytical formulations to comparatively unconstrained learned representations.

## Experimental Framework

The models are evaluated using empirical magnetoencephalography (MEG) data from a cohort of 36 subjects.

The experimental framework includes:

- Differentiable implementation of the SGM forward equations.
- Subject-level leave-one-out cross-validation.
- Nested cross-validation protocols for model and hyperparameter selection.
- Comparison of held-out spectral correlations across filter architectures.
- Statistical analysis of paired subject-level performance.
- Experiments investigating the effects of filter parameterization and model constraints.

The objective is to evaluate both predictive performance and the implications of relaxing the analytical assumptions underlying the original model.

## Repository Structure

| Path                                                  | Description                                                                        |
| ----------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `spectrome/forward/network_transfer_torch.py`         | Differentiable PyTorch implementation of the SGM forward model                     |
| `spectrome/filters/`                                  | Analytical and learned filter architectures                                        |
| [`spectrome/learning/`](spectrome/learning/README.md) | Data preparation, training, cross-validation, evaluation, and statistical analysis |
| `configs/`                                            | Named TOML experiments and evaluation protocols                                 |
| [`results/`](results/README.md)                       | Experiment index and locally generated results                                     |
| `presentations/`                                      | Research presentations and results-packet generation                               |
| `spectrome/notebooks/`                                | Examples and analyses from the original Spectrome implementation                   |
| `spectrome/data/`                                     | Structural connectome and empirical MEG data                                       |

## Installation

Clone this repository and create the Conda environment:

```bash
conda env create -f environment.yml
conda activate spectrome
pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest -m "not slow"
```

To update an existing environment:

```bash
conda env update -n spectrome -f environment.yml
```

See the [learning and experimentation guide](spectrome/learning/README.md) for instructions on running training experiments, evaluating models, and reproducing analyses.

## Original Spectrome Repository

This repository is a research extension and fork of [Raj-Lab-UCSF/spectrome](https://github.com/Raj-Lab-UCSF/spectrome), originally developed by:

- [Xihe Xie](https://github.com/axiezai)
- [Megan J. Stanley](https://github.com/megstanley)
- [Pablo F. Damasceno](https://github.com/pfdamasceno)

The name *Spectrome* combines the words *spectrum* and *connectome*. The original package implements the Spectral Graph Model, a hierarchical, linear model of brain activity that uses the graph spectrum of the structural connectome to predict macroscopic neural oscillations.

The model provides an analytical relationship between brain structure and function using a small number of global parameters, offering an alternative to high-dimensional numerical simulations of neural dynamics.

The original implementation, data, and example notebooks form the foundation of the research presented in this fork.

### Original Publications

1. Ashish Raj, Chang Cai, Xihe Xie, Eva Palacios, Julia Owen, Pratik Mukherjee, and Srikantan Nagarajan. **Spectral Graph Theory of Brain Oscillations.** *Human Brain Mapping*, 2020.

   [Published paper](https://doi.org/10.1002/hbm.24991) · [Preprint](https://www.biorxiv.org/content/10.1101/589176v3)

2. Xihe Xie, Chang Cai, Pablo Damasceno, Srikantan Nagarajan, and Ashish Raj. **Emergence of Canonical Functional Networks from the Structural Connectome.** *NeuroImage*, 2021.

   [Published paper](https://doi.org/10.1016/j.neuroimage.2021.118190)

### Original Software Citation

Xihe Xie, Megan J. Stanley, & Pablo F. Damasceno. (2019). *Raj-Lab-UCSF/spectrome: Spectral Graph Model of Connectomes* (Version 0.15). Zenodo.

[https://doi.org/10.5281/zenodo.3532497](https://doi.org/10.5281/zenodo.3532497)

Please cite the original publications and software when using the underlying Spectral Graph Model.
