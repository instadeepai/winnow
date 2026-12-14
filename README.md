<a id="readme-top"></a>

<p align="center">
    <a href="https://www.python.org/downloads/release/python-3100/"><img
            src="https://img.shields.io/badge/python-3.10+-blue.svg"
            alt="Python 3.10+"
            style="max-width:100%;"
    ></a>
    <a href="https://docs.astral.sh/ruff"><img
            src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"
            alt="Ruff"
            style="max-width:100%;"
    ></a>
    <a href="https://github.com/pre-commit/pre-commit"><img
            src="https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit"
            alt="pre-commit"
            style="max-width:100%;"
    ></a>
    <a href="https://github.com/instadeepai/winnow/actions"><img
            src="https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/winnowbot/f6df3d7ac249eb608e631192d2efb25e/raw/pytest-coverage-comment.json"
            alt="Test Coverage"
            style="max-width:100%;"
    ></a>
    <a href="https://doi.org/10.5281/zenodo.23469238"><img
            src="https://zenodo.org/badge/DOI/10.5281/zenodo.23469238.svg"
            alt="DOI"
            style="max-width:100%;"
    ></a>
</p>

<!-- PROJECT LOGO -->
<br />
<div align="center">
<h1 align="center">Winnow</h1>

  <p align="center">
    Confidence calibration and FDR control for <i>de novo</i> peptide sequencing
    <br />
    <a href="https://instadeepai.github.io/winnow/"><strong>Explore the docs »</strong></a>
    <br />
    <br />
    <a href="https://github.com/instadeepai/winnow/issues/new?labels=bug&template=bug_report.md">Report bug</a>
    &middot;
    <a href="https://github.com/instadeepai/winnow/issues/new?labels=enhancement&template=feature_request.md">Request feature</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About the project</a>
    </li>
    <li>
      <a href="#installation">Installation</a>
    </li>
    <li>
      <a href="#usage">Usage</a>
    </li>
    <li><a href="#contributing">Contributing</a></li>
  </ol>
</details>

<!-- WORKFLOW DIAGRAM -->
<div align="center">
  <img src="https://raw.githubusercontent.com/instadeepai/winnow/main/docs/assets/winnow_workflow.png" alt="Winnow Workflow" style="max-width:100%;">
  <p>Winnow workflow for confidence calibration and FDR control in <em>de novo</em> peptide sequencing</p>
</div>

<!-- ABOUT THE PROJECT -->
## About the project

<!-- [![Product Name Screen Shot][product-screenshot]](https://example.com) -->
In bottom-up proteomics workflows, peptide sequencing—matching an MS2 spectrum to a peptide—is just the first step. The resulting peptide-spectrum matches (PSMs) often contain many incorrect identifications, which can negatively impact downstream tasks like protein assembly.

To mitigate this, intermediate steps are introduced to:

1. Assign confidence scores to PSMs that better correlate with correctness.
2. Estimate and control the false discovery rate (FDR) by filtering identifications based on confidence scores.

For database search-based peptide sequencing, PSM rescoring and target-decoy competition (TDC) are standard approaches, supported by an extensive ecosystem of tools. However, *de novo* peptide sequencing lacks standardised methods for these tasks.

Winnow aims to fill this gap by implementing the calibrate-estimate framework for FDR estimation. Unlike TDC, this approach is directly applicable to *de novo* sequencing models. Additionally, its calibration step naturally incorporates common confidence rescoring workflows as part of FDR estimation.

Winnow provides both a CLI and a Python package, offering flexibility in performing confidence calibration and FDR estimation.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Installation

### pip

Winnow is published on PyPI as **`winnow-fdr`**. Install with `pip` or a `pip`-compatible tool (e.g. `uv pip install`):

```bash
pip install winnow-fdr
```

or

```bash
uv pip install winnow-fdr
```

### conda

Winnow is also packaged for [Bioconda](https://bioconda.github.io/recipes/winnow-fdr/README.html):

```bash
conda install -c conda-forge -c bioconda winnow-fdr
```

### Container

The Bioconda recipe also produces a [Biocontainer](https://quay.io/repository/biocontainers/winnow-fdr?tab=tags), which is convenient if you run Winnow from a workflow manager such as Nextflow, Snakemake or Galaxy. Tags are `<version>--<build>`, for example:

```bash
docker pull quay.io/biocontainers/winnow-fdr:2.0.0--pyh106432d_0
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- QUICK START -->
## Quick Start

Get started in minutes using the example data in `examples/example_data/`.

```bash
# Train a calibrator on the example data
make train-sample

# Run prediction with the trained model without filtering on an FDR threshold
make predict-sample
```

**Note:** The sample data is minimal (100 spectra) and intended for testing only. The `make` commands shown above are configured for the sample data with adjusted settings (e.g., relaxed FDR threshold). For your own datasets, use the `winnow` commands outlined below.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- USAGE EXAMPLES -->
## Usage

Winnow supports two usage modes:

1. A command-line interface (CLI) with sensible defaults and multiple FDR estimation methods.
2. A configurable and extensible Python package for advanced users.

### CLI

Installing Winnow provides the `winnow` command with four sub-commands:

1. `winnow train` – Performs confidence calibration on a dataset of annotated PSMs, outputting the fitted model checkpoint.
2. `winnow compute-features` – Computes and outputs the feature set for a dataset of PSMs.
3. `winnow predict` – Performs confidence calibration using a fitted model checkpoint (defaults to a pretrained general model from Hugging Face), estimates and controls FDR using the calibrated confidence scores.
4. `winnow diagnose-calibration` – On a labelled holdout, estimates tail expected calibration error (TECE) and signed tail expected calibration error (sTECE) at the FDR operating threshold and optionally writes a reliability diagram.

By default, `winnow predict` uses a pretrained general model ([`InstaDeepAI/winnow-general-model`](https://huggingface.co/InstaDeepAI/winnow-general-model)) hosted on Hugging Face Hub, allowing you to get started immediately without training. You can also specify custom Hugging Face models or use locally trained models.

Winnow uses [Hydra](https://hydra.cc/) for flexible, hierarchical configuration management. All parameters can be configured via YAML files or overridden on the command line:

```bash
# Quick start with defaults
winnow predict

# Override specific parameters
winnow predict fdr_control.fdr_threshold=0.01

# Specify different data source and dataset paths
winnow predict data_loader=mztab dataset.spectrum_path_or_directory=data/spectra.parquet dataset.predictions_path=data/preds.mztab
```

Refer to the [CLI Guide](https://instadeepai.github.io/winnow/cli/) and [Configuration Guide](https://instadeepai.github.io/winnow/configuration/) for details on usage and configuration options.

The [example notebook](https://github.com/instadeepai/winnow/blob/main/examples/getting_started_with_winnow.ipynb) walks through the Python API for the same workflows you can run from the CLI.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTRIBUTING -->
## Contributing

Contributions are what make the open-source community such an amazing place to learn, inspire and create, and we welcome your support! Any contributions you make are **greatly appreciated**.

If you have ideas for enhancements, you can:

- Fork the repository and submit a pull request.
- Open an issue and tag it with "enhancement".

### Contribution process

1. Fork the repository.
2. Create a feature branch (`git checkout -b feat-amazing-feature`).
3. Commit your changes (`git commit -m 'feat: add some amazing feature'`).
4. Push to your branch (`git push origin feat-amazing-feature`).

For more details on the contributing process, see the [Contributing Guide](https://instadeepai.github.io/winnow/contributing/).

Don't forget to give the project a star! Thanks again! :star:

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## BibTeX entry and citation information

If you use Winnow in your research, please cite the [Nature Communications article](https://doi.org/10.1038/s41467-026-80056-z).

```bibtex
@article{daniel2026winnow,
    title = {De novo peptide sequencing rescoring and false discovery rate estimation with {Winnow}},
    author = {Daniel, Jemma and Mabona, Amandla and Knudsen, Henrik Servais Janssen
      and Catzel, Rachel and Eloff, Kevin Michael and Schoof, Erwin M.
      and Lopez Carranza, Nicolas and Jenkins, Timothy P. and Van Goey, Jeroen
      and Kalogeropoulos, Konstantinos},
    journal = {Nature Communications},
    year = {2026},
    month = dec,
    doi = {10.1038/s41467-026-80056-z},
    url = {https://doi.org/10.1038/s41467-026-80056-z}
}
```
