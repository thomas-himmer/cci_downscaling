# cci_downscaling

[![license](https://img.shields.io/badge/license-MIT-green)](https://github.com/thomas-himmer/cci_downscaling/blob/main/LICENSE)

This repository contains Python code for downscaling ESA CCI Soil Moisture data using machine learning.

## Overview

The code consists of the following python files/scripts:

- [`downscaling_esaccism.py`](cci_downscaling/downscaling_esaccism.py): Main script for running the downscaling procedure for coarse-to-medium (C2M) and medium-to-high (M2H) resolution.
- [`ML_downscaling_esaccism.py`](cci_downscaling/ML_downscaling_esaccism.py): Contains most of the ML related tasks including extraction of training data, training the model, parameter tuning and model deployment.
- [`preprocess/`](cci_downscaling/preprocess): Includes code for preprocessing data before each model run as well as for preparing the ancillary datasets.
- [`reader.py`](cci_downscaling/reader.py): Utilities and functions for reading the different datasets.
- [`plotting.py`](cci_downscaling/plotting.py): Provides functions for quickly visualizing the results.

## Dependencies

The code relies on the following Python libraries:
<p>
  <a href="https://numpy.org"><img src="https://img.shields.io/badge/NumPy%20-%2314354C.svg?&style=for-the-badge&logo=numpy&logoColor=blue"/></a>
  <a href="https://pandas.pydata.org"><img src="https://img.shields.io/badge/Pandas%20-%2314354C.svg?&style=for-the-badge&logo=pandas&logoColor=blue"/></a>
  <a href="https://docs.xarray.dev"><img src="https://img.shields.io/badge/xarray%20-%2314354C.svg?&style=for-the-badge&logo=xarray&logoColor=blue"/></a>
  <a href="https://scipy.org"><img src="https://img.shields.io/badge/scipy%20-%2314354C.svg?&style=for-the-badge&logo=scipy&logoColor=blue"/></a>
  <a href="https://scikit-learn.org"><img src="https://img.shields.io/badge/sklearn%20-%2314354C.svg?&style=for-the-badge&logo=scikit-learn&logoColor=blue"/></a>
  <a href="https://scikit-optimize.github.io"><img src="https://img.shields.io/badge/skopt%20-%2314354C.svg?&style=for-the-badge&logo=scikit-optimize&logoColor=blue"/></a>
  <a href="https://matplotlib.org"><img src="https://img.shields.io/badge/Matplotlib%20-%2314354C.svg?&style=for-the-badge&logo=matplotlib&logoColor=blue"/></a>
</p>

## Installation
Clone the repository, then use a package manager like conda or mamba (recommendation: [Miniforge](https://github.com/conda-forge/miniforge)) to install the required dependencies with the provided platform-specific environment file:

For Windows:
```bash
mamba env create -f environment_windows.yml
```
For Linux:
```bash
mamba env create -f environment_linux.yml
```

___
<details>
  <summary>Common setup hurdles and how to fix them</summary>
  <p>
    <mark>AttributeError: module 'numpy' has no attribute 'int'.</mark> when fitting the optimizer in <mark>hp_opt_rf.fit(X, Y_r)</mark> => replace all occurences of "np.int" with "int" in <mark>~/miniforge3/envs/cci_downscaling/lib/python3.1/site-packages/skopt/space/transformers.py</mark> (see https://github.com/scikit-optimize/scikit-optimize/issues/1200)
  </p>
  
</details>

## License
Copyright 2024 TU Wien, Department of Geodesy and Geoinformation

[LICENSE](LICENSE)
