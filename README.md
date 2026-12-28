# ML-CompetitiveLearning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)

A from-scratch exploration of competitive neural networks and associative-memory models on the MNIST digit dataset. The pipeline compares classical unsupervised, prototype-based, and pattern-recall methods without using a neural-network training framework.

Repository: [mahdigholizadeh/ML-CompetitiveLearning](https://github.com/mahdigholizadeh/ML-CompetitiveLearning)

## Overview

The project implements and evaluates the following methods:

| Method | Role | Implementation |
|---|---|---|
| PCA | Reduce 784 MNIST features to 20 dimensions | scikit-learn |
| K-Means | Clustering and SOM weight initialization | Implemented from scratch |
| Kohonen SOM | Topological, unsupervised map learning | Implemented from scratch |
| LVQ1 | Prototype-based supervised classification | Implemented from scratch |
| LVQ2.1 | Boundary-focused prototype refinement | Implemented from scratch |
| Hamming Network | Competitive pattern classification | Implemented from scratch |
| Discrete Hopfield Network | Associative pattern recall | Implemented from scratch |

The main pipeline loads MNIST, trains each model, calculates relevant metrics, prints a results summary, and saves diagnostic plots in the project directory.

## Pipeline

1. **Load and split MNIST**
   - Download `mnist_784` through `fetch_openml`
   - Normalize pixel values to `[0, 1]`
   - Randomize the data
   - Use 5,000 training samples and 1,000 test samples
   - Reserve the final 1,000 training samples for validation

2. **PCA**
   - Fit PCA on the 784-dimensional training data
   - Project the data into 20 dimensions
   - Save cumulative explained variance to `pca_variance.png`

3. **K-Means**
   - Run 10-cluster K-Means with five random restarts
   - Run 100-cluster K-Means to initialize the SOM
   - Report Adjusted Rand Index against the true digit labels
   - Save convergence and reconstructed-centroid plots

4. **Kohonen SOM**
   - Train a `10 x 10` grid for 30,000 steps
   - Initialize its weight vectors from 100 K-Means centers
   - Save U-matrix, label-map, and hit-map visualizations
   - Report quantization error and topographic error

5. **LVQ**
   - Train LVQ1 with one prototype per class
   - Train LVQ1 with five prototypes per class
   - Train LVQ2.1 with two prototypes per class
   - Evaluate test accuracy and save an LVQ1 confusion matrix

6. **Hamming and Hopfield networks**
   - Build binarized class prototypes from average training images
   - Test Hamming classification under 5%, 10%, 20%, 30%, and 40% salt-and-pepper noise
   - Test Hopfield recall under the same noise levels
   - Save the accuracy comparison plot

## Project Structure

```text
ML-CompetitiveLearning/
├── mnist_competitive_learning_pipeline.py  # Complete experimental pipeline
├── pca_variance.png                        # PCA explained variance plot
├── kmeans_convergence.png                  # K-Means convergence plot
├── kmeans_centroids.png                    # Reconstructed K-Means centroids
├── som_umatrix.png                         # Kohonen SOM U-matrix
├── som_labelmap.png                        # Digit label map
├── som_hitmap.png                          # Neuron hit map
├── lvq1_confusion.png                      # LVQ1 test confusion matrix
├── hamming_hopfield_noise.png              # Noise robustness comparison
├── LICENSE
└── README.md
```

Some of the PNG files are generated outputs and may be recreated each time the pipeline runs.

## Requirements

- Python 3.8 or newer
- NumPy
- Matplotlib
- scikit-learn

Internet access is required the first time MNIST is downloaded through OpenML. The download is cached by scikit-learn for subsequent runs.

## Installation

Clone the repository:

```bash
git clone https://github.com/mahdigholizadeh/ML-CompetitiveLearning.git
cd ML-CompetitiveLearning
```

Create and activate a virtual environment.

### Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy matplotlib scikit-learn
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy matplotlib scikit-learn
```

## Usage

Run the complete pipeline from the repository root:

```bash
python mnist_competitive_learning_pipeline.py
```

The script:

- Prints training progress and model metrics to the terminal
- Displays Matplotlib figures
- Saves each generated figure in the current working directory

The default run is deliberately computationally heavier than a minimal demo because it includes K-Means, SOM training, three LVQ variants, Hamming-network tests, and Hopfield-network tests.

## Generated Outputs

| File | Description |
|---|---|
| `pca_variance.png` | Cumulative variance explained by 20 PCA components |
| `kmeans_convergence.png` | Distortion across iterations for the best K-Means restart |
| `kmeans_centroids.png` | PCA-reconstructed K-Means cluster centers |
| `som_umatrix.png` | SOM neuron distance map |
| `som_labelmap.png` | Most frequent digit label at each SOM neuron |
| `som_hitmap.png` | Number of training samples mapped to each neuron |
| `lvq1_confusion.png` | LVQ1 true-versus-predicted digit matrix |
| `hamming_hopfield_noise.png` | Classification accuracy versus salt-and-pepper noise |

## Evaluation Metrics

- **K-Means:** Adjusted Rand Index
- **SOM:** Quantization error and topographic error
- **LVQ:** Classification accuracy and confusion matrix
- **Hamming/Hopfield:** Classification accuracy at multiple noise levels

The values are useful for relative comparison rather than benchmarking against modern MNIST models. The default data split and prototype capacities are intentionally small for an interpretable educational experiment.

## Customization

The main parameters are set in `main()` and the model constructors:

```python
load_mnist(n_train=5000, n_test=1000)
apply_pca(X_train, X_test, n_components=20)
KMeans(K=10, max_iter=300, n_restarts=10)
KohonenSOM(rows=10, cols=10, dim=20, T_max=30000)
LVQ1(n_classes=10, n_prototypes_per_class=1, T_max=10000)
LVQ21(n_classes=10, n_prototypes_per_class=2, window=0.3, T_max=10000)
```

To keep one model or visualization isolated, call its class directly or adjust `main()` to skip later pipeline phases.

## Reproducibility

The main pipeline and SOM training set NumPy seeds. OpenML data retrieval and scikit-learn PCA behavior may still depend on the local environment and package versions. Pinning package versions is recommended for exact numerical reproduction.

## License

This project is licensed under the [MIT License](LICENSE).