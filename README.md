# PGFD-Net

**Prototype-Guided Feature Difference Learning for Cross-Domain Few-Shot Hyperspectral Image Classification**

## Requirements

- Python >= 3.10
- PyTorch >= 2.0
- NumPy >= 1.24
- SciPy >= 1.10
- scikit-learn >= 1.3
- Matplotlib >= 3.7

```bash
pip install -r requirements.txt
```

For GPU training, use a PyTorch build compatible with your CUDA environment.

## Datasets

- The source domain is Chikusei.
- The target domains are Indian Pines (IP), University of Pavia (UP), Houston (HT), and Salinas (SA).

Prepare the datasets in the following directory structure.

```text
datasets/
├── Chikusei_imdb_128_7_7.pickle
├── IP/
│   ├── indian_pines_corrected.mat
│   └── indian_pines_gt.mat
├── UP/
│   └── paviaU/
│       ├── PaviaU.mat
│       └── PaviaU_gt.mat
├── Houston/
│   ├── data.mat
│   ├── mask_train.mat
│   └── mask_test.mat
└── salinas/
    ├── salinas_corrected.mat
    └── salinas_gt.mat
```

## Usage

Run the following command from the repository root to train and evaluate PGFD-Net on Indian Pines with both loss weights set to `1.0`.

```bash
python "train IP.py"
```

Prepare the source pickle with `data` of shape `(N, 7, 7, 128)` and a one-dimensional `Labels` array. Each target MAT file must contain one data array.

## Supplement

Checkpoints, metrics, the classification map, and the t-SNE plot are saved in `IP/`.
