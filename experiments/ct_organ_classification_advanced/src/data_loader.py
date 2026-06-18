#!/usr/bin/env python3
"""
data_loader.py
Download OrganAMNIST (abdominal CT) and extract radiomics features.

Dataset: OrganAMNIST from MedMNIST v2
- Source: Xu et al., "MedMNIST v2: A Large-Scale Lightweight Benchmark
  for 2D and 3D Biomedical Image Classification." Scientific Data, 2023.
- Original CT data: Bilic et al., "The Liver Tumor Segmentation Benchmark
  (LiTS)." Medical Image Analysis, 2023; Xu et al., 2019.
- 11 organ classes from axial view of 3D abdominal CT
- 58,830 total images (28x28, grayscale)
"""

import numpy as np
from pathlib import Path
from scipy import stats
from scipy.fft import dctn
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.measure import regionprops, label as sklabel
from skimage.filters import threshold_otsu, sobel


ORGAN_CLASSES = {
    0: 'bladder', 1: 'femur-left', 2: 'femur-right', 3: 'heart',
    4: 'kidney-left', 5: 'kidney-right', 6: 'liver',
    7: 'lung-left', 8: 'lung-right', 9: 'pancreas', 10: 'spleen',
}

# 39 radiomics features organized by category
FEATURE_NAMES = [
    # First-order statistics (13)
    'mean_intensity', 'std_intensity', 'median_intensity',
    'min_intensity', 'max_intensity', 'skewness', 'kurtosis',
    'entropy', 'energy', 'intensity_range', 'iqr_intensity',
    'percentile_10', 'percentile_90',
    # Shape features (8)
    'foreground_area', 'perimeter', 'circularity', 'eccentricity',
    'solidity', 'extent', 'major_axis', 'minor_axis',
    # GLCM texture (6)
    'glcm_contrast', 'glcm_dissimilarity', 'glcm_homogeneity',
    'glcm_energy', 'glcm_correlation', 'glcm_entropy',
    # Gradient features (4)
    'mean_gradient', 'gradient_std', 'gradient_entropy', 'edge_density',
    # LBP texture (4)
    'lbp_uniformity', 'lbp_entropy', 'lbp_mean', 'lbp_variance',
    # Frequency features (4)
    'dct_low_freq', 'dct_mid_freq', 'dct_high_freq', 'spectral_centroid',
]

FEATURE_CATEGORIES = {
    'First-order': FEATURE_NAMES[:13],
    'Shape': FEATURE_NAMES[13:21],
    'GLCM': FEATURE_NAMES[21:27],
    'Gradient': FEATURE_NAMES[27:31],
    'LBP': FEATURE_NAMES[31:35],
    'Frequency': FEATURE_NAMES[35:39],
}


def _extract_first_order(img):
    """Extract first-order intensity statistics."""
    flat = img.flatten().astype(float)
    features = np.zeros(13)
    features[0] = np.mean(flat)
    features[1] = np.std(flat)
    features[2] = np.median(flat)
    features[3] = np.min(flat)
    features[4] = np.max(flat)
    features[5] = stats.skew(flat)
    features[6] = stats.kurtosis(flat)

    hist, _ = np.histogram(flat, bins=32, density=True)
    hist = hist[hist > 0]
    features[7] = -np.sum(hist * np.log2(hist + 1e-10))
    features[8] = np.sum(flat ** 2) / len(flat)
    features[9] = np.max(flat) - np.min(flat)
    features[10] = np.percentile(flat, 75) - np.percentile(flat, 25)
    features[11] = np.percentile(flat, 10)
    features[12] = np.percentile(flat, 90)
    return features


def _extract_shape(img):
    """Extract shape features from binarized image."""
    features = np.full(8, np.nan)
    try:
        if img.max() == img.min():
            return features
        thresh = threshold_otsu(img)
        binary = (img > thresh).astype(int)

        if binary.sum() < 5 or binary.sum() > binary.size - 5:
            return features

        labeled = sklabel(binary)
        props = regionprops(labeled)
        if not props:
            return features

        largest = max(props, key=lambda p: p.area)
        features[0] = largest.area
        features[1] = largest.perimeter
        if largest.perimeter > 0:
            features[2] = (4 * np.pi * largest.area
                           / (largest.perimeter ** 2))
        features[3] = largest.eccentricity
        features[4] = largest.solidity
        features[5] = largest.extent
        features[6] = largest.axis_major_length
        features[7] = largest.axis_minor_length
    except Exception:
        pass
    return features


def _extract_glcm(img):
    """Extract GLCM texture features."""
    features = np.full(6, np.nan)
    try:
        if img.max() == img.min():
            return features
        img_q = (img / (img.max() + 1e-10) * 15).astype(np.uint8)
        glcm = graycomatrix(img_q, distances=[1],
                            angles=[0, np.pi / 4, np.pi / 2],
                            levels=16, symmetric=True, normed=True)
        features[0] = graycoprops(glcm, 'contrast').mean()
        features[1] = graycoprops(glcm, 'dissimilarity').mean()
        features[2] = graycoprops(glcm, 'homogeneity').mean()
        features[3] = graycoprops(glcm, 'energy').mean()
        features[4] = graycoprops(glcm, 'correlation').mean()

        glcm_norm = glcm.sum(axis=(2, 3))
        glcm_norm = glcm_norm / (glcm_norm.sum() + 1e-10)
        glcm_flat = glcm_norm.flatten()
        glcm_flat = glcm_flat[glcm_flat > 0]
        features[5] = -np.sum(glcm_flat * np.log2(glcm_flat + 1e-10))
    except Exception:
        pass
    return features


def _extract_gradient(img):
    """Extract gradient-based features."""
    features = np.full(4, np.nan)
    try:
        grad = sobel(img.astype(float))
        features[0] = np.mean(grad)
        features[1] = np.std(grad)

        hist, _ = np.histogram(grad.flatten(), bins=32, density=True)
        hist = hist[hist > 0]
        features[2] = -np.sum(hist * np.log2(hist + 1e-10))

        thresh = np.mean(grad) + np.std(grad)
        features[3] = np.mean(grad > thresh)
    except Exception:
        pass
    return features


def _extract_lbp(img):
    """Extract LBP texture features."""
    features = np.full(4, np.nan)
    try:
        lbp = local_binary_pattern(img, P=8, R=1, method='uniform')
        hist, _ = np.histogram(lbp, bins=10, density=True)

        features[0] = np.max(hist)
        hist_pos = hist[hist > 0]
        features[1] = -np.sum(hist_pos * np.log2(hist_pos + 1e-10))
        features[2] = np.mean(lbp)
        features[3] = np.var(lbp)
    except Exception:
        pass
    return features


def _extract_frequency(img):
    """Extract frequency domain features."""
    features = np.full(4, np.nan)
    try:
        dct = dctn(img.astype(float), norm='ortho')
        h, w = img.shape
        magnitude = np.abs(dct)
        total_energy = np.sum(magnitude ** 2)

        low = magnitude[:h // 4, :w // 4]
        features[0] = np.sum(low ** 2) / (total_energy + 1e-10)

        mid = magnitude[:h // 2, :w // 2]
        features[1] = ((np.sum(mid ** 2) - np.sum(low ** 2))
                        / (total_energy + 1e-10))

        features[2] = 1 - np.sum(mid ** 2) / (total_energy + 1e-10)

        rows, cols = np.meshgrid(range(h), range(w), indexing='ij')
        freq_dist = np.sqrt(rows ** 2 + cols ** 2)
        features[3] = (np.sum(freq_dist * magnitude)
                        / (np.sum(magnitude) + 1e-10))
    except Exception:
        pass
    return features


def extract_features_single(img):
    """Extract all 39 radiomics features from a single image."""
    return np.concatenate([
        _extract_first_order(img),
        _extract_shape(img),
        _extract_glcm(img),
        _extract_gradient(img),
        _extract_lbp(img),
        _extract_frequency(img),
    ])


def extract_features_batch(images):
    """Extract features from a batch of images with progress reporting."""
    n = len(images)
    X = np.zeros((n, len(FEATURE_NAMES)))

    print(f"  Extracting {len(FEATURE_NAMES)} radiomics features "
          f"from {n} images...")

    for i in range(n):
        if (i + 1) % 5000 == 0 or i == n - 1:
            print(f"    Progress: {i + 1}/{n} ({100 * (i + 1) / n:.1f}%)")

        img = images[i]
        if img.ndim == 3:
            img = img[:, :, 0]

        X[i] = extract_features_single(img)

    # NOTE: NaN values are intentionally left in place here.
    # Imputation must happen inside each CV fold (fit on train, transform
    # both train and test) to avoid data leakage.  See run_experiment.py.
    nan_count = int(np.isnan(X).sum())
    if nan_count > 0:
        print(f"    {nan_count} NaN values present "
              f"(will be imputed per-fold in CV)")

    return X


def load_dataset(data_dir=None, size=28):
    """
    Download OrganAMNIST and extract radiomics features.

    Returns:
        dict with keys: X, y, feature_names, class_names,
                        feature_categories, images, n_samples
    """
    import medmnist

    if data_dir is None:
        data_dir = Path(__file__).parent.parent / "data"
    data_dir = Path(data_dir)
    data_dir.mkdir(exist_ok=True, parents=True)

    print(f"\n{'=' * 60}")
    print(f"Loading OrganAMNIST (Abdominal CT, {size}x{size})")
    print(f"{'=' * 60}")

    # Check for cached features
    # Cache name includes "_raw" to distinguish from old imputed caches.
    cache_path = data_dir / f"radiomics_features_{size}_raw.npz"
    if cache_path.exists():
        print(f"  Loading cached features from {cache_path}")
        cached = np.load(cache_path, allow_pickle=True)
        return {
            'X': cached['X'],
            'y': cached['y'],
            'feature_names': list(cached['feature_names']),
            'class_names': dict(enumerate(cached['class_names'])),
            'feature_categories': FEATURE_CATEGORIES,
            'images': cached['images'],
            'n_samples': int(cached['X'].shape[0]),
        }

    # Download and load all splits
    DataClass = getattr(medmnist, 'OrganAMNIST')

    train_data = DataClass(split='train', download=True,
                           root=str(data_dir), size=size)
    val_data = DataClass(split='val', download=True,
                         root=str(data_dir), size=size)
    test_data = DataClass(split='test', download=True,
                          root=str(data_dir), size=size)

    all_images = np.concatenate([
        train_data.imgs, val_data.imgs, test_data.imgs
    ], axis=0)
    all_labels = np.concatenate([
        train_data.labels, val_data.labels, test_data.labels
    ], axis=0).flatten()

    n_total = len(all_labels)
    n_classes = len(ORGAN_CLASSES)

    print(f"  Total images: {n_total}")
    print(f"  Image size: {all_images.shape[1]}x{all_images.shape[2]}")
    print(f"  Classes: {n_classes}")
    for cls_id, cls_name in ORGAN_CLASSES.items():
        count = int((all_labels == cls_id).sum())
        print(f"    {cls_id}: {cls_name:15s} ({count:5d}, "
              f"{100 * count / n_total:.1f}%)")

    # Extract radiomics features
    X = extract_features_batch(all_images)

    print(f"\n  Feature matrix: {X.shape}")

    # Save cache
    class_names = [ORGAN_CLASSES[i] for i in range(n_classes)]
    np.savez_compressed(
        cache_path,
        X=X, y=all_labels,
        feature_names=FEATURE_NAMES,
        class_names=class_names,
        images=all_images,
    )
    print(f"  Cached features saved to {cache_path}")

    return {
        'X': X,
        'y': all_labels,
        'feature_names': list(FEATURE_NAMES),
        'class_names': ORGAN_CLASSES,
        'feature_categories': FEATURE_CATEGORIES,
        'images': all_images,
        'n_samples': n_total,
    }


if __name__ == "__main__":
    data = load_dataset()
    print(f"\nDataset loaded: {data['X'].shape[0]} samples, "
          f"{data['X'].shape[1]} features, "
          f"{len(data['class_names'])} classes")
