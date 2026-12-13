"""Utilitários de centralização, padronização e estatísticas de escala."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def standardize_features(X: np.ndarray) -> tuple[np.ndarray, StandardScaler]:
    """Aplica padronização z-score (média 0, desvio padrão 1) sobre ``X``.

    Deve receber exclusivamente a matriz numérica ``px_*``, sem rótulos.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)
    return X_scaled, scaler


def compute_scale_summary(X: np.ndarray) -> dict[str, float]:
    """Calcula estatísticas agregadas das médias e desvios padrão dos atributos."""
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    return {
        "mean_of_means": float(means.mean()),
        "min_mean": float(means.min()),
        "max_mean": float(means.max()),
        "mean_of_stds": float(stds.mean()),
        "min_std": float(stds.min()),
        "max_std": float(stds.max()),
        "std_ratio_max_min": float(stds.max() / max(stds.min(), 1e-8)),
    }


def build_scale_comparison_table(
    X_raw: np.ndarray,
    X_scaled: np.ndarray,
) -> pd.DataFrame:
    """Compara estatísticas de escala antes e depois da padronização z-score."""
    raw_stats = compute_scale_summary(X_raw)
    scaled_stats = compute_scale_summary(X_scaled)
    return pd.DataFrame(
        [
            {"representacao": "Original [0, 1]", **raw_stats},
            {"representacao": "Padronizada (z-score)", **scaled_stats},
        ]
    )


def compute_border_vs_center_stats(
    X: np.ndarray,
    img_size: tuple[int, int] = (32, 32),
    border_width: int = 4,
) -> dict[str, float]:
    """Compara intensidade média e variabilidade entre bordas (fundo) e centro."""
    height, width = img_size
    imgs = X.reshape(-1, height, width, 3)

    center_mask = np.zeros((height, width), dtype=bool)
    center_mask[
        border_width : height - border_width,
        border_width : width - border_width,
    ] = True
    border_mask = ~center_mask

    border_pixels = imgs[:, border_mask, :]
    center_pixels = imgs[:, center_mask, :]

    return {
        "border_mean_intensity": float(border_pixels.mean()),
        "center_mean_intensity": float(center_pixels.mean()),
        "border_pixel_std": float(border_pixels.std(axis=0).mean()),
        "center_pixel_std": float(center_pixels.std(axis=0).mean()),
        "border_fraction_of_pixels": float(border_mask.mean()),
    }
