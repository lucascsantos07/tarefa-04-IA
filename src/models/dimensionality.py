"""Modelos e utilitários de redução de dimensionalidade (PCA e t-SNE)."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE


def fit_full_pca(
    X: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> PCA:
    """Ajusta PCA completo (todas as componentes) sobre a matriz numérica ``X``."""
    pca = PCA(n_components=None, random_state=random_state)
    pca.fit(X)
    return pca


def fit_pca(
    X: np.ndarray,
    n_components: int | float,
    svd_solver: str = "randomized",
    random_state: int = RANDOM_STATE,
) -> tuple[PCA, np.ndarray]:
    """Ajusta PCA com ``n_components`` e retorna ``(modelo, projecao)``."""
    solver = "full" if isinstance(n_components, float) else svd_solver
    pca = PCA(
        n_components=n_components,
        svd_solver=solver,
        random_state=random_state,
    )
    Z = pca.fit_transform(X)
    return pca, Z


def components_for_variance_thresholds(
    explained_variance_ratio: np.ndarray,
    thresholds: tuple[float, ...] = (0.80, 0.90, 0.95),
) -> dict[float, int]:
    """Retorna o menor número de componentes para atingir cada limiar de variância."""
    cumulative = np.cumsum(explained_variance_ratio)
    return {
        thr: int(np.searchsorted(cumulative, thr, side="left") + 1)
        for thr in thresholds
    }


def reconstruct_from_pca(
    X_scaled: np.ndarray,
    X_raw: np.ndarray,
    k: int,
    scaler: StandardScaler | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[PCA, np.ndarray, float]:
    """Reconstrói imagens a partir de ``k`` componentes principais.

    Retorna ``(pca_model, X_reconstructed_pixel_space, mse_pixel_space)``.
    """
    pca, Z = fit_pca(
        X_scaled,
        n_components=k,
        svd_solver="randomized",
        random_state=random_state,
    )
    X_rec_scaled = pca.inverse_transform(Z)
    if scaler is not None:
        X_rec_raw = scaler.inverse_transform(X_rec_scaled)
    else:
        X_rec_raw = X_rec_scaled

    X_rec_clipped = np.clip(X_rec_raw, 0.0, 1.0).astype(np.float32)
    mse = float(np.mean((X_raw - X_rec_clipped) ** 2))
    return pca, X_rec_clipped, mse
