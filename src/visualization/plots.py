"""Funções reutilizáveis de reconstrução de imagens e visualização."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import IMG_SIZE, RANDOM_STATE
from src.data.loader import get_feature_columns


def reconstruct_image(
    vector: np.ndarray,
    img_size: tuple[int, int] = IMG_SIZE,
    clip: bool = True,
) -> np.ndarray:
    """Reconstrói um vetor achatado de pixels em matriz ``(H, W, 3)``."""
    height, width = img_size
    image = np.asarray(vector, dtype=np.float32).reshape(height, width, 3)
    if clip:
        image = np.clip(image, 0.0, 1.0)
    return image


def save_figure(fig: plt.Figure, save_path: Path | None) -> None:
    """Salva a figura em disco criando o diretório pai se necessário."""
    if save_path is None:
        return
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")


def plot_class_distribution(
    counts: pd.Series,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plota gráfico de barras com contagem e percentual de imagens por classe."""
    total = int(counts.sum())
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("viridis", n_colors=len(counts))

    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="#222222", linewidth=0.6)
    for bar, value in zip(bars, counts.values):
        pct = 100.0 * value / total
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.004,
            f"{int(value)}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title("Distribuição de Imagens por Classe (RealWaste)", fontsize=13, pad=12)
    ax.set_xlabel("Classe (rótulo de referência)")
    ax.set_ylabel("Número de imagens")
    ax.set_ylim(0, counts.max() * 1.16)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def plot_class_samples(
    df: pd.DataFrame,
    samples_per_class: int = 3,
    img_size: tuple[int, int] = IMG_SIZE,
    random_state: int = RANDOM_STATE,
    save_path: Path | None = None,
) -> plt.Figure:
    """Exibe uma grade com amostras reconstruídas (32x32x3) de cada classe."""
    classes = sorted(df["classe"].unique())
    feature_cols = get_feature_columns(df)
    rng = np.random.default_rng(random_state)

    n_rows = len(classes)
    fig, axes = plt.subplots(
        n_rows,
        samples_per_class,
        figsize=(samples_per_class * 2.4, n_rows * 2.0),
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, class_name in enumerate(classes):
        class_df = df[df["classe"] == class_name]
        chosen_idx = rng.choice(
            class_df.index.to_numpy(),
            size=min(samples_per_class, len(class_df)),
            replace=False,
        )
        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(chosen_idx):
                row = df.loc[chosen_idx[col_idx]]
                img = reconstruct_image(row[feature_cols].to_numpy(dtype=np.float32), img_size)
                ax.imshow(img)
                if col_idx == 0:
                    ax.set_title(f"{class_name}\n({row['arquivo']})", fontsize=8, loc="left")
                else:
                    ax.set_title(row["arquivo"], fontsize=8)

    fig.suptitle(
        f"Inspeção Visual: {samples_per_class} Amostras por Classe ({img_size[0]}×{img_size[1]} RGB)",
        fontsize=13,
        y=1.002,
    )
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def plot_scale_comparison(
    X_raw: np.ndarray,
    X_scaled: np.ndarray,
    img_size: tuple[int, int] = IMG_SIZE,
    save_path: Path | None = None,
) -> plt.Figure:
    """Compara médias/desvios padrão dos atributos antes e após z-score e mapa espacial de desvio."""
    raw_means = X_raw.mean(axis=0)
    raw_stds = X_raw.std(axis=0)
    scaled_means = X_scaled.mean(axis=0)
    scaled_stds = X_scaled.std(axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].hist(raw_means, bins=40, alpha=0.75, label="Original [0, 1]", color="#4C72B0")
    axes[0].axvline(scaled_means.mean(), color="#DD8452", linestyle="--", linewidth=2, label="z-score (≈ 0)")
    axes[0].set_title("Distribuição das Médias dos 3072 Pixels")
    axes[0].set_xlabel("Média do atributo")
    axes[0].set_ylabel("Frequência")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(raw_stds, bins=40, alpha=0.75, label="Original [0, 1]", color="#55A868")
    axes[1].axvline(scaled_stds.mean(), color="#C44E52", linestyle="--", linewidth=2, label="z-score (= 1)")
    axes[1].set_title("Distribuição dos Desvios Padrão")
    axes[1].set_xlabel("Desvio padrão do atributo")
    axes[1].set_ylabel("Frequência")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    spatial_std = raw_stds.reshape(img_size[0], img_size[1], 3).mean(axis=2)
    im = axes[2].imshow(spatial_std, cmap="magma")
    axes[2].set_title("Desvio Padrão Espacial Médio (Original)")
    axes[2].set_xlabel("Largura (px)")
    axes[2].set_ylabel("Altura (px)")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def plot_mean_class_images(
    df: pd.DataFrame,
    img_size: tuple[int, int] = IMG_SIZE,
    save_path: Path | None = None,
) -> plt.Figure:
    """Exibe a imagem média de cada classe para evidenciar fundo e iluminação dominantes."""
    classes = sorted(df["classe"].unique())
    feature_cols = get_feature_columns(df)

    n_cols = 3
    n_rows = int(np.ceil(len(classes) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(9, n_rows * 2.8))
    axes_flat = np.ravel(axes)

    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx < len(classes):
            class_name = classes[idx]
            mean_vec = df.loc[df["classe"] == class_name, feature_cols].to_numpy(dtype=np.float32).mean(axis=0)
            ax.imshow(reconstruct_image(mean_vec, img_size))
            ax.set_title(f"{class_name} (n={int((df['classe'] == class_name).sum())})", fontsize=10)

    fig.suptitle("Imagem Média por Classe (Evidência de Fundo e Enquadramento)", fontsize=13, y=1.01)
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def normalize_component_to_image(
    component: np.ndarray,
    img_size: tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """Reorganiza um autovetor (3072,) em (32, 32, 3) e normaliza em [0, 1]."""
    img = np.asarray(component, dtype=np.float32).reshape(img_size[0], img_size[1], 3)
    min_val = float(img.min())
    max_val = float(img.max())
    return (img - min_val) / (max_val - min_val + 1e-8)


def plot_pca_variance(
    explained_variance_ratio: np.ndarray,
    thresholds_map: dict[float, int],
    max_individual_components: int = 50,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plota a variância explicada individual e acumulada do PCA."""
    cumulative = np.cumsum(explained_variance_ratio) * 100.0
    individual = explained_variance_ratio[:max_individual_components] * 100.0
    comp_idx = np.arange(1, len(explained_variance_ratio) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    axes[0].bar(
        np.arange(1, len(individual) + 1),
        individual,
        color="#4C72B0",
        alpha=0.85,
    )
    axes[0].set_title(f"Variância Explicada por Componente (Primeiras {max_individual_components})")
    axes[0].set_xlabel("Componente Principal")
    axes[0].set_ylabel("Variância Explicada (%)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].plot(comp_idx, cumulative, color="#2E7D32", linewidth=2)
    palette = ["#D95F02", "#7570B3", "#E7298A"]
    for (thr, n_comp), color in zip(thresholds_map.items(), palette):
        pct = thr * 100.0
        axes[1].axhline(pct, color=color, linestyle="--", linewidth=1.2, alpha=0.8)
        axes[1].axvline(n_comp, color=color, linestyle=":", linewidth=1.3, alpha=0.9)
        axes[1].scatter([n_comp], [pct], color=color, zorder=5)
        axes[1].annotate(
            f"{pct:.0f}% → k={n_comp}",
            xy=(n_comp, pct),
            xytext=(n_comp + 90, pct - 6),
            fontsize=9,
            color=color,
            fontweight="bold",
        )

    axes[1].set_title("Variância Explicada Acumulada (Todas as Componentes)")
    axes[1].set_xlabel("Número de Componentes (k)")
    axes[1].set_ylabel("Variância Acumulada (%)")
    axes[1].set_xlim(0, len(explained_variance_ratio))
    axes[1].set_ylim(0, 102)
    axes[1].grid(linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def plot_projection_2d(
    Z_2d: np.ndarray,
    labels: pd.Series,
    title: str,
    xlabel: str = "Dimensão 1",
    ylabel: str = "Dimensão 2",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plota projeção bidimensional colorida pela classe de referência."""
    classes = sorted(labels.unique())
    palette = sns.color_palette("tab10", n_colors=len(classes))

    fig, ax = plt.subplots(figsize=(10, 6.5))
    label_arr = labels.to_numpy()
    for class_name, color in zip(classes, palette):
        mask = label_arr == class_name
        ax.scatter(
            Z_2d[mask, 0],
            Z_2d[mask, 1],
            label=class_name,
            color=color,
            s=14,
            alpha=0.6,
            edgecolors="none",
        )

    ax.set_title(title, fontsize=13, pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(title="Classe (referência)", bbox_to_anchor=(1.02, 1), loc="upper left", markerscale=1.8)
    ax.grid(linestyle="--", alpha=0.3)
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def plot_eigenimages(
    components: np.ndarray,
    explained_variance_ratio: np.ndarray,
    n_components: int = 8,
    img_size: tuple[int, int] = IMG_SIZE,
    save_path: Path | None = None,
) -> plt.Figure:
    """Visualiza as primeiras componentes principais como eigenimagens 32×32×3."""
    n_cols = 4
    n_rows = int(np.ceil(n_components / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, n_rows * 2.9))
    axes_flat = np.ravel(axes)

    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx < n_components:
            eigen_img = normalize_component_to_image(components[idx], img_size)
            var_pct = 100.0 * explained_variance_ratio[idx]
            ax.imshow(eigen_img)
            ax.set_title(f"PC {idx + 1} ({var_pct:.2f}%)", fontsize=10)

    fig.suptitle(f"As {n_components} Primeiras Eigenimagens (Componentes Principais)", fontsize=13, y=1.01)
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def plot_pca_reconstructions(
    X_original_raw: np.ndarray,
    reconstructions: dict[int, np.ndarray],
    sample_indices: list[int],
    labels: pd.Series,
    img_size: tuple[int, int] = IMG_SIZE,
    save_path: Path | None = None,
) -> plt.Figure:
    """Compara visualmente imagens originais com reconstruções para diferentes valores de k."""
    k_values = sorted(reconstructions.keys())
    n_rows = len(sample_indices)
    n_cols = 1 + len(k_values)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.3))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, sample_idx in enumerate(sample_indices):
        ax_orig = axes[row_idx, 0]
        ax_orig.imshow(reconstruct_image(X_original_raw[sample_idx], img_size))
        ax_orig.axis("off")
        class_label = labels.iloc[sample_idx]
        if row_idx == 0:
            ax_orig.set_title(f"Original\n({class_label})", fontsize=9)
        else:
            ax_orig.set_title(f"{class_label}", fontsize=9)

        for col_offset, k in enumerate(k_values, start=1):
            ax_rec = axes[row_idx, col_offset]
            ax_rec.imshow(reconstruct_image(reconstructions[k][sample_idx], img_size))
            ax_rec.axis("off")
            if row_idx == 0:
                ax_rec.set_title(f"k = {k}", fontsize=10)

    fig.suptitle("Reconstrução de Imagens via PCA para Diferentes Valores de k", fontsize=13, y=1.01)
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


