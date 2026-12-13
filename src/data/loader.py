"""Download, vetorização, cache e extração segura de atributos do RealWaste."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import (
    DATASET_SLUG,
    IMG_SIZE,
    PROCESSED_DATASET_PATH,
    REALWASTE_RAW_DIR,
)

VALID_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
METADATA_COLUMNS: tuple[str, ...] = ("classe", "arquivo")


def list_image_files(directory: Path) -> list[Path]:
    """Retorna todos os arquivos de imagem ordenados recursivamente em ``directory``."""
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
    )


def ensure_realwaste_downloaded(
    target_dir: Path = REALWASTE_RAW_DIR,
    dataset_slug: str = DATASET_SLUG,
) -> Path:
    """Garante que o RealWaste esteja armazenado localmente em ``target_dir``.

    Se ``target_dir`` já contiver imagens, evita novo download. Caso contrário,
    baixa via ``kagglehub`` e copia as imagens organizadas por pasta de classe.
    """
    if list_image_files(target_dir):
        return target_dir

    import kagglehub

    downloaded_path = Path(kagglehub.dataset_download(dataset_slug))
    source_files = list_image_files(downloaded_path)
    if not source_files:
        raise FileNotFoundError(
            f"Nenhuma imagem encontrada no diretório baixado: {downloaded_path}"
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    for src_file in source_files:
        class_name = src_file.parent.name
        dest_dir = target_dir / class_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / src_file.name
        if not dest_file.exists():
            shutil.copy2(src_file, dest_file)

    return target_dir


def vectorize_images_to_dataframe(
    data_dir: Path = REALWASTE_RAW_DIR,
    img_size: tuple[int, int] = IMG_SIZE,
) -> pd.DataFrame:
    """Converte imagens em vetores normalizados [0, 1] e retorna um DataFrame."""
    image_files = list_image_files(data_dir)
    if not image_files:
        raise FileNotFoundError(
            f"Nenhuma imagem encontrada em {data_dir}. Execute ensure_realwaste_downloaded()."
        )

    pixels: list[np.ndarray] = []
    classes: list[str] = []
    filenames: list[str] = []

    for img_path in image_files:
        with Image.open(img_path) as img:
            resized = img.convert("RGB").resize(img_size)
            vector = np.asarray(resized, dtype=np.float32).ravel() / 255.0
        pixels.append(vector)
        classes.append(img_path.parent.name)
        filenames.append(img_path.name)

    feature_matrix = np.stack(pixels)
    px_columns = [f"px_{idx}" for idx in range(feature_matrix.shape[1])]
    df = pd.DataFrame(feature_matrix, columns=px_columns)
    df.insert(0, "classe", classes)
    df.insert(1, "arquivo", filenames)
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Retorna apenas os nomes das colunas de atributos de pixels (``px_*``)."""
    return [col for col in df.columns if col.startswith("px_")]


def extract_features_and_labels(
    df: pd.DataFrame,
) -> tuple[np.ndarray, pd.Series, pd.Series]:
    """Separa matriz de atributos ``X`` (apenas ``px_*``) dos metadados de referência.

    A série ``classe`` é retornada apenas para inspeção, visualização e cálculo
    de métricas externas (ARI/NMI), nunca para ajuste de modelos.
    """
    feature_cols = get_feature_columns(df)
    if not feature_cols:
        raise ValueError("O DataFrame não contém colunas iniciadas por 'px_'.")
    X = df[feature_cols].to_numpy(dtype=np.float32)
    return X, df["classe"], df["arquivo"]


def save_processed_dataset(
    df: pd.DataFrame,
    output_path: Path = PROCESSED_DATASET_PATH,
) -> Path:
    """Salva o DataFrame vetorizado em formato compacto ``.npz`` dentro de ``data/processed``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    X, classes, filenames = extract_features_and_labels(df)
    np.savez_compressed(
        output_path,
        X=X,
        classes=classes.to_numpy(dtype=str),
        filenames=filenames.to_numpy(dtype=str),
    )
    return output_path


def load_processed_dataset(
    input_path: Path = PROCESSED_DATASET_PATH,
) -> pd.DataFrame:
    """Carrega o arquivo ``.npz`` cacheado e reconstrói o DataFrame padronizado."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Arquivo processado não encontrado: {input_path}. Execute a Parte 1 primeiro."
        )
    with np.load(input_path, allow_pickle=False) as archive:
        X = archive["X"].astype(np.float32)
        classes = archive["classes"]
        filenames = archive["filenames"]

    px_columns = [f"px_{idx}" for idx in range(X.shape[1])]
    df = pd.DataFrame(X, columns=px_columns)
    df.insert(0, "classe", classes)
    df.insert(1, "arquivo", filenames)
    return df


def load_or_build_dataset(
    data_dir: Path = REALWASTE_RAW_DIR,
    output_path: Path = PROCESSED_DATASET_PATH,
    img_size: tuple[int, int] = IMG_SIZE,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Carrega o cache processado se existir; caso contrário, baixa e vetoriza."""
    if output_path.exists() and not force_rebuild:
        return load_processed_dataset(output_path)

    raw_dir = ensure_realwaste_downloaded(data_dir)
    df = vectorize_images_to_dataframe(data_dir=raw_dir, img_size=img_size)
    save_processed_dataset(df, output_path)
    return df
