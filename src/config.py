"""Configurações e caminhos globais do projeto."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
REALWASTE_RAW_DIR: Path = DATA_RAW_DIR / "realwaste"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
TABLES_DIR: Path = REPORTS_DIR / "tables"

DATASET_SLUG: str = "joebeachcapital/realwaste"
IMG_SIZE: tuple[int, int] = (32, 32)
RANDOM_STATE: int = 42

PROCESSED_DATASET_PATH: Path = (
    DATA_PROCESSED_DIR / f"realwaste_{IMG_SIZE[0]}x{IMG_SIZE[1]}.npz"
)
