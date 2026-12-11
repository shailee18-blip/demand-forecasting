"""Download the original labeled competition files with KaggleHub."""

from argparse import ArgumentParser
from pathlib import Path

import kagglehub

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download_training_data(rossmann: bool = False) -> Path:
    """Retrieve the selected raw training CSV once and preserve existing files."""
    competition = "rossmann-store-sales" if rossmann else "demand-forecasting-kernels-only"
    destination = RAW_DIR / "rossmann" if rossmann else RAW_DIR
    target = destination / "train.csv"
    if target.is_file():
        return target
    destination.mkdir(parents=True, exist_ok=True)
    kagglehub.competition_download(
        competition, path="train.csv", output_dir=str(destination)
    )
    if not target.is_file():
        raise FileNotFoundError(f"KaggleHub did not produce {target}")
    return target


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rossmann", action="store_true", help="Download Rossmann sales.")
    print(download_training_data(parser.parse_args().rossmann))
