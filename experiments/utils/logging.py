import csv
from pathlib import Path
from typing import Iterable, Mapping, Optional


def make_run_id(res: int, lam: float, init: str, seed: int) -> str:
    """Create a compact run identifier used for filenames and CSV rows."""
    return f'res{res}_lam{lam:g}_{init}_s{seed}'


class CSVLogger:
    """Minimal CSV appender that creates the file and header once, then appends rows."""

    def __init__(self, path: str | Path, fieldnames: Iterable[str], create_header: bool = True) -> None:
        self.path = Path(path)
        self.fieldnames = list(fieldnames)
        self.create_header = create_header
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        """Create the CSV with a header if it does not exist or is empty."""
        if not self.create_header:
            return
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, row: Mapping[str, object]) -> None:
        """Append a single dictionary row to the CSV file."""
        with self.path.open('a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)

    # Optional context manager nicety.
    def __enter__(self) -> 'CSVLogger':
        return self

    def __exit__(self, exc_type, exc, tb) -> Optional[bool]:
        return None
