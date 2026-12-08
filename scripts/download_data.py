"""Загрузка датасетов для лабораторных работ.

Скрипт идемпотентен: файлы, которые уже есть в `labs/data`, не
перекачиваются. Источники — UCI Machine Learning Repository.

    python scripts/download_data.py
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "labs" / "data"

# Прямые ссылки на архивы UCI
SOURCES = {
    "aps_failure.zip": "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip",
    "pedalme.zip": "https://archive.ics.uci.edu/static/public/847/pedal+me+bicycle+deliveries.zip",
}

EXPECTED = [
    "aps_failure_training_set.csv",
    "aps_failure_test_set.csv",
    "aps_failure_description.txt",
    "pedalme_features.csv",
]


def download(url: str, dest: Path, timeout: int = 120) -> None:
    print(f"скачивание {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(dest)
    print(f"  распаковано в {dest}")


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    missing = [name for name in EXPECTED if not (DATA / name).exists()]
    if not missing:
        print(f"все файлы уже на месте в {DATA}")
        return 0

    print(f"не хватает: {', '.join(missing)}")
    for archive, url in SOURCES.items():
        try:
            download(url, DATA)
        except Exception as exc:  # noqa: BLE001
            print(f"  ОШИБКА: {exc}", file=sys.stderr)

    still_missing = [name for name in EXPECTED if not (DATA / name).exists()]
    if still_missing:
        print(
            "\nНе удалось получить автоматически:\n  "
            + "\n  ".join(still_missing)
            + "\n\nСкачайте вручную с https://archive.ics.uci.edu:\n"
            "  * APS Failure at Scania Trucks (ID 421)\n"
            "  * Pedal Me Bicycle Deliveries (ID 847)\n"
            f"и положите файлы в {DATA}",
            file=sys.stderr,
        )
        return 1
    print("готово")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
