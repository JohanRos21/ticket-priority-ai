from __future__ import annotations

import csv
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
BASE_DATASET = DATA_DIR / "tickets_dataset.csv"
BLOCKS_DIR = DATA_DIR / "blocks"
OUTPUT_DATASET = DATA_DIR / "tickets_dataset_expanded.csv"

REQUIRED_COLUMNS = ("text", "priority")
VALID_PRIORITIES = ("alta", "media", "baja")
VALID_PRIORITY_SET = set(VALID_PRIORITIES)
RANDOM_STATE = 42


def normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value).lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def relative_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def discover_sources() -> list[Path]:
    sources = [BASE_DATASET]
    if BLOCKS_DIR.exists():
        sources.extend(sorted(BLOCKS_DIR.glob("block_*.csv")))
    return sources


def read_rows(path: Path) -> tuple[list[dict[str, object]], list[str], list[str]]:
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    warnings: list[str] = []

    if not path.exists():
        errors.append(f"{relative_path(path)}: archivo no encontrado")
        return rows, errors, warnings

    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        raw_fieldnames = reader.fieldnames

        if raw_fieldnames is None:
            errors.append(f"{relative_path(path)}: archivo vacio o sin encabezado")
            return rows, errors, warnings

        field_map = {
            name.strip(): name for name in raw_fieldnames if name is not None
        }
        normalized_fieldnames = set(field_map)
        missing_columns = [
            column for column in REQUIRED_COLUMNS if column not in normalized_fieldnames
        ]

        if missing_columns:
            errors.append(
                f"{relative_path(path)}: faltan columnas requeridas "
                f"{', '.join(missing_columns)}"
            )

        extra_columns = [
            column for column in normalized_fieldnames if column not in REQUIRED_COLUMNS
        ]
        if extra_columns:
            warnings.append(
                f"{relative_path(path)}: columnas adicionales ignoradas al combinar: "
                f"{', '.join(sorted(extra_columns))}"
            )

        text_key = field_map.get("text")
        priority_key = field_map.get("priority")

        for line, raw_row in enumerate(reader, start=2):
            if None in raw_row:
                errors.append(
                    f"{relative_path(path)}:{line}: fila con mas valores que columnas"
                )

            raw_text = raw_row.get(text_key) if text_key is not None else None
            raw_priority = (
                raw_row.get(priority_key) if priority_key is not None else None
            )

            text = str(raw_text).strip() if raw_text is not None else ""
            priority = str(raw_priority).strip() if raw_priority is not None else ""

            if raw_text is None:
                errors.append(f"{relative_path(path)}:{line}: falta columna text")
            elif not text:
                errors.append(f"{relative_path(path)}:{line}: text vacio")

            if raw_priority is None:
                errors.append(f"{relative_path(path)}:{line}: falta columna priority")
            elif not priority:
                errors.append(f"{relative_path(path)}:{line}: priority vacio")
            elif priority not in VALID_PRIORITY_SET:
                errors.append(
                    f"{relative_path(path)}:{line}: priority invalida "
                    f"'{priority}'"
                )

            rows.append(
                {
                    "text": text,
                    "priority": priority,
                    "source": path,
                    "line": line,
                    "normalized_text": normalize_text(text),
                }
            )

    return rows, errors, warnings


def count_by_priority(rows: list[dict[str, str]]) -> Counter[str]:
    return Counter(row["priority"] for row in rows)


def print_counts(rows: list[dict[str, str]]) -> None:
    counts = count_by_priority(rows)

    print("Conteo por clase:")
    for priority in VALID_PRIORITIES:
        print(f"  {priority}: {counts.get(priority, 0)}")
    print(f"\nTotal de filas: {len(rows)}")


def main() -> int:
    sources = discover_sources()
    all_rows: list[dict[str, object]] = []
    all_errors: list[str] = []
    all_warnings: list[str] = []

    print("Archivos a combinar:")
    for source in sources:
        print(f"  - {relative_path(source)}")

    for source in sources:
        rows, errors, warnings = read_rows(source)
        all_rows.extend(rows)
        all_errors.extend(errors)
        all_warnings.extend(warnings)

    if all_warnings:
        print("\nAdvertencias:")
        for warning in all_warnings:
            print(f"  - {warning}")

    if all_errors:
        print("\nErrores:")
        for error in all_errors:
            print(f"  - {error}")
        print("\nNo se genero el archivo expandido.")
        return 1

    merged_rows: list[dict[str, str]] = []
    seen_by_normalized_text: dict[str, dict[str, object]] = {}
    duplicate_count = 0
    priority_conflicts: list[tuple[dict[str, object], dict[str, object]]] = []

    for row in all_rows:
        normalized_text = str(row["normalized_text"])

        if normalized_text in seen_by_normalized_text:
            duplicate_count += 1
            first_row = seen_by_normalized_text[normalized_text]
            if first_row["priority"] != row["priority"]:
                priority_conflicts.append((first_row, row))
            continue

        seen_by_normalized_text[normalized_text] = row
        merged_rows.append(
            {
                "text": str(row["text"]),
                "priority": str(row["priority"]),
            }
        )

    random.Random(RANDOM_STATE).shuffle(merged_rows)

    OUTPUT_DATASET.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_DATASET.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=REQUIRED_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(merged_rows)

    print(f"\nDuplicados exactos normalizados eliminados: {duplicate_count}")

    if priority_conflicts:
        print("\nAdvertencia: duplicados con prioridades distintas.")
        print("Se conservo la primera aparicion encontrada en el orden de lectura.")
        for first_row, duplicate_row in priority_conflicts[:20]:
            print(
                "  - "
                f"{relative_path(Path(first_row['source']))}:{first_row['line']} "
                f"[{first_row['priority']}] <-> "
                f"{relative_path(Path(duplicate_row['source']))}:{duplicate_row['line']} "
                f"[{duplicate_row['priority']}]"
            )
        remaining = len(priority_conflicts) - 20
        if remaining > 0:
            print(f"  ... {remaining} conflictos adicionales no mostrados")

    print(f"\nArchivo generado: {relative_path(OUTPUT_DATASET)}")
    print_counts(merged_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
