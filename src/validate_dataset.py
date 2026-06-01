from __future__ import annotations

import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
BASE_DATASET = DATA_DIR / "tickets_dataset.csv"
BLOCKS_DIR = DATA_DIR / "blocks"

REQUIRED_COLUMNS = ("text", "priority")
VALID_PRIORITIES = ("alta", "media", "baja")
VALID_PRIORITY_SET = set(VALID_PRIORITIES)

MIN_SHARED_KEYWORDS = 5
MIN_SHARED_RATIO = 0.65
MAX_DUPLICATE_GROUPS = 50
MAX_SIMILAR_PAIRS = 50

STOPWORDS = {
    "a",
    "al",
    "algo",
    "algun",
    "alguna",
    "algunas",
    "algunos",
    "ante",
    "antes",
    "con",
    "contra",
    "cuando",
    "de",
    "del",
    "desde",
    "despues",
    "deseo",
    "dos",
    "durante",
    "e",
    "el",
    "ella",
    "ellas",
    "ellos",
    "en",
    "entre",
    "era",
    "es",
    "esa",
    "esas",
    "ese",
    "eso",
    "esos",
    "esta",
    "estan",
    "estar",
    "este",
    "esto",
    "estos",
    "fue",
    "ha",
    "hace",
    "hasta",
    "hay",
    "la",
    "las",
    "le",
    "les",
    "lo",
    "los",
    "mas",
    "me",
    "mi",
    "mis",
    "mucho",
    "muy",
    "necesito",
    "ni",
    "no",
    "o",
    "para",
    "pero",
    "por",
    "porque",
    "puede",
    "pueden",
    "puedo",
    "que",
    "quiero",
    "quisiera",
    "se",
    "sea",
    "sin",
    "sobre",
    "solicito",
    "su",
    "sus",
    "tengo",
    "un",
    "una",
    "unas",
    "uno",
    "unos",
    "y",
    "ya",
}


@dataclass(frozen=True)
class TicketRow:
    source: Path
    line: int
    text: str
    priority: str
    normalized_text: str
    keywords: frozenset[str]


def normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value).lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_keywords(value: str) -> frozenset[str]:
    return frozenset(
        token
        for token in normalize_text(value).split()
        if len(token) > 2 and token not in STOPWORDS
    )


def relative_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def location(row: TicketRow) -> str:
    return f"{relative_path(row.source)}:{row.line}"


def discover_sources() -> list[Path]:
    sources = [BASE_DATASET]
    if BLOCKS_DIR.exists():
        sources.extend(sorted(BLOCKS_DIR.glob("*.csv")))
    return sources


def read_rows(path: Path) -> tuple[list[TicketRow], list[str], list[str]]:
    rows: list[TicketRow] = []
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
                f"{relative_path(path)}: columnas adicionales ignoradas en reportes: "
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
                TicketRow(
                    source=path,
                    line=line,
                    text=text,
                    priority=priority,
                    normalized_text=normalize_text(text),
                    keywords=extract_keywords(text),
                )
            )

    return rows, errors, warnings


def find_duplicate_groups(rows: list[TicketRow]) -> list[list[TicketRow]]:
    groups: dict[str, list[TicketRow]] = defaultdict(list)
    for row in rows:
        if row.normalized_text:
            groups[row.normalized_text].append(row)
    return [group for group in groups.values() if len(group) > 1]


def find_similar_pairs(rows: list[TicketRow]) -> list[tuple[TicketRow, TicketRow, set[str], float]]:
    candidates = [
        row
        for row in rows
        if row.normalized_text and len(row.keywords) >= MIN_SHARED_KEYWORDS
    ]
    pairs: list[tuple[TicketRow, TicketRow, set[str], float]] = []

    for left, right in combinations(candidates, 2):
        if left.normalized_text == right.normalized_text:
            continue

        shared_keywords = set(left.keywords & right.keywords)
        if len(shared_keywords) < MIN_SHARED_KEYWORDS:
            continue

        shared_ratio = len(shared_keywords) / min(
            len(left.keywords), len(right.keywords)
        )
        if shared_ratio >= MIN_SHARED_RATIO:
            pairs.append((left, right, shared_keywords, shared_ratio))

    pairs.sort(
        key=lambda item: (
            -len(item[2]),
            -item[3],
            relative_path(item[0].source),
            item[0].line,
            relative_path(item[1].source),
            item[1].line,
        )
    )
    return pairs


def print_counts(rows: list[TicketRow]) -> None:
    counts = Counter(row.priority for row in rows if row.priority in VALID_PRIORITY_SET)

    print("Conteo por clase:")
    for priority in VALID_PRIORITIES:
        print(f"  {priority}: {counts.get(priority, 0)}")

    invalid_count = sum(
        1 for row in rows if row.priority and row.priority not in VALID_PRIORITY_SET
    )
    if invalid_count:
        print(f"  invalidas: {invalid_count}")

    print(f"\nTotal de filas: {len(rows)}")


def print_duplicate_report(duplicate_groups: list[list[TicketRow]]) -> None:
    duplicate_count = sum(len(group) - 1 for group in duplicate_groups)
    print(f"\nDuplicados exactos normalizados: {duplicate_count}")

    if not duplicate_groups:
        print("  No se encontraron duplicados exactos.")
        return

    shown_groups = duplicate_groups[:MAX_DUPLICATE_GROUPS]
    for group in shown_groups:
        print("  - Grupo:")
        for row in group:
            print(f"    {location(row)} [{row.priority}] {row.text}")

    remaining_groups = len(duplicate_groups) - len(shown_groups)
    if remaining_groups > 0:
        print(f"  ... {remaining_groups} grupos adicionales no mostrados")


def print_similar_report(
    similar_pairs: list[tuple[TicketRow, TicketRow, set[str], float]]
) -> None:
    print(f"\nFrases demasiado parecidas: {len(similar_pairs)} pares posibles")

    if not similar_pairs:
        print("  No se encontraron frases demasiado parecidas.")
        return

    shown_pairs = similar_pairs[:MAX_SIMILAR_PAIRS]
    for left, right, shared_keywords, shared_ratio in shown_pairs:
        print(f"  - {location(left)} <-> {location(right)}")
        print(
            "    palabras compartidas: "
            f"{', '.join(sorted(shared_keywords))} "
            f"(ratio {shared_ratio:.2f})"
        )
        print(f"    A: {left.text}")
        print(f"    B: {right.text}")

    remaining_pairs = len(similar_pairs) - len(shown_pairs)
    if remaining_pairs > 0:
        print(f"  ... {remaining_pairs} pares adicionales no mostrados")


def main() -> int:
    all_rows: list[TicketRow] = []
    all_errors: list[str] = []
    all_warnings: list[str] = []
    sources = discover_sources()

    print("Archivos revisados:")
    for source in sources:
        print(f"  - {relative_path(source)}")

    for source in sources:
        rows, errors, warnings = read_rows(source)
        all_rows.extend(rows)
        all_errors.extend(errors)
        all_warnings.extend(warnings)

    print()
    print_counts(all_rows)

    duplicate_groups = find_duplicate_groups(all_rows)
    print_duplicate_report(duplicate_groups)

    similar_pairs = find_similar_pairs(all_rows)
    print_similar_report(similar_pairs)

    if all_warnings:
        print("\nAdvertencias:")
        for warning in all_warnings:
            print(f"  - {warning}")

    if all_errors:
        print("\nErrores:")
        for error in all_errors:
            print(f"  - {error}")

    if all_errors or duplicate_groups:
        print("\nResultado: validacion con observaciones criticas.")
        return 1

    print("\nResultado: validacion completada sin errores criticos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
