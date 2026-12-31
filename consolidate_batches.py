"""Consolidador independiente de lotes CSV en un único archivo (y opcionalmente Excel).

Útil cuando ya tienes los archivos de lotes (batch_01.csv..batch_12.csv o los legados
lote_01.csv..lote_12.csv) y solo necesitas unirlos en un solo CSV listo para Excel/Colab
sin volver a ejecutar ninguna API.

Uso:
    python consolidate_batches.py
    python consolidate_batches.py --input-dir salidas_lotes --output consolidated_batches.csv
    python consolidate_batches.py --input-dir batch_outputs --output consolidated_batches.csv --excel-out Plantilla_Evaluacion_5_IAs_6000_FINAL.xlsx
"""
import argparse
import csv
import re
from pathlib import Path

BATCH_FILE_RE = re.compile(r"^(?:batch|lote)_(\d+)\.csv$", re.IGNORECASE)


def list_batch_csvs(input_dir: Path) -> list[Path]:
    """Devuelve los CSV de lotes ordenados numéricamente (soporta batch_XX.csv y lote_XX.csv)."""
    if not input_dir.exists():
        return []
    files = [p for p in input_dir.iterdir() if p.is_file() and BATCH_FILE_RE.match(p.name)]
    return sorted(files, key=lambda p: int(BATCH_FILE_RE.match(p.name).group(1)))


def resolve_input_dir(requested: str | None) -> Path:
    """Usa la carpeta indicada o busca automáticamente entre batch_outputs/ y salidas_lotes/."""
    if requested:
        return Path(requested)
    for candidate in ("batch_outputs", "salidas_lotes"):
        path = Path(candidate)
        if list_batch_csvs(path):
            return path
    return Path("batch_outputs")


def consolidate_batch_csvs(
    input_dir: Path,
    csv_out: Path,
    deduplicate: bool = True,
) -> tuple[list[dict], int]:
    """Agrupa todos los lotes de input_dir en un solo CSV UTF-8 con BOM y columna 'batch'."""
    batch_files = list_batch_csvs(input_dir)
    if not batch_files:
        raise FileNotFoundError(
            f"No se encontraron archivos batch_XX.csv ni lote_XX.csv en: {input_dir}"
        )

    all_rows: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    fieldnames: list[str] = ["batch"]
    seen_fields = {"batch"}

    for csv_path in batch_files:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for col in reader.fieldnames or []:
                if col and col not in seen_fields:
                    fieldnames.append(col)
                    seen_fields.add(col)

            for row in reader:
                key = (row.get("id", "").strip(), row.get("provider", "").strip())
                if deduplicate and key != ("", "") and key in seen_keys:
                    continue
                seen_keys.add(key)
                row_copy = dict(row)
                row_copy["batch"] = csv_path.stem
                all_rows.append(row_copy)

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    print(
        f"[CONSOLIDATED CSV] {len(all_rows)} filas desde {len(batch_files)} lotes -> {csv_out}",
        flush=True,
    )
    return all_rows, len(batch_files)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consolida todos los archivos batch_XX.csv / lote_XX.csv en un único CSV."
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Carpeta con los CSV de lotes (por defecto busca batch_outputs/ o salidas_lotes/)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="consolidated_batches.csv",
        help="Ruta del archivo CSV consolidado de salida",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Conserva filas duplicadas por (id, provider) si existieran entre lotes",
    )
    parser.add_argument(
        "--excel-out",
        default=None,
        help="Opcional: también genera la plantilla Excel final para Colab en esta ruta",
    )
    parser.add_argument(
        "--template",
        default=None,
        help="Ruta a Plantilla_Evaluacion_5_IAs_6000.xlsx (solo si se usa --excel-out)",
    )
    args = parser.parse_args()

    input_dir = resolve_input_dir(args.input_dir)
    rows, _ = consolidate_batch_csvs(
        input_dir,
        Path(args.output),
        deduplicate=not args.keep_duplicates,
    )

    if args.excel_out:
        from evaluators.excel_export import DEFAULT_TEMPLATE_PATH, build_colab_excel_bytes

        tpl = Path(args.template) if args.template else DEFAULT_TEMPLATE_PATH
        xlsx_bytes = build_colab_excel_bytes(rows, template_path=tpl)
        excel_path = Path(args.excel_out)
        excel_path.parent.mkdir(parents=True, exist_ok=True)
        excel_path.write_bytes(xlsx_bytes)
        print(f"[EXCEL COLAB] {len(rows)} filas exportadas -> {excel_path}", flush=True)


if __name__ == "__main__":
    main()
