"""Convierte uno o varios CSV de evaluación en la plantilla Excel lista para Google Colab.

Acepta tanto CSV generados con encabezados en inglés como archivos legados en español,
elimina duplicados por (id, provider) y rellena Plantilla_Evaluacion_5_IAs_6000.xlsx.

Uso:
    python convert_csv_to_template.py batch_01.csv batch_02.csv -o Plantilla_Evaluacion_5_IAs_6000_FINAL.xlsx
"""
import argparse
import csv
from pathlib import Path

from evaluators.excel_export import DEFAULT_TEMPLATE_PATH, build_colab_excel_bytes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combina uno o más CSV de evaluación y rellena Plantilla_Evaluacion_5_IAs_6000.xlsx"
    )
    parser.add_argument("csv_files", nargs="+", help="Uno o más archivos CSV exportados")
    parser.add_argument(
        "-o",
        "--output",
        default="Plantilla_Evaluacion_5_IAs_6000_FINAL.xlsx",
        help="Archivo Excel de salida listo para Colab",
    )
    parser.add_argument(
        "-t",
        "--template",
        default=str(DEFAULT_TEMPLATE_PATH),
        help="Ruta a Plantilla_Evaluacion_5_IAs_6000.xlsx",
    )
    args = parser.parse_args()

    all_rows: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    for path_str in args.csv_files:
        csv_path = Path(path_str)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                key = (row.get("id", "").strip(), row.get("provider", "").strip())
                if key != ("", "") and key in seen_keys:
                    continue
                seen_keys.add(key)
                all_rows.append(row)

    xlsx_bytes = build_colab_excel_bytes(all_rows, template_path=args.template)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(xlsx_bytes)
    print(f"Listo: {len(all_rows)} filas exportadas a {out_path}")


if __name__ == "__main__":
    main()
