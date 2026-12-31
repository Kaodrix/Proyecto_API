"""Ejecutor por lotes del benchmark (por ejemplo, 12 lotes de 100 o 6 lotes de 200 preguntas).

Reutiliza exactamente la misma caché SQLite (cache/api_cache.db), los mismos 5 modelos
configurados en providers.py y el mismo panel de jueces de evaluators/pipeline.py.
Al finalizar guarda cada lote en CSV, los agrupa en un único CSV consolidado y genera
la plantilla Excel lista para Google Colab.

Uso:
    python run_benchmark_batches.py --input preguntas_benchmark.xlsx --batch-size 100
    python run_benchmark_batches.py --input preguntas_benchmark.xlsx --batch-size 200 --start-batch 1 --end-batch 3
    python run_benchmark_batches.py --export-only --output-dir batch_outputs
"""
import argparse
import asyncio
import csv
import math
import time
from pathlib import Path

import openpyxl
from dotenv import load_dotenv

load_dotenv()

from consolidate_batches import consolidate_batch_csvs, list_batch_csvs
from evaluators.excel_export import DEFAULT_TEMPLATE_PATH, build_colab_excel_bytes
from evaluators.pipeline import run_evaluation_pipeline
from main import parse_rows
from providers import PROVIDERS

CSV_FIELDS = [
    "id",
    "engineering",
    "specialty",
    "question_type",
    "question",
    "reference_answer",
    "provider",
    "answer",
    "latency_ms",
    "deterministic_match",
    "nli_align_score",
    "nli_contradiction_max",
    "nli_contradiction_mean",
    "judge1_used",
    "judge1_score",
    "judge1_level",
    "judge1_error_type",
    "judge1_factscore",
    "judge1_notes",
    "judge2_used",
    "judge2_score",
    "judge2_level",
    "judge2_error_type",
    "judge2_factscore",
    "judge2_notes",
    "tiebreaker_triggered",
    "tiebreaker_used",
    "tiebreaker_score",
    "tiebreaker_level",
    "tiebreaker_error_type",
    "tiebreaker_notes",
    "score_diff",
    "halluc_e1",
    "halluc_e2",
    "final_hallucination",
    "final_score",
    "final_level",
    "final_error_type",
]


def load_questions(input_path: Path) -> list[dict]:
    """Carga el banco de preguntas desde un archivo .xlsx o .csv."""
    if input_path.suffix.lower() == ".csv":
        with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = list(csv.reader(handle))
        if len(reader) < 2:
            raise ValueError("El CSV no contiene filas de preguntas.")
        return parse_rows(reader[0], [tuple(r) for r in reader[1:]])

    wb = openpyxl.load_workbook(input_path, read_only=True, data_only=True)
    ws = wb["Banco_Preguntas"] if "Banco_Preguntas" in wb.sheetnames else wb.active
    raw_rows = list(ws.iter_rows(values_only=True))
    wb.close()
    if len(raw_rows) < 2:
        raise ValueError("El archivo Excel no contiene filas de preguntas.")
    headers = [str(h or "") for h in raw_rows[0]]
    return parse_rows(headers, raw_rows[1:])


async def run_batch(
    questions: list[dict],
    model_keys: list[str],
    ai_concurrency: int,
    judge_concurrency: int,
    use_cache: bool,
) -> list[dict]:
    """Ejecuta las dos fases de un lote: consulta a las IAs y evaluación con el panel de jueces."""
    ai_sem = asyncio.Semaphore(ai_concurrency)
    judge_sem = asyncio.Semaphore(judge_concurrency)

    total_items = len(questions) * len(model_keys)
    ai_done = 0
    judge_done = 0

    # Fase 1: obtenemos las respuestas de los 5 modelos en paralelo con semáforo
    async def ask_one(question_item: dict, model_key: str) -> dict:
        nonlocal ai_done
        question_text = question_item.get("question") or ""
        async with ai_sem:
            res = await PROVIDERS[model_key].ask(
                question_text, temperature=0.0, use_cache=use_cache
            )
        ai_done += 1
        if ai_done % 25 == 0 or ai_done == total_items:
            print(f"  [FASE 1 · IAs] {ai_done}/{total_items} respuestas", flush=True)
        return {**question_item, "question": question_text, **res}

    ai_tasks = [ask_one(q, m) for q in questions for m in model_keys]
    ai_items = await asyncio.gather(*ai_tasks)

    # Fase 2: pasamos cada respuesta por el pipeline determinista + NLI + jueces externos
    async def judge_one(item: dict) -> dict:
        nonlocal judge_done
        async with judge_sem:
            verdict = await run_evaluation_pipeline(
                item,
                judge_1="mistral",
                judge_2="qwen",
                tiebreaker_judge="claude",
                use_cache=use_cache,
                economy_fast_path=False,
            )
        judge_done += 1
        if judge_done % 25 == 0 or judge_done == total_items:
            print(f"  [FASE 2 · Jueces] {judge_done}/{total_items} evaluaciones", flush=True)

        j1 = verdict.get("judge_1") or {}
        j2 = verdict.get("judge_2") or {}
        j3 = verdict.get("tiebreaker_judge") or {}
        det = verdict.get("deterministic") or {}
        return {
            "id": item.get("id", ""),
            "engineering": item.get("engineering", ""),
            "specialty": item.get("specialty", ""),
            "question_type": item.get("question_type", ""),
            "question": item.get("question", ""),
            "reference_answer": item.get("reference_answer", ""),
            "provider": item.get("provider", ""),
            "answer": item.get("answer", ""),
            "latency_ms": item.get("latency_ms", ""),
            "deterministic_match": det.get("matched", ""),
            "nli_align_score": verdict.get("nli_align_score", ""),
            "nli_contradiction_max": verdict.get("nli_contradiction_max", ""),
            "nli_contradiction_mean": verdict.get("nli_contradiction_mean", ""),
            "judge1_used": j1.get("judge_used", ""),
            "judge1_score": j1.get("score", ""),
            "judge1_level": j1.get("hallucination_level", ""),
            "judge1_error_type": j1.get("error_type", ""),
            "judge1_factscore": j1.get("factscore", ""),
            "judge1_notes": j1.get("notes", ""),
            "judge2_used": j2.get("judge_used", ""),
            "judge2_score": j2.get("score", ""),
            "judge2_level": j2.get("hallucination_level", ""),
            "judge2_error_type": j2.get("error_type", ""),
            "judge2_factscore": j2.get("factscore", ""),
            "judge2_notes": j2.get("notes", ""),
            "tiebreaker_triggered": 1 if verdict.get("tiebreaker_triggered") else 0,
            "tiebreaker_used": j3.get("judge_used", "") if j3 else "",
            "tiebreaker_score": j3.get("score", "") if j3 else "",
            "tiebreaker_level": j3.get("hallucination_level", "") if j3 else "",
            "tiebreaker_error_type": j3.get("error_type", "") if j3 else "",
            "tiebreaker_notes": j3.get("notes", "") if j3 else "",
            "score_diff": verdict.get("score_diff", ""),
            "halluc_e1": verdict.get("halluc_e1", ""),
            "halluc_e2": verdict.get("halluc_e2", ""),
            "final_hallucination": verdict.get("final_hallucination", ""),
            "final_score": verdict.get("final_score", ""),
            "final_level": verdict.get("final_level", ""),
            "final_error_type": verdict.get("final_error_type", ""),
        }

    return await asyncio.gather(*(judge_one(it) for it in ai_items))


def save_csv(rows: list[dict], path: Path) -> None:
    """Guarda un lote individual en UTF-8 con BOM para que Excel abra bien las tildes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export_combined_outputs(
    output_dir: Path,
    csv_out: Path,
    excel_out: Path,
    template_path: Path,
) -> int:
    """Consolida todos los lotes en un único CSV y genera la plantilla Excel para Colab."""
    batch_files = list_batch_csvs(output_dir)
    if not batch_files:
        print(f"[AVISO] No se encontraron lotes CSV en {output_dir} para exportar.")
        return 0

    all_rows, file_count = consolidate_batch_csvs(output_dir, csv_out, deduplicate=True)
    xlsx_bytes = build_colab_excel_bytes(all_rows, template_path=template_path)
    excel_out.parent.mkdir(parents=True, exist_ok=True)
    excel_out.write_bytes(xlsx_bytes)
    print(f"[OK] Plantilla Colab generada: {excel_out} ({len(all_rows)} filas desde {file_count} lotes)")
    return len(all_rows)


async def main_async(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.export_only:
        export_combined_outputs(
            output_dir,
            Path(args.csv_out),
            Path(args.excel_out),
            Path(args.template),
        )
        return

    questions = load_questions(Path(args.input))
    model_keys = list(PROVIDERS.keys())
    if not model_keys:
        raise RuntimeError("No hay proveedores configurados en .env.")

    total_batches = math.ceil(len(questions) / args.batch_size)
    start_batch = max(1, args.start_batch)
    end_batch = min(total_batches, args.end_batch or total_batches)

    print(
        f"[INICIO] {len(questions)} preguntas | {len(model_keys)} IAs ({', '.join(model_keys)}) | "
        f"{total_batches} lotes de {args.batch_size} | Ejecutando lotes {start_batch}..{end_batch}"
    )

    for batch_num in range(start_batch, end_batch + 1):
        out_csv = output_dir / f"batch_{batch_num:02d}.csv"
        if out_csv.exists() and not args.force:
            print(f"[OMITIDO] {out_csv.name} ya existe (usa --force para regenerar).")
            continue

        start_idx = (batch_num - 1) * args.batch_size
        end_idx = min(batch_num * args.batch_size, len(questions))
        chunk = questions[start_idx:end_idx]

        t0 = time.perf_counter()
        print(
            f"[LOTE {batch_num:02d}/{total_batches}] Preguntas {start_idx + 1}..{end_idx} "
            f"({len(chunk) * len(model_keys)} evaluaciones)..."
        )
        rows = await run_batch(
            chunk,
            model_keys=model_keys,
            ai_concurrency=args.ai_concurrency,
            judge_concurrency=args.judge_concurrency,
            use_cache=not args.no_cache,
        )
        save_csv(rows, out_csv)

        elapsed = time.perf_counter() - t0
        ties = sum(int(r.get("tiebreaker_triggered", 0)) for r in rows)
        print(
            f"[OK LOTE {batch_num:02d}/{total_batches}] Guardado {out_csv.name} ({len(rows)} filas, "
            f"{ties} desempates [{ties / max(1, len(rows)) * 100:.1f}%]) en {elapsed / 60:.1f} min."
        )

    # Al terminar todos los lotes, generamos el CSV único consolidado y la plantilla Excel
    export_combined_outputs(
        output_dir,
        Path(args.csv_out),
        Path(args.excel_out),
        Path(args.template),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta el benchmark de alucinaciones por lotes.")
    parser.add_argument("--input", default="preguntas_benchmark.xlsx", help="Ruta al Excel/CSV del benchmark")
    parser.add_argument("--batch-size", type=int, default=100, help="Preguntas por lote (100 = 12 lotes)")
    parser.add_argument("--start-batch", type=int, default=1, help="Lote inicial (1-indexado)")
    parser.add_argument("--end-batch", type=int, default=0, help="Lote final (0 = hasta el último)")
    parser.add_argument("--ai-concurrency", type=int, default=5, help="Llamadas paralelas a las 5 IAs")
    parser.add_argument("--judge-concurrency", type=int, default=6, help="Evaluaciones paralelas de jueces")
    parser.add_argument("--output-dir", default="batch_outputs", help="Carpeta donde se guarda cada lote CSV")
    parser.add_argument("--csv-out", default="consolidated_batches.csv", help="CSV único consolidado")
    parser.add_argument(
        "--excel-out",
        default="Plantilla_Evaluacion_5_IAs_6000_FINAL.xlsx",
        help="Excel final para Google Colab",
    )
    parser.add_argument("--template", default=str(DEFAULT_TEMPLATE_PATH), help="Plantilla Excel base")
    parser.add_argument("--force", action="store_true", help="Re-ejecuta lotes cuyo CSV ya existe")
    parser.add_argument("--no-cache", action="store_true", help="Desactiva la caché SQLite")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Solo consolida los lotes existentes en CSV y genera la plantilla Excel",
    )
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
