"""Ejecutor por bloques del benchmark (p. ej. 12 lotes de 100 o 6 lotes de 200 preguntas).

Comparte exactamente la misma caché SQLite (cache/api_cache.db), los mismos 5 modelos
básicos (providers.py) y el mismo panel de jueces (evaluators/pipeline.py) que la app web.
Guarda cada lote en CSV al terminar y genera la plantilla Excel final para Google Colab.

Uso:
    python run_benchmark_lotes.py --input preguntas_benchmark_v6_open_access.xlsx --batch-size 100
    python run_benchmark_lotes.py --input preguntas_benchmark_v6_open_access.xlsx --batch-size 200 --start-batch 1 --end-batch 3
    python run_benchmark_lotes.py --export-only --output-dir salidas_lotes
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

from evaluators.excel_export import DEFAULT_TEMPLATE_PATH, build_colab_excel_bytes
from evaluators.pipeline import run_evaluation_pipeline
from main import parse_rows
from providers import PROVIDERS

CSV_FIELDS = [
    "id",
    "ingenieria",
    "especialidad",
    "tipo",
    "question",
    "respuesta_referencia",
    "provider",
    "answer",
    "latency_ms",
    "deterministic_match",
    "nli_align_score",
    "nli_contradiction_max",
    "nli_contradiction_mean",
    "juez1_usado",
    "juez1_puntuacion",
    "juez1_nivel",
    "juez1_error_tipo",
    "juez1_factscore",
    "juez1_observaciones",
    "juez2_usado",
    "juez2_puntuacion",
    "juez2_nivel",
    "juez2_error_tipo",
    "juez2_factscore",
    "juez2_observaciones",
    "desempate_activado",
    "desempate_usado",
    "desempate_puntuacion",
    "desempate_nivel",
    "desempate_error_tipo",
    "desempate_observaciones",
    "diferencia_puntaje",
    "aluc_e1",
    "aluc_e2",
    "alucinacion_final",
    "puntaje_final",
    "nivel_final",
    "error_tipo_final",
]


def load_questions(input_path: Path) -> list[dict]:
    if input_path.suffix.lower() == ".csv":
        with input_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = list(csv.reader(f))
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
    ai_sem = asyncio.Semaphore(ai_concurrency)
    judge_sem = asyncio.Semaphore(judge_concurrency)

    total_items = len(questions) * len(model_keys)
    ai_done = 0
    judge_done = 0

    # Fase 1: respuestas de las 5 IAs
    async def ask_one(q: dict, mkey: str) -> dict:
        nonlocal ai_done
        question_text = q.get("question") or q.get("enunciado_es") or ""
        async with ai_sem:
            res = await PROVIDERS[mkey].ask(
                question_text, temperature=0.0, use_cache=use_cache
            )
        ai_done += 1
        if ai_done % 25 == 0 or ai_done == total_items:
            print(f"  [FASE 1 · IAs] {ai_done}/{total_items} respuestas", flush=True)
        return {**q, "question": question_text, **res}

    ai_tasks = [ask_one(q, m) for q in questions for m in model_keys]
    ai_items = await asyncio.gather(*ai_tasks)

    # Fase 2: panel de jueces (Mistral + Qwen + Claude si diferencia >= 2 o discrepancia de alucinación)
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
        j1 = verdict.get("juez_1") or {}
        j2 = verdict.get("juez_2") or {}
        j3 = verdict.get("juez_desempate") or {}
        det = verdict.get("deterministic") or {}
        return {
            "id": item.get("id", ""),
            "ingenieria": item.get("ingenieria", ""),
            "especialidad": item.get("especialidad", ""),
            "tipo": item.get("tipo", ""),
            "question": item.get("question", ""),
            "respuesta_referencia": item.get("respuesta_referencia", ""),
            "provider": item.get("provider", ""),
            "answer": item.get("answer", ""),
            "latency_ms": item.get("latency_ms", ""),
            "deterministic_match": det.get("coincide", ""),
            "nli_align_score": verdict.get("nli_align_score", ""),
            "nli_contradiction_max": verdict.get("nli_contradiction_max", ""),
            "nli_contradiction_mean": verdict.get("nli_contradiction_mean", ""),
            "juez1_usado": j1.get("judge_used", ""),
            "juez1_puntuacion": j1.get("puntuacion_obtenida", ""),
            "juez1_nivel": j1.get("nivel_alucinacion", ""),
            "juez1_error_tipo": j1.get("error_tipo", ""),
            "juez1_factscore": j1.get("factscore", ""),
            "juez1_observaciones": j1.get("observaciones", ""),
            "juez2_usado": j2.get("judge_used", ""),
            "juez2_puntuacion": j2.get("puntuacion_obtenida", ""),
            "juez2_nivel": j2.get("nivel_alucinacion", ""),
            "juez2_error_tipo": j2.get("error_tipo", ""),
            "juez2_factscore": j2.get("factscore", ""),
            "juez2_observaciones": j2.get("observaciones", ""),
            "desempate_activado": 1 if verdict.get("desempate_activado") else 0,
            "desempate_usado": j3.get("judge_used", "") if j3 else "",
            "desempate_puntuacion": j3.get("puntuacion_obtenida", "") if j3 else "",
            "desempate_nivel": j3.get("nivel_alucinacion", "") if j3 else "",
            "desempate_error_tipo": j3.get("error_tipo", "") if j3 else "",
            "desempate_observaciones": j3.get("observaciones", "") if j3 else "",
            "diferencia_puntaje": verdict.get("diferencia_puntaje", ""),
            "aluc_e1": verdict.get("aluc_e1", ""),
            "aluc_e2": verdict.get("aluc_e2", ""),
            "alucinacion_final": verdict.get("alucinacion_final", ""),
            "puntaje_final": verdict.get("puntaje_final", ""),
            "nivel_final": verdict.get("nivel_final", ""),
            "error_tipo_final": verdict.get("error_tipo_final", ""),
        }

    return await asyncio.gather(*(judge_one(it) for it in ai_items))


def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export_combined_excel(output_dir: Path, excel_out: Path, template_path: Path) -> int:
    csv_files = sorted(output_dir.glob("lote_*.csv"))
    if not csv_files:
        print("[AVISO] No se encontraron archivos lote_*.csv para exportar.")
        return 0
    all_rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for p in csv_files:
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                key = (r.get("id", ""), r.get("provider", ""))
                if key not in seen:
                    seen.add(key)
                    all_rows.append(r)
    data = build_colab_excel_bytes(all_rows, template_path=template_path)
    excel_out.write_bytes(data)
    print(f"[OK] Plantilla Colab generada: {excel_out} ({len(all_rows)} filas desde {len(csv_files)} lotes)")
    return len(all_rows)


async def main_async(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.export_only:
        export_combined_excel(output_dir, Path(args.excel_out), Path(args.template))
        return

    questions = load_questions(Path(args.input))
    model_keys = list(PROVIDERS.keys())
    if not model_keys:
        raise RuntimeError("No hay proveedores configurados en .env.")

    total_batches = math.ceil(len(questions) / args.batch_size)
    start_b = max(1, args.start_batch)
    end_b = min(total_batches, args.end_batch or total_batches)

    print(
        f"[INICIO] {len(questions)} preguntas | {len(model_keys)} IAs ({', '.join(model_keys)}) | "
        f"{total_batches} lotes de {args.batch_size} | Ejecutando lotes {start_b}..{end_b}"
    )

    for b in range(start_b, end_b + 1):
        out_csv = output_dir / f"lote_{b:02d}.csv"
        if out_csv.exists() and not args.force:
            print(f"[OMITIDO] {out_csv.name} ya existe (usa --force para regenerar).")
            continue
        i0 = (b - 1) * args.batch_size
        i1 = min(b * args.batch_size, len(questions))
        chunk = questions[i0:i1]
        t0 = time.perf_counter()
        print(f"[LOTE {b:02d}/{total_batches}] Preguntas {i0 + 1}..{i1} ({len(chunk) * len(model_keys)} evaluaciones)...")
        rows = await run_batch(
            chunk,
            model_keys=model_keys,
            ai_concurrency=args.ai_concurrency,
            judge_concurrency=args.judge_concurrency,
            use_cache=not args.no_cache,
        )
        save_csv(rows, out_csv)
        dt = time.perf_counter() - t0
        ties = sum(int(r.get("desempate_activado", 0)) for r in rows)
        print(
            f"[OK LOTE {b:02d}/{total_batches}] Guardado {out_csv.name} ({len(rows)} filas, "
            f"{ties} desempates [{ties / max(1, len(rows)) * 100:.1f}%]) en {dt / 60:.1f} min."
        )

    export_combined_excel(output_dir, Path(args.excel_out), Path(args.template))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta el benchmark de alucinaciones por bloques.")
    parser.add_argument("--input", default="preguntas_benchmark_v6_open_access.xlsx", help="Ruta al Excel/CSV del benchmark")
    parser.add_argument("--batch-size", type=int, default=100, help="Preguntas por bloque (100 = 12 lotes, 200 = 6 lotes)")
    parser.add_argument("--start-batch", type=int, default=1, help="Lote inicial (1-indexado)")
    parser.add_argument("--end-batch", type=int, default=0, help="Lote final (0 = hasta el último)")
    parser.add_argument("--ai-concurrency", type=int, default=5, help="Llamadas paralelas a las 5 IAs")
    parser.add_argument("--judge-concurrency", type=int, default=6, help="Evaluaciones paralelas del panel de jueces")
    parser.add_argument("--output-dir", default="salidas_lotes", help="Carpeta para guardar cada lote CSV")
    parser.add_argument("--excel-out", default="Plantilla_Evaluacion_5_IAs_6000_FINAL.xlsx", help="Excel final para Colab")
    parser.add_argument("--template", default=str(DEFAULT_TEMPLATE_PATH), help="Plantilla Excel base")
    parser.add_argument("--force", action="store_true", help="Re-ejecuta lotes cuyo CSV ya existe")
    parser.add_argument("--no-cache", action="store_true", help="Desactiva la caché SQLite")
    parser.add_argument("--export-only", action="store_true", help="Solo combina los lote_*.csv existentes en el Excel final")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()