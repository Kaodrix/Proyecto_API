import asyncio
import csv
import io
import re
from dotenv import load_dotenv

load_dotenv()  # Debe ejecutarse ANTES de importar providers y evaluators

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
import httpx
import openpyxl
from pydantic import BaseModel, Field

from evaluators.cache import clear_cache, get_cache_stats
from evaluators.llm_client import get_available_judges
from evaluators.pipeline import run_evaluation_pipeline
from providers import PROVIDERS

app = FastAPI(title="Evaluador de Alucinaciones IA")


def parse_rows(headers: list[str], rows: list[tuple]) -> list[dict]:
    idx = {str(h).strip(): i for i, h in enumerate(headers) if h is not None}
    if "Enunciado (ES)" not in idx:
        return []

    def get(row, col):
        i = idx.get(col)
        return "" if i is None or i >= len(row) or row[i] is None else str(row[i]).strip()

    items = []
    for row in rows:
        enunciado_es = get(row, "Enunciado (ES)")
        if not enunciado_es:
            continue
        items.append({
            "id": get(row, "ID"),
            "ingenieria": get(row, "Ingeniería"),
            "especialidad": get(row, "Especialidad"),
            "tipo": get(row, "Tipo de pregunta"),
            "enunciado_es": enunciado_es,
            "question_en": get(row, "Question (EN)"),
            "respuesta_referencia": get(row, "Respuesta de referencia (ES)"),
            "criterios_aceptacion": get(row, "Criterios de aceptación (ES)"),
            "justificacion_base": get(row, "Justificación / base verificable (ES)"),
            "localizador": get(row, "Capítulo / sección / localizador"),
            "senal_alucinacion": get(row, "Señal de posible alucinación (ES)"),
            "puntuacion_maxima": get(row, "Puntuación máxima") or "5",
        })
    return items


def parse_xlsx_bytes(content: bytes) -> dict[str, list[dict]]:
    wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    banks: dict[str, list[dict]] = {}
    try:
        for name in wb.sheetnames:
            ws = wb[name]
            all_rows = list(ws.iter_rows(values_only=True))
            if len(all_rows) < 2:
                continue
            parsed = parse_rows(list(all_rows[0]), all_rows[1:])
            if parsed:
                banks[name] = parsed
    finally:
        wb.close()
    return banks


def extract_sheet_id(raw_url: str) -> str | None:
    text = (raw_url or "").strip()
    if not text:
        return None
    match_url = re.search(r"/d/([a-zA-Z0-9-_]+)", text)
    if match_url:
        return match_url.group(1)
    # También acepta el ID directo sin URL completa
    if re.fullmatch(r"[a-zA-Z0-9-_]{20,}", text):
        return text
    return None


@app.get("/api/models")
def list_models():
    return {"models": list(PROVIDERS.keys())}


@app.get("/api/judges")
def list_judges():
    return {"judges": get_available_judges()}


@app.get("/api/cache/stats")
def cache_stats():
    return get_cache_stats()


@app.post("/api/cache/clear")
def cache_clear():
    return {"cleared": clear_cache()}


@app.post("/api/upload-excel")
async def upload_excel(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".xlsx"):
        raise HTTPException(status_code=400, detail="Sube un archivo .xlsx válido.")

    content = await file.read()
    try:
        banks = parse_xlsx_bytes(content)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"No se pudo leer el archivo .xlsx: {e}")

    if not banks:
        raise HTTPException(status_code=400, detail="No se encontraron hojas con la columna 'Enunciado (ES)'.")
    return {"sheets": banks}


class GSheetRequest(BaseModel):
    url: str


@app.post("/api/load-gsheet")
async def load_gsheet(req: GSheetRequest):
    sheet_id = extract_sheet_id(req.url)
    if not sheet_id:
        raise HTTPException(
            status_code=400,
            detail="URL o identificador de Google Sheets no válido.",
        )

    match_gid = re.search(r"gid=(\d+)", req.url)
    gid = match_gid.group(1) if match_gid else None

    # 1. Intentar descargar el libro completo como .xlsx (funciona SIN gid y devuelve los nombres reales de las hojas)
    xlsx_urls = [
        f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=xlsx",
        f"https://drive.google.com/uc?export=download&id={sheet_id}",
    ]
    async with httpx.AsyncClient(follow_redirects=True, timeout=30) as client:
        for url in xlsx_urls:
            try:
                resp = await client.get(url)
                if resp.status_code == 200 and resp.content[:4] == b"PK\x03\x04":
                    banks = parse_xlsx_bytes(resp.content)
                    if banks:
                        return {"sheets": banks}
            except Exception:
                continue

        # 2. Respaldo CSV si el archivo no permitió exportación .xlsx
        csv_url = (
            f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
            if gid
            else f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv"
        )
        resp = await client.get(csv_url)
        if resp.status_code != 200 or "<html" in resp.text[:200].lower():
            raise HTTPException(
                status_code=400,
                detail="No se pudo leer el Sheet. Verifica que esté compartido como 'Cualquier persona con el enlace puede ver' o sube el archivo .xlsx.",
            )

        reader = list(csv.reader(io.StringIO(resp.text)))
        parsed = parse_rows(reader[0], reader[1:]) if len(reader) > 1 else []
        if not parsed:
            raise HTTPException(status_code=400, detail="No se encontró la columna 'Enunciado (ES)' en esa pestaña.")
        sheet_label = f"Hoja principal" if not gid else f"Hoja (gid={gid})"
        return {"sheets": {sheet_label: parsed}}


class QuestionItem(BaseModel):
    id: str = ""
    especialidad: str = ""
    tipo: str = ""
    question: str
    respuesta_referencia: str = ""
    criterios_aceptacion: str = ""
    justificacion_base: str = ""
    localizador: str = ""
    senal_alucinacion: str = ""
    puntuacion_maxima: str = "5"


class EvalRequest(BaseModel):
    questions: list[QuestionItem] = Field(..., min_length=1)
    models: list[str] = Field(default=["gemini-basico"], min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    use_cache: bool = Field(default=True)


@app.post("/api/evaluate")
async def evaluate_batch(req: EvalRequest):
    for m in req.models:
        if m not in PROVIDERS:
            raise HTTPException(status_code=400, detail=f"Modelo no soportado o sin API key: {m}")

    semaphore = asyncio.Semaphore(2)

    async def run_one(item: QuestionItem):
        async def call_model(model_key: str):
            async with semaphore:
                return await PROVIDERS[model_key].ask(
                    item.question,
                    temperature=req.temperature,
                    use_cache=req.use_cache,
                )

        outputs = await asyncio.gather(*(call_model(m) for m in req.models))
        return {**item.model_dump(), "responses": outputs}

    results = await asyncio.gather(*(run_one(q) for q in req.questions))

    total_in = sum(r.get("tokens_in", 0) for item in results for r in item["responses"])
    total_out = sum(r.get("tokens_out", 0) for item in results for r in item["responses"])
    cache_hits = sum(1 for item in results for r in item["responses"] if r.get("from_cache"))

    return {
        "results": results,
        "usage": {"tokens_in": total_in, "tokens_out": total_out, "cache_hits": cache_hits},
    }


class JudgeItem(BaseModel):
    id: str = ""
    tipo: str = ""
    question: str
    respuesta_referencia: str = ""
    criterios_aceptacion: str = ""
    justificacion_base: str = ""
    localizador: str = ""
    senal_alucinacion: str = ""
    puntuacion_maxima: str = "5"
    provider: str = ""
    answer: str


class JudgeBatchRequest(BaseModel):
    items: list[JudgeItem] = Field(..., min_length=1)
    judge_1: str = Field(default="mistral")
    judge_2: str = Field(default="qwen")
    tiebreaker_judge: str = Field(default="claude")
    use_cache: bool = Field(default=True)
    economy_fast_path: bool = Field(default=False)


@app.post("/api/judge")
async def judge_batch(req: JudgeBatchRequest):
    if req.judge_1 != "auto" and req.judge_2 != "auto" and req.judge_1 == req.judge_2:
        raise HTTPException(
            status_code=400,
            detail="Juez 1 y Juez 2 deben ser proveedores distintos.",
        )
    if req.tiebreaker_judge not in ("auto", "none") and req.tiebreaker_judge in (req.judge_1, req.judge_2):
        raise HTTPException(
            status_code=400,
            detail="El desempatador debe ser distinto a Juez 1 y Juez 2.",
        )

    semaphore = asyncio.Semaphore(3)

    async def run_one(item: JudgeItem):
        async with semaphore:
            verdict = await run_evaluation_pipeline(
                item.model_dump(),
                judge_1=req.judge_1,
                judge_2=req.judge_2,
                tiebreaker_judge=req.tiebreaker_judge,
                use_cache=req.use_cache,
                economy_fast_path=req.economy_fast_path,
            )
            return {"id": item.id, "provider": item.provider, **verdict}

    verdicts = await asyncio.gather(*(run_one(i) for i in req.items))

    total_in = sum(v.get("tokens_in", 0) for v in verdicts)
    total_out = sum(v.get("tokens_out", 0) for v in verdicts)
    cache_hits = sum(v.get("cache_hits", 0) for v in verdicts)

    return {
        "verdicts": verdicts,
        "usage": {"tokens_in": total_in, "tokens_out": total_out, "cache_hits": cache_hits},
    }


app.mount("/", StaticFiles(directory="static", html=True), name="static")
