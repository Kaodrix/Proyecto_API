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


@app.get("/api/models")
def list_models():
    return {"models": list(PROVIDERS.keys())}


@app.post("/api/upload-excel")
async def upload_excel(file: UploadFile = File(...)):
    if not file.filename.endswith(".xlsx"):
        raise HTTPException(status_code=400, detail="Sube un archivo .xlsx válido.")

    content = await file.read()
    wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    banks = {}

    for name in wb.sheetnames:
        ws = wb[name]
        all_rows = list(ws.iter_rows(values_only=True))
        if len(all_rows) < 2:
            continue
        parsed = parse_rows(list(all_rows[0]), all_rows[1:])
        if parsed:
            banks[name] = parsed

    if not banks:
        raise HTTPException(status_code=400, detail="No se encontraron hojas con la columna 'Enunciado (ES)'.")
    return {"sheets": banks}


class GSheetRequest(BaseModel):
    url: str


@app.post("/api/load-gsheet")
async def load_gsheet(req: GSheetRequest):
    match_id = re.search(r"/d/([a-zA-Z0-9-_]+)", req.url)
    if not match_id:
        raise HTTPException(status_code=400, detail="URL de Google Sheets no válida.")
    sheet_id = match_id.group(1)
    match_gid = re.search(r"gid=(\d+)", req.url)
    gid = match_gid.group(1) if match_gid else "0"

    export_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
    async with httpx.AsyncClient(follow_redirects=True, timeout=20) as client:
        resp = await client.get(export_url)
    if resp.status_code != 200 or "<html" in resp.text[:200].lower():
        raise HTTPException(
            status_code=400,
            detail="No se pudo leer el Sheet. Verifica que esté compartido como 'Cualquier persona con el enlace puede ver' o sube el archivo .xlsx.",
        )

    reader = list(csv.reader(io.StringIO(resp.text)))
    parsed = parse_rows(reader[0], reader[1:]) if len(reader) > 1 else []
    if not parsed:
        raise HTTPException(status_code=400, detail="No se encontró la columna 'Enunciado (ES)' en esa pestaña.")
    return {"sheets": {f"Google Sheet (gid={gid})": parsed}}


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
    models: list[str] = Field(default=["gemini-helium"])
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


@app.post("/api/evaluate")
async def evaluate_batch(req: EvalRequest):
    for m in req.models:
        if m not in PROVIDERS:
            raise HTTPException(status_code=400, detail=f"Modelo no soportado: {m}")

    semaphore = asyncio.Semaphore(2)

    async def run_one(item: QuestionItem):
        async def call_model(model_key: str):
            async with semaphore:
                return await PROVIDERS[model_key].ask(item.question, req.temperature)

        outputs = await asyncio.gather(*(call_model(m) for m in req.models))
        return {**item.model_dump(), "responses": outputs}

    results = await asyncio.gather(*(run_one(q) for q in req.questions))
    return {"results": results}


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
    judge_provider: str = Field(default="auto")  # "auto" (juez cruzado), "gemini" o "openai"


@app.post("/api/judge")
async def judge_batch(req: JudgeBatchRequest):
    semaphore = asyncio.Semaphore(3)

    async def run_one(item: JudgeItem):
        async with semaphore:
            verdict = await run_evaluation_pipeline(item.model_dump(), req.judge_provider)
            return {"id": item.id, "provider": item.provider, **verdict}

    verdicts = await asyncio.gather(*(run_one(i) for i in req.items))
    return {"verdicts": verdicts}


app.mount("/", StaticFiles(directory="static", html=True), name="static")
