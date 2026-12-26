"""Exportador directo a Plantilla_Evaluacion_5_IAs_6000.xlsx compatible con 60351-IAs_COMPLETO.ipynb.
Conserva todas las fórmulas de Resumen_Estadistico y la hoja Rubrica_y_Diccionario,
limpia los datos de ejemplo y escribe los resultados reales en Datos_6000.
"""
import io
import os
import unicodedata
from pathlib import Path

import openpyxl

from evaluators.geval import alucinacion_binaria, normalize_error_type

DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "templates" / "Plantilla_Evaluacion_5_IAs_6000.xlsx"

TIPO_TO_SINGULAR = {
    "numericas": "Numérica",
    "numerica": "Numérica",
    "de identificacion": "De identificación",
    "definicionales": "Definicional",
    "definicional": "Definicional",
    "descriptivas": "Descriptiva",
    "descriptiva": "Descriptiva",
    "causales": "Causal",
    "causal": "Causal",
    "comparativas": "Comparativa",
    "comparativa": "Comparativa",
    "procedimentales": "Procedimental",
    "procedimental": "Procedimental",
    "de cita o localizacion": "De cita o localización",
}

PROVIDER_LABELS = {
    "gemini": "Gemini",
    "openai": "OpenAI",
    "deepseek": "DeepSeek",
    "grok": "Grok",
    "meta": "Meta AI",
}


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(c for c in nfkd if not unicodedata.combining(c)).strip().lower()


def normalize_carrera(ingenieria: str, question_id: str = "") -> str:
    s = _norm(ingenieria)
    if "sistema" in s:
        return "Sistemas"
    if "industrial" in s:
        return "Industrial"
    if "civil" in s:
        return "Civil"
    qid = (question_id or "").strip().upper()
    if qid.startswith(("SIS", "SYS")):
        return "Sistemas"
    if qid.startswith("IND"):
        return "Industrial"
    if qid.startswith("CIV"):
        return "Civil"
    return str(ingenieria or "").strip() or "Sin carrera"


def normalize_tipo_pregunta(tipo: str) -> str:
    return TIPO_TO_SINGULAR.get(_norm(tipo), str(tipo or "").strip())


def normalize_ia_modelo(provider: str) -> str:
    raw = str(provider or "").strip()
    if not raw:
        return "IA_Desconocida"
    prefix = raw.split(":", 1)[0].split("-", 1)[0].strip().lower()
    if prefix in PROVIDER_LABELS:
        return PROVIDER_LABELS[prefix]
    return raw


def _to_int_score(val) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(max(0, min(5, round(float(val)))))
    except (ValueError, TypeError):
        return None


def _to_bin(val, nivel_fallback: str = "") -> int | None:
    if val in (0, 1, "0", "1"):
        return int(val)
    b = alucinacion_binaria(nivel_fallback)
    return b if isinstance(b, int) else None


def build_colab_excel_bytes(
    rows: list[dict],
    template_path: str | os.PathLike | None = None,
) -> bytes:
    """Genera el archivo .xlsx listo para subir a Google Colab (60351-IAs_COMPLETO.ipynb)."""
    tpl = Path(template_path) if template_path else DEFAULT_TEMPLATE_PATH
    if not tpl.exists():
        raise FileNotFoundError(f"No se encontró la plantilla Excel en: {tpl}")

    wb = openpyxl.load_workbook(tpl)
    ws = wb["Datos_6000"]

    # 1. Limpiar las filas de ejemplo existentes (mantener encabezados en fila 1)
    max_existing = max(ws.max_row, 6001)
    for r in range(2, max_existing + 1):
        for c in range(1, 17):
            ws.cell(r, c).value = None

    # 2. Escribir filas reales evaluadas
    detected_models: list[str] = []
    out_row = 2
    for row in rows:
        ia_name = normalize_ia_modelo(row.get("provider") or row.get("IA_Modelo") or "")
        if ia_name not in detected_models:
            detected_models.append(ia_name)

        qid = str(row.get("id") or row.get("ID_Pregunta") or "").strip()
        carrera = normalize_carrera(row.get("ingenieria") or row.get("Carrera") or "", qid)
        especialidad = str(row.get("especialidad") or row.get("Especialidad") or "").strip()
        tipo_raw = str(row.get("tipo") or row.get("Tipo_Pregunta") or "").strip()
        tipo_norm = normalize_tipo_pregunta(tipo_raw)

        e1 = _to_int_score(row.get("juez1_puntuacion", row.get("Evaluador_1")))
        e2 = _to_int_score(row.get("juez2_puntuacion", row.get("Evaluador_2")))
        consenso = _to_int_score(row.get("puntaje_final", row.get("Puntaje_Consenso")))
        if consenso is None and e1 is not None and e2 is not None:
            consenso = int(round((e1 + e2) / 2))

        aluc1 = _to_bin(row.get("aluc_e1", row.get("Aluc_E1")), str(row.get("juez1_nivel", "")))
        aluc2 = _to_bin(row.get("aluc_e2", row.get("Aluc_E2")), str(row.get("juez2_nivel", "")))
        aluc_final = _to_bin(
            row.get("alucinacion_final", row.get("Alucinacion")),
            str(row.get("nivel_final", "")),
        )

        err_raw = row.get("error_tipo_final") or row.get("Error_Tipo") or ""
        nivel_final = str(row.get("nivel_final") or ("ninguna" if aluc_final == 0 else "grave"))
        err_tipo = (
            normalize_error_type(err_raw, tipo_raw, consenso, nivel_final)
            if consenso is not None
            else ""
        )

        ws.cell(out_row, 1).value = f"REG-{out_row - 1:04d}"
        ws.cell(out_row, 2).value = qid
        ws.cell(out_row, 3).value = ia_name
        ws.cell(out_row, 4).value = carrera
        ws.cell(out_row, 5).value = especialidad
        ws.cell(out_row, 6).value = tipo_norm
        ws.cell(out_row, 7).value = e1
        ws.cell(out_row, 8).value = e2
        ws.cell(out_row, 9).value = consenso
        ws.cell(out_row, 10).value = f"=ABS(G{out_row}-H{out_row})" if (e1 is not None and e2 is not None) else None
        ws.cell(out_row, 11).value = aluc1
        ws.cell(out_row, 12).value = aluc2
        ws.cell(out_row, 13).value = aluc_final
        ws.cell(out_row, 14).value = err_tipo
        ws.cell(out_row, 15).value = f"=IF(I{out_row}>=4,1,0)" if consenso is not None else None
        ws.cell(out_row, 16).value = f"=IF(I{out_row}=0,1,0)" if consenso is not None else None
        out_row += 1

    # 3. Actualizar etiquetas de los 5 modelos en Resumen_Estadistico para que coincidan las fórmulas
    if "Resumen_Estadistico" in wb.sheetnames and detected_models:
        ws_res = wb["Resumen_Estadistico"]
        # Orden estándar preferido si están presentes
        preferred = ["Gemini", "OpenAI", "DeepSeek", "Grok", "Meta AI"]
        ordered = [m for m in preferred if m in detected_models] + [
            m for m in detected_models if m not in preferred
        ]
        while len(ordered) < 5:
            ordered.append(f"IA_{len(ordered) + 1}")
        ordered = ordered[:5]

        for idx, label in enumerate(ordered):
            ws_res.cell(8 + idx, 1).value = label   # Tabla 1: A8:A12
            ws_res.cell(16 + idx, 1).value = label  # Tabla 2: A16:A20
            ws_res.cell(15, 8 + idx).value = label  # Tabla 3: H15:L15

    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()
