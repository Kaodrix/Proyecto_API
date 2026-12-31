"""Exportador directo a Plantilla_Evaluacion_5_IAs_6000.xlsx para análisis en Google Colab.

- Respeta intactas las 16 columnas que espera el notebook en Datos_6000 (A..P).
- Agrega trazabilidad del panel de jueces en Q..U y genera la hoja Panel_Jueces.
"""
from copy import copy
import io
import os
import unicodedata
from pathlib import Path

import openpyxl

from evaluators.geval import binary_hallucination, normalize_error_type

DEFAULT_TEMPLATE_PATH = (
    Path(__file__).resolve().parent.parent / "templates" / "Plantilla_Evaluacion_5_IAs_6000.xlsx"
)

QUESTION_TYPE_SINGULAR = {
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

EXTRA_AUDIT_HEADERS = [
    "Juez_1_Modelo",
    "Juez_2_Modelo",
    "Desempatador_Modelo",
    "Desempatador_Puntaje",
    "Desempatador_Aluc",
]


def _norm(text: str) -> str:
    """Normaliza texto quitando tildes y espacios extra para comparaciones seguras."""
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(c for c in nfkd if not unicodedata.combining(c)).strip().lower()


def normalize_career(engineering: str, question_id: str = "") -> str:
    """Mapea el nombre de carrera o prefijo de ID a las 3 etiquetas de la plantilla Excel."""
    norm = _norm(engineering)
    if "sistema" in norm or "system" in norm:
        return "Sistemas"
    if "industrial" in norm:
        return "Industrial"
    if "civil" in norm:
        return "Civil"
    qid = (question_id or "").strip().upper()
    if qid.startswith(("SIS", "SYS")):
        return "Sistemas"
    if qid.startswith("IND"):
        return "Industrial"
    if qid.startswith("CIV"):
        return "Civil"
    return str(engineering or "").strip() or "Sin carrera"


def normalize_question_type(question_type: str) -> str:
    """Convierte el tipo de pregunta al formato singular que usa la plantilla."""
    return QUESTION_TYPE_SINGULAR.get(_norm(question_type), str(question_type or "").strip())


def normalize_ai_model(provider: str) -> str:
    """Formatea el proveedor como 'Familia (modelo)', por ejemplo 'Gemini (gemini-3.5-flash-lite)'."""
    raw = str(provider or "").strip()
    if not raw:
        return "IA_Desconocida"
    if ":" in raw:
        prefix, model_version = raw.split(":", 1)
        family = PROVIDER_LABELS.get(prefix.strip().lower(), prefix.strip())
        model_version = model_version.strip()
        return f"{family} ({model_version})" if model_version else family
    return raw


def _clean_judge_label(raw: str) -> str:
    """Limpia etiquetas técnicas que no corresponden a un modelo juez real."""
    cleaned = str(raw or "").strip()
    if not cleaned or cleaned in ("skipped", "config_error"):
        return ""
    return cleaned


def _to_int_score(value) -> int | None:
    """Convierte una puntuación a entero acotado entre 0 y 5."""
    if value is None or value == "":
        return None
    try:
        return int(max(0, min(5, round(float(value)))))
    except (ValueError, TypeError):
        return None


def _to_binary(value, level_fallback: str = "") -> int | None:
    """Normaliza la bandera de alucinación a 0 o 1, usando el nivel textual como respaldo."""
    if value in (0, 1, "0", "1"):
        return int(value)
    binary = binary_hallucination(level_fallback)
    return binary if isinstance(binary, int) else None


def _copy_cell_style(src_cell, dst_cell) -> None:
    """Copia el estilo visual de una celda de encabezado hacia las columnas nuevas."""
    if src_cell.has_style:
        dst_cell.font = copy(src_cell.font)
        dst_cell.fill = copy(src_cell.fill)
        dst_cell.border = copy(src_cell.border)
        dst_cell.alignment = copy(src_cell.alignment)
        dst_cell.number_format = src_cell.number_format


def build_colab_excel_bytes(
    rows: list[dict],
    template_path: str | os.PathLike | None = None,
) -> bytes:
    """Rellena la plantilla oficial de Excel en memoria y devuelve los bytes del .xlsx."""
    tpl = Path(template_path) if template_path else DEFAULT_TEMPLATE_PATH
    if not tpl.exists():
        raise FileNotFoundError(f"No se encontró la plantilla Excel en: {tpl}")

    wb = openpyxl.load_workbook(tpl)
    ws = wb["Datos_6000"]

    # 1. Añadimos encabezados de auditoría en Q..U sin alterar las columnas A..P de Colab
    ref_header_cell = ws.cell(1, 16)
    for offset, title in enumerate(EXTRA_AUDIT_HEADERS):
        col_idx = 17 + offset
        cell = ws.cell(1, col_idx)
        cell.value = title
        _copy_cell_style(ref_header_cell, cell)

    # 2. Limpiamos filas de ejemplo que pudiera traer la plantilla base
    max_existing = max(ws.max_row, 6001)
    for row_idx in range(2, max_existing + 1):
        for col_idx in range(1, 22):
            ws.cell(row_idx, col_idx).value = None

    # 3. Volcamos todas las evaluaciones reales
    detected_models: list[str] = []
    j1_models: set[str] = set()
    j2_models: set[str] = set()
    tb_models: set[str] = set()

    out_row = 2
    for row in rows:
        ia_name = normalize_ai_model(row.get("provider", ""))
        if ia_name not in detected_models:
            detected_models.append(ia_name)

        qid = str(row.get("id", "")).strip()
        career = normalize_career(row.get("engineering", ""), qid)
        specialty = str(row.get("specialty", "")).strip()
        raw_type = str(row.get("question_type", "")).strip()
        norm_type = normalize_question_type(raw_type)

        e1 = _to_int_score(row.get("judge1_score"))
        e2 = _to_int_score(row.get("judge2_score"))
        consensus = _to_int_score(row.get("final_score"))
        if consensus is None and e1 is not None and e2 is not None:
            consensus = int(round((e1 + e2) / 2))

        aluc1 = _to_binary(row.get("halluc_e1"), str(row.get("judge1_level", "")))
        aluc2 = _to_binary(row.get("halluc_e2"), str(row.get("judge2_level", "")))
        final_aluc = _to_binary(row.get("final_hallucination"), str(row.get("final_level", "")))

        raw_err = row.get("final_error_type", "")
        final_level = str(row.get("final_level") or ("ninguna" if final_aluc == 0 else "grave"))
        error_type = (
            normalize_error_type(raw_err, raw_type, consensus, final_level)
            if consensus is not None
            else ""
        )

        j1_lbl = _clean_judge_label(row.get("judge1_used", ""))
        j2_lbl = _clean_judge_label(row.get("judge2_used", ""))
        tb_lbl = _clean_judge_label(row.get("tiebreaker_used", ""))
        tb_score = _to_int_score(row.get("tiebreaker_score"))
        tb_aluc = _to_binary(row.get("tiebreaker_halluc"), str(row.get("tiebreaker_level", "")))

        if j1_lbl:
            j1_models.add(j1_lbl)
        if j2_lbl:
            j2_models.add(j2_lbl)
        if tb_lbl:
            tb_models.add(tb_lbl)

        ws.cell(out_row, 1).value = f"REG-{out_row - 1:04d}"
        ws.cell(out_row, 2).value = qid
        ws.cell(out_row, 3).value = ia_name
        ws.cell(out_row, 4).value = career
        ws.cell(out_row, 5).value = specialty
        ws.cell(out_row, 6).value = norm_type
        ws.cell(out_row, 7).value = e1
        ws.cell(out_row, 8).value = e2
        ws.cell(out_row, 9).value = consensus
        ws.cell(out_row, 10).value = f"=ABS(G{out_row}-H{out_row})" if (e1 is not None and e2 is not None) else None
        ws.cell(out_row, 11).value = aluc1
        ws.cell(out_row, 12).value = aluc2
        ws.cell(out_row, 13).value = final_aluc
        ws.cell(out_row, 14).value = error_type
        ws.cell(out_row, 15).value = f"=IF(I{out_row}>=4,1,0)" if consensus is not None else None
        ws.cell(out_row, 16).value = f"=IF(I{out_row}=0,1,0)" if consensus is not None else None
        ws.cell(out_row, 17).value = j1_lbl
        ws.cell(out_row, 18).value = j2_lbl
        ws.cell(out_row, 19).value = tb_lbl
        ws.cell(out_row, 20).value = tb_score
        ws.cell(out_row, 21).value = tb_aluc
        out_row += 1

    # 4. Actualizamos los nombres de los 5 modelos en la hoja Resumen_Estadistico
    if "Resumen_Estadistico" in wb.sheetnames and detected_models:
        ws_summary = wb["Resumen_Estadistico"]
        preferred_prefixes = ("Gemini", "OpenAI", "DeepSeek", "Grok", "Meta AI")
        ordered: list[str] = []
        for pref in preferred_prefixes:
            for model in detected_models:
                if model.startswith(pref) and model not in ordered:
                    ordered.append(model)
        for model in detected_models:
            if model not in ordered:
                ordered.append(model)
        while len(ordered) < 5:
            ordered.append(f"IA_{len(ordered) + 1}")
        ordered = ordered[:5]

        for idx, label in enumerate(ordered):
            ws_summary.cell(8 + idx, 1).value = label   # Tabla 1: A8:A12
            ws_summary.cell(16 + idx, 1).value = label  # Tabla 2: A16:A20
            ws_summary.cell(15, 8 + idx).value = label  # Tabla 3: H15:L15

    # 5. Creamos o reemplazamos la hoja Panel_Jueces con el resumen de arbitraje
    if "Panel_Jueces" in wb.sheetnames:
        del wb["Panel_Jueces"]
    ws_panel = wb.create_sheet("Panel_Jueces")
    ws_panel.append(["Rol en Datos_6000", "Columna(s) en Datos_6000", "Modelo y versión", "Observación"])
    ws_panel.append([
        "Evaluador 1 (Juez Primario)",
        "Evaluador_1, Aluc_E1, Juez_1_Modelo",
        ", ".join(sorted(j1_models)) or "mistral:mistral-small-latest",
        "Veredicto independiente para fiabilidad inter-evaluador (QWK, Bowker, PABAK, AC1).",
    ])
    ws_panel.append([
        "Evaluador 2 (Juez Primario)",
        "Evaluador_2, Aluc_E2, Juez_2_Modelo",
        ", ".join(sorted(j2_models)) or "qwen:qwen3.7-plus",
        "Veredicto independiente para fiabilidad inter-evaluador (QWK, Bowker, PABAK, AC1).",
    ])
    ws_panel.append([
        "Juez Desempatador (Árbitro)",
        "Desempatador_Modelo, Desempatador_Puntaje, Desempatador_Aluc -> Puntaje_Consenso",
        ", ".join(sorted(tb_models)) or "claude:claude-sonnet-5-6 (solo si hay desacuerdo)",
        "Se activa cuando |E1-E2| >= 2 o discrepan en alucinación; define Puntaje_Consenso (mediana) y Alucinacion (mayoría).",
    ])
    ws_panel.append([])
    ws_panel.append(["Total evaluaciones", "=COUNTA(Datos_6000!A2:A6001)", "", ""])
    ws_panel.append(["Evaluaciones con desempate activado", "=COUNT(Datos_6000!T2:T6001)", "", ""])
    ws_panel.append(["Tasa de desempate (%)", "=IF(B6>0, B7/B6, 0)", "", ""])

    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()
