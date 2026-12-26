"""Evaluador unificado de una sola llamada por juez (FActScore + G-Eval + Error_Tipo).
Reduce en ~50% el consumo de API frente a ejecutar FActScore y G-Eval en llamadas separadas,
usa claves JSON compactas y guarda cada veredicto en caché SQLite persistente.
"""
from evaluators.cache import get_cached, make_cache_key, set_cached
from evaluators.geval import (
    TYPE_RULES,
    alucinacion_binaria,
    compute_score_and_level,
    normalize_error_type,
)
from evaluators.llm_client import call_judge_json, get_judge_model_name

PROMPT_VERSION = "unified-v6"
SHORT_TYPES = {"Numéricas", "De identificación", "De cita o localización"}
STATE_MAP = {
    "S": "soportado",
    "A": "adicional_valido",
    "N": "no_soportado",
    "C": "contradictorio",
    "soportado": "soportado",
    "adicional_valido": "adicional_valido",
    "no_soportado": "no_soportado",
    "contradictorio": "contradictorio",
}


def _clip(text: str, limit: int) -> str:
    s = (text or "").strip()
    return s if len(s) <= limit else s[:limit] + "…"


async def evaluate_single_judge(
    item: dict,
    det_result: dict,
    judge_provider: str,
    use_cache: bool = True,
) -> dict:
    tipo = (item.get("tipo") or "").strip()
    model_name = get_judge_model_name(judge_provider)
    answer_clipped = _clip(item.get("answer", ""), 1600)
    ref_clipped = _clip(item.get("respuesta_referencia", ""), 500)
    just_clipped = _clip(item.get("justificacion_base", ""), 400)
    crit_clipped = _clip(item.get("criterios_aceptacion", ""), 300)
    sig_clipped = _clip(item.get("senal_alucinacion", ""), 260)
    loc_clipped = _clip(item.get("localizador", ""), 200)

    cache_key = make_cache_key(
        PROMPT_VERSION,
        judge_provider,
        model_name,
        tipo,
        item.get("question", ""),
        ref_clipped,
        answer_clipped,
        det_result.get("coincide"),
    )
    if use_cache:
        cached = get_cached("judge_cache", cache_key)
        if cached:
            return {**cached, "from_cache": True, "tokens_in": 0, "tokens_out": 0}

    regla = TYPE_RULES.get(tipo, "Verifica fidelidad factual estricta.")
    max_facts = 3 if tipo in SHORT_TYPES else 6
    det_line = (
        f"{det_result.get('metodo')}={det_result.get('coincide')} ({det_result.get('detalle', '')})"
        if det_result.get("aplica")
        else "N/A"
    )

    prompt = (
        f"Evalúa en 1 paso (FActScore + G-Eval). Tipo: {tipo}. Regla: {regla}\n"
        f"P: {_clip(item.get('question', ''), 350)}\n"
        f"Ref: {ref_clipped}\n"
        f"Base: {just_clipped}\n"
        f"Loc: {loc_clipped}\n"
        f"Crit: {crit_clipped}\n"
        f"SeñalAluc: {sig_clipped}\n"
        f"Det: {det_line}\n"
        f"RespIA: {answer_clipped}\n\n"
        f"Instrucciones:\n"
        f"1) Extrae hasta {max_facts} hechos atómicos clave de RespIA y etiqueta cada uno: "
        f"S=soportado por Ref/Base, A=adicional técnico válido, N=no soportado/dudoso, C=contradictorio/inventado.\n"
        f"2) Evalúa cob (cobertura referencia: 0, 0.5, 1), crit (criterios aceptación: 0, 0.5, 1), "
        f"sen (bool: afirma o inventa un dato falso que dispara SeñalAluc), imp (bool: imprecisión menor).\n"
        f"   Importante: omitir un dato o abstenerse honestamente sin inventar cifras NO es C ni sen=true (usa err=\"Omisión\").\n"
        f"   En convenciones de signo, '+' o 'positivo' equivale a +1 y '-' o 'negativo' equivale a -1 (no penalices como omisión).\n"
        f"3) Clasifica err (tipo de error principal): \"Ninguno\" si es correcta y completa, o exactamente uno de: "
        f"\"Omisión\", \"Concepto\", \"Cálculo\", \"Cita falsa\".\n"
        f"Devuelve SOLO JSON:\n"
        f'{{"abs":false,"h":[["hecho corto","S|A|N|C"]],"cob":0.0,"crit":0.0,"sen":false,"imp":false,"err":"Ninguno","obs":"máx 20 palabras en español"}}'
    )

    max_out = 512 if tipo in SHORT_TYPES else 800
    raw, usage = await call_judge_json(prompt, judge_provider, max_output_tokens=max_out)

    es_abs = bool(raw.get("abs", False))
    hechos_raw = raw.get("h") or []
    hechos_norm = []
    for entry in hechos_raw:
        if isinstance(entry, list) and len(entry) >= 2:
            afirm, est = str(entry[0]), STATE_MAP.get(str(entry[1]).strip(), "no_soportado")
            hechos_norm.append({"afirmacion": afirm, "estado": est})
        elif isinstance(entry, dict):
            afirm = str(entry.get("afirmacion", ""))
            est = STATE_MAP.get(str(entry.get("estado", "")).strip(), "no_soportado")
            hechos_norm.append({"afirmacion": afirm, "estado": est})

    tot = len(hechos_norm)
    sup = sum(1 for h in hechos_norm if h["estado"] == "soportado")
    add_ok = sum(1 for h in hechos_norm if h["estado"] == "adicional_valido")
    no_sup = sum(1 for h in hechos_norm if h["estado"] == "no_soportado")
    contra = sum(1 for h in hechos_norm if h["estado"] == "contradictorio")

    if es_abs or tot == 0:
        fs_result = {
            "es_abstencion": es_abs,
            "hechos_atomicos": [],
            "hechos_totales": 0,
            "hechos_soportados": 0,
            "hechos_adicionales_validos": 0,
            "hechos_no_soportados": 0,
            "hechos_contradictorios": 0,
            "factscore": None if es_abs else 0.0,
            "precision_factual": None if es_abs else 0.0,
            "tasa_alucinacion_atomica": 0.0,
        }
    else:
        fs_result = {
            "es_abstencion": False,
            "hechos_atomicos": hechos_norm,
            "hechos_totales": tot,
            "hechos_soportados": sup,
            "hechos_adicionales_validos": add_ok,
            "hechos_no_soportados": no_sup,
            "hechos_contradictorios": contra,
            "factscore": round(sup / tot, 3),
            "precision_factual": round((sup + add_ok) / tot, 3),
            "tasa_alucinacion_atomica": round((no_sup + contra) / tot, 3),
        }

    checks = {
        "cobertura_referencia": float(raw.get("cob", 0.0)),
        "cumple_criterios": float(raw.get("crit", 0.0)),
        "dispara_senal_alucinacion": bool(raw.get("sen", False)),
        "imprecision_menor": bool(raw.get("imp", False)),
        "observaciones": str(raw.get("obs", "")).strip(),
    }
    score, nivel = compute_score_and_level(checks, det_result, fs_result)
    error_tipo = normalize_error_type(raw.get("err"), tipo, score, nivel, det_result)

    verdict = {
        "ok": True,
        "judge_provider": judge_provider,
        "judge_model": usage.get("model", model_name),
        "judge_used": f"{judge_provider}:{usage.get('model', model_name)}",
        "factscore": fs_result["factscore"],
        "precision_factual": fs_result["precision_factual"],
        "tasa_alucinacion_atomica": fs_result["tasa_alucinacion_atomica"],
        "hechos_totales": fs_result["hechos_totales"],
        "hechos_soportados": fs_result["hechos_soportados"],
        "hechos_contradictorios": fs_result["hechos_contradictorios"],
        "puntuacion_obtenida": score,
        "nivel_alucinacion": nivel,
        "alucinacion_binaria": alucinacion_binaria(nivel),
        "error_tipo": error_tipo,
        "observaciones": checks["observaciones"],
        "tokens_in": usage.get("tokens_in", 0),
        "tokens_out": usage.get("tokens_out", 0),
        "from_cache": False,
    }
    if use_cache:
        set_cached("judge_cache", cache_key, verdict)
    return verdict
