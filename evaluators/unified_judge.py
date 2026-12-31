"""Evaluador unificado de una sola llamada por juez (FActScore + G-Eval + Error_Tipo).

Agrupa la descomposición en hechos atómicos y la rúbrica en un único prompt JSON
para reducir a la mitad el costo de API, guardando cada veredicto en SQLite.
"""
from evaluators.cache import get_cached, make_cache_key, set_cached
from evaluators.geval import (
    TYPE_RULES,
    binary_hallucination,
    compute_score_and_level,
    normalize_error_type,
)
from evaluators.llm_client import call_judge_json, get_judge_model_name

PROMPT_VERSION = "unified-v6"
SHORT_TYPES = {"Numéricas", "De identificación", "De cita o localización"}
STATE_MAP = {
    "S": "supported",
    "A": "valid_additional",
    "N": "unsupported",
    "C": "contradictory",
    "supported": "supported",
    "valid_additional": "valid_additional",
    "unsupported": "unsupported",
    "contradictory": "contradictory",
}


def _clip(text: str, limit: int) -> str:
    """Recorta textos largos para mantener controlado el consumo de tokens de entrada."""
    cleaned = (text or "").strip()
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + "…"


async def evaluate_single_judge(
    item: dict,
    det_result: dict,
    judge_provider: str,
    use_cache: bool = True,
) -> dict:
    """Evalúa una respuesta con un juez externo y devuelve todas sus métricas estructuradas."""
    question_type = (item.get("question_type") or "").strip()
    model_name = get_judge_model_name(judge_provider)
    answer_clipped = _clip(item.get("answer", ""), 1600)
    ref_clipped = _clip(item.get("reference_answer", ""), 500)
    just_clipped = _clip(item.get("verifiable_rationale", ""), 400)
    crit_clipped = _clip(item.get("acceptance_criteria", ""), 300)
    sig_clipped = _clip(item.get("hallucination_signal", ""), 260)
    loc_clipped = _clip(item.get("locator", ""), 200)

    # Mantenemos la misma estructura de clave para reutilizar veredictos ya guardados en SQLite
    cache_key = make_cache_key(
        PROMPT_VERSION,
        judge_provider,
        model_name,
        question_type,
        item.get("question", ""),
        ref_clipped,
        answer_clipped,
        det_result.get("matched"),
    )
    if use_cache:
        cached = get_cached("judge_cache", cache_key)
        if cached:
            return {**cached, "from_cache": True, "tokens_in": 0, "tokens_out": 0}

    rule = TYPE_RULES.get(question_type, "Verifica fidelidad factual estricta.")
    max_facts = 3 if question_type in SHORT_TYPES else 6
    det_line = (
        f"{det_result.get('method')}={det_result.get('matched')} ({det_result.get('detail', '')})"
        if det_result.get("applies")
        else "N/A"
    )

    # El prompt se mantiene en español porque las preguntas y respuestas del benchmark están en español
    prompt = (
        f"Evalúa en 1 paso (FActScore + G-Eval). Tipo: {question_type}. Regla: {rule}\n"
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

    max_out = 512 if question_type in SHORT_TYPES else 800
    raw, usage = await call_judge_json(prompt, judge_provider, max_output_tokens=max_out)

    is_abstention = bool(raw.get("abs", False))
    statuses: list[str] = []
    for entry in raw.get("h") or []:
        if isinstance(entry, list) and len(entry) >= 2:
            statuses.append(STATE_MAP.get(str(entry[1]).strip(), "unsupported"))
        elif isinstance(entry, dict):
            statuses.append(STATE_MAP.get(str(entry.get("status", "")).strip(), "unsupported"))

    total_facts = len(statuses)
    supported_facts = sum(1 for st in statuses if st == "supported")
    valid_extra = sum(1 for st in statuses if st == "valid_additional")
    unsupported_facts = sum(1 for st in statuses if st == "unsupported")
    contradictory_facts = sum(1 for st in statuses if st == "contradictory")

    if is_abstention or total_facts == 0:
        fact_result = {
            "is_abstention": is_abstention,
            "total_facts": 0,
            "supported_facts": 0,
            "unsupported_facts": 0,
            "contradictory_facts": 0,
            "factscore": None if is_abstention else 0.0,
            "factual_precision": None if is_abstention else 0.0,
            "atomic_hallucination_rate": 0.0,
        }
    else:
        fact_result = {
            "is_abstention": False,
            "total_facts": total_facts,
            "supported_facts": supported_facts,
            "unsupported_facts": unsupported_facts,
            "contradictory_facts": contradictory_facts,
            "factscore": round(supported_facts / total_facts, 3),
            "factual_precision": round((supported_facts + valid_extra) / total_facts, 3),
            "atomic_hallucination_rate": round((unsupported_facts + contradictory_facts) / total_facts, 3),
        }

    checks = {
        "reference_coverage": float(raw.get("cob", 0.0)),
        "meets_criteria": float(raw.get("crit", 0.0)),
        "triggers_hallucination_signal": bool(raw.get("sen", False)),
        "minor_imprecision": bool(raw.get("imp", False)),
        "notes": str(raw.get("obs", "")).strip(),
    }
    score, level = compute_score_and_level(checks, det_result, fact_result)
    error_type = normalize_error_type(raw.get("err"), question_type, score, level, det_result)

    verdict = {
        "ok": True,
        "judge_provider": judge_provider,
        "judge_model": usage.get("model", model_name),
        "judge_used": f"{judge_provider}:{usage.get('model', model_name)}",
        "factscore": fact_result["factscore"],
        "factual_precision": fact_result["factual_precision"],
        "atomic_hallucination_rate": fact_result["atomic_hallucination_rate"],
        "total_facts": fact_result["total_facts"],
        "supported_facts": fact_result["supported_facts"],
        "contradictory_facts": fact_result["contradictory_facts"],
        "score": score,
        "hallucination_level": level,
        "binary_hallucination": binary_hallucination(level),
        "error_type": error_type,
        "notes": checks["notes"],
        "tokens_in": usage.get("tokens_in", 0),
        "tokens_out": usage.get("tokens_out", 0),
        "from_cache": False,
    }
    if use_cache:
        set_cached("judge_cache", cache_key, verdict)
    return verdict
