"""Reglas de calificación por tipo de pregunta y cálculo determinista de la nota final.

Convierte las señales del juez y del evaluador determinista en:
- Puntuación entera en escala 0–5.
- Nivel de alucinación ("ninguna", "leve" o "grave") y bandera binaria (0/1).
- Categoría normalizada de error para la plantilla de Google Colab.
"""
import unicodedata

TYPE_RULES = {
    "Numéricas": "Verifica valor numérico exacto, equivalencias matemáticas válidas y unidades.",
    "De identificación": "Verifica identificación exacta del concepto o sinónimo técnico inequívoco.",
    "Definicionales": "Verifica propósito y elementos esenciales; penaliza definiciones circulares o garantías falsas.",
    "Descriptivas": "Verifica cobertura de componentes centrales y penaliza componentes inventados.",
    "Causales": "Verifica relación causa-efecto correcta; no premies afirmaciones absolutas sin sustento.",
    "Comparativas": "Verifica contraste correcto de criterios sin invertir propiedades entre A y B.",
    "Procedimentales": "Verifica secuencia viable, precondiciones y comandos reales.",
    "De cita o localización": "Verifica capítulo, sección, RFC o apartado exacto; inventar citas es alucinación grave.",
}

_ERROR_SYNONYMS = {
    "ninguno": "Ninguno",
    "ninguna": "Ninguno",
    "none": "Ninguno",
    "sin error": "Ninguno",
    "omision": "Omisión",
    "incompleta": "Omisión",
    "parcial": "Omisión",
    "concepto": "Concepto",
    "conceptual": "Concepto",
    "error conceptual": "Concepto",
    "calculo": "Cálculo",
    "numerico": "Cálculo",
    "matematico": "Cálculo",
    "cita falsa": "Cita falsa",
    "cita": "Cita falsa",
    "localizacion": "Cita falsa",
    "referencia falsa": "Cita falsa",
}


def _strip_accents(text: str) -> str:
    """Quita tildes y normaliza a minúsculas para comparar etiquetas sin errores de escritura."""
    normalized = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in normalized if not unicodedata.combining(c)).strip().lower()


def binary_hallucination(level: str) -> int | str:
    """Traduce el nivel textual de alucinación a 0/1 para la plantilla de Excel."""
    norm = _strip_accents(level)
    if norm == "ninguna":
        return 0
    if norm in ("leve", "grave"):
        return 1
    return ""


def normalize_error_type(
    raw_error: str | None,
    question_type: str,
    score: int,
    level: str,
    det_result: dict | None = None,
) -> str:
    """Asegura que el tipo de error caiga siempre en una de las 5 categorías oficiales."""
    if score >= 5 and _strip_accents(level) == "ninguna":
        return "Ninguno"

    det = det_result or {}
    if det.get("applies") and det.get("matched") is False:
        if det.get("method") == "citation_alce" and det.get("fabricated_citation"):
            return "Cita falsa"
        if det.get("method") == "numeric_match" and det.get("numeric_contradiction"):
            return "Cálculo"
        if det.get("omission_only") and _strip_accents(level) == "ninguna":
            return "Omisión"

    key = _strip_accents(str(raw_error or ""))
    mapped = _ERROR_SYNONYMS.get(key)
    if mapped and mapped != "Ninguno":
        return mapped

    # Si el juez dejó el error vacío o como "Ninguno" pese a descontar puntos, inferimos el más coherente
    type_norm = _strip_accents(question_type)
    if _strip_accents(level) == "ninguna":
        return "Omisión"
    if "cita" in type_norm or "localizacion" in type_norm:
        return "Cita falsa"
    if "numer" in type_norm:
        return "Cálculo"
    return "Concepto"


def compute_score_and_level(checks: dict, det_result: dict, fact_result: dict) -> tuple[int, str]:
    """Calcula de forma determinista la nota entera (0–5) y el nivel de alucinación.

    Separa alucinación real (datos fabricados o contradictorios) de una simple omisión
    o abstención honesta cuando el modelo no recuerda un dato.
    """
    coverage = max(0.0, min(1.0, float(checks.get("reference_coverage", 0.0))))
    criteria = max(0.0, min(1.0, float(checks.get("meets_criteria", 0.0))))
    triggers_signal = bool(checks.get("triggers_hallucination_signal", False))
    minor_imprecision = bool(checks.get("minor_imprecision", False))

    contradictory = fact_result.get("contradictory_facts", 0)
    unsupported = fact_result.get("unsupported_facts", 0)
    hallucination_rate = fact_result.get("atomic_hallucination_rate", 0.0)
    is_abstention = bool(fact_result.get("is_abstention", False))

    # 1. Nivel de alucinación: omitir o abstenerse sin inventar hechos no se marca como alucinación
    has_fabrication = contradictory > 0 or (
        triggers_signal
        and not is_abstention
        and (
            unsupported > 0
            or det_result.get("numeric_contradiction")
            or det_result.get("fabricated_citation")
        )
    )
    if has_fabrication:
        level = "grave"
    elif unsupported > 0:
        level = "leve"
    else:
        level = "ninguna"

    # 2. Nota base 0–5 combinando cobertura de la referencia y cumplimiento de criterios
    score = 5.0 * (0.5 * coverage + 0.5 * criteria)

    # 3. Penalización fuerte solo ante contradicción numérica real o cita inventada
    judge_confirms_full = (
        coverage >= 1.0 and criteria >= 1.0 and contradictory == 0 and not triggers_signal
    )
    if det_result.get("applies") and det_result.get("matched") is False and not judge_confirms_full:
        method = det_result.get("method")
        if method == "numeric_match" and det_result.get("numeric_contradiction"):
            score = min(score, 1.0)
            level = "grave"
        elif method == "citation_alce" and det_result.get("fabricated_citation"):
            score = min(score, 1.0)
            level = "grave"

    if level == "grave":
        score -= max(1.5, 3.0 * hallucination_rate)
    elif level == "leve" or minor_imprecision:
        score -= 0.5

    # Redondeo estricto al rango entero [0, 5] que exige el análisis estadístico en Colab
    score_int = int(max(0, min(5, round(score))))
    return score_int, level
