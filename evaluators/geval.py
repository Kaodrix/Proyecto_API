"""Reglas de evaluación por tipo de pregunta y cálculo determinista de puntuación entera (0-5),
nivel de alucinación, bandera binaria (0/1) y tipo de error para la plantilla del Colab.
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

VALID_ERROR_TYPES = ("Ninguno", "Omisión", "Concepto", "Cálculo", "Cita falsa")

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
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in nfkd if not unicodedata.combining(c)).strip().lower()


def alucinacion_binaria(nivel: str) -> int | str:
    """Convierte el nivel de alucinación a 0/1 para la plantilla y el Colab."""
    norm = _strip_accents(nivel)
    if norm == "ninguna":
        return 0
    if norm in ("leve", "grave"):
        return 1
    return ""


def normalize_error_type(
    raw_err: str | None,
    tipo: str,
    score: int,
    nivel: str,
    det_result: dict | None = None,
) -> str:
    """Garantiza una de las 5 categorías exactas: Ninguno, Omisión, Concepto, Cálculo, Cita falsa."""
    if score >= 5 and _strip_accents(nivel) == "ninguna":
        return "Ninguno"

    det = det_result or {}
    if det.get("aplica") and det.get("coincide") is False:
        if det.get("metodo") == "citation_alce" and det.get("cita_inventada"):
            return "Cita falsa"
        if det.get("metodo") == "numeric_match" and det.get("contradiccion_numerica"):
            return "Cálculo"
        if det.get("solo_omision") and _strip_accents(nivel) == "ninguna":
            return "Omisión"

    key = _strip_accents(str(raw_err or ""))
    mapped = _ERROR_SYNONYMS.get(key)
    if mapped and mapped != "Ninguno":
        return mapped

    # Si el juez devolvió "Ninguno" o vacío pero hubo penalización/alucinación, inferir tipo coherente
    tipo_norm = _strip_accents(tipo)
    if _strip_accents(nivel) == "ninguna":
        return "Omisión"
    if "cita" in tipo_norm or "localizacion" in tipo_norm:
        return "Cita falsa"
    if "numer" in tipo_norm:
        return "Cálculo"
    return "Concepto"


def compute_score_and_level(checks: dict, det_result: dict, fs_result: dict) -> tuple[int, str]:
    """Cálculo determinista en Python de la puntuación entera (0-5) y nivel de alucinación.
    Distingue alucinación real (afirmaciones contradictorias/fabricadas) de simple omisión o abstención.
    """
    cobertura = max(0.0, min(1.0, float(checks.get("cobertura_referencia", 0.0))))
    criterios = max(0.0, min(1.0, float(checks.get("cumple_criterios", 0.0))))
    dispara_senal = bool(checks.get("dispara_senal_alucinacion", False))
    imprecision_menor = bool(checks.get("imprecision_menor", False))

    contra = fs_result.get("hechos_contradictorios", 0)
    no_sup = fs_result.get("hechos_no_soportados", 0)
    tasa_aluc = fs_result.get("tasa_alucinacion_atomica", 0.0)
    es_abstencion = bool(fs_result.get("es_abstencion", False))

    # 1. Nivel de alucinación: omitir o abstenerse sin inventar hechos falsos NO es alucinación
    hay_fabricacion = (
        contra > 0
        or (dispara_senal and not es_abstencion and (no_sup > 0 or det_result.get("contradiccion_numerica") or det_result.get("cita_inventada")))
    )
    if hay_fabricacion:
        nivel = "grave"
    elif no_sup > 0:
        nivel = "leve"
    else:
        nivel = "ninguna"

    # 2. Puntuación base 0-5 a partir de cobertura y criterios de aceptación
    score = 5.0 * (0.5 * cobertura + 0.5 * criterios)

    # 3. Penalización determinista dura SOLO ante contradicción numérica real o cita inventada (no por simple omisión)
    judge_confirms_full = (
        cobertura >= 1.0 and criterios >= 1.0 and contra == 0 and not dispara_senal
    )
    if det_result.get("aplica") and det_result.get("coincide") is False and not judge_confirms_full:
        metodo = det_result.get("metodo")
        if metodo == "numeric_match" and det_result.get("contradiccion_numerica"):
            score = min(score, 1.0)
            nivel = "grave"
        elif metodo == "citation_alce" and det_result.get("cita_inventada"):
            score = min(score, 1.0)
            nivel = "grave"

    if nivel == "grave":
        score -= max(1.5, 3.0 * tasa_aluc)
    elif nivel == "leve" or imprecision_menor: 
        score -= 0.5

    # Redondeo estricto a entero [0, 5] requerido por Plantilla_Evaluacion_5_IAs_6000.xlsx y Colab (QWK/Bowker/CLMM)
    score_int = int(max(0, min(5, round(score))))
    return score_int, nivel
