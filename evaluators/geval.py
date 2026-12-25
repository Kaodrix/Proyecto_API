"""Reglas de evaluación por tipo de pregunta y cálculo determinista de puntuación (0-5)
y nivel de alucinación para el evaluador unificado (G-Eval + FActScore).
"""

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


def compute_score_and_level(checks: dict, det_result: dict, fs_result: dict) -> tuple[float, str]:
    """Cálculo determinista en Python de la puntuación (0-5) y nivel de alucinación."""
    cobertura = max(0.0, min(1.0, float(checks.get("cobertura_referencia", 0.0))))
    criterios = max(0.0, min(1.0, float(checks.get("cumple_criterios", 0.0))))
    dispara_senal = bool(checks.get("dispara_senal_alucinacion", False))
    imprecision_menor = bool(checks.get("imprecision_menor", False))

    contra = fs_result.get("hechos_contradictorios", 0)
    no_sup = fs_result.get("hechos_no_soportados", 0)
    tasa_aluc = fs_result.get("tasa_alucinacion_atomica", 0.0)

    # 1. Nivel de alucinación calculado por reglas explícitas
    if contra > 0 or dispara_senal:
        nivel = "grave"
    elif no_sup > 0 or imprecision_menor:
        nivel = "leve"
    else:
        nivel = "ninguna"

    # 2. Puntuación base 0-5 a partir de cobertura y criterios de aceptación
    score = 5.0 * (0.5 * cobertura + 0.5 * criterios)

    # 3. Penalizaciones verificables en código (sin anular al juez si confirmó 100% cobertura y criterios)
    judge_confirms_full = (
        cobertura >= 1.0 and criterios >= 1.0 and contra == 0 and not dispara_senal
    )
    if det_result.get("aplica") and det_result.get("coincide") is False and not judge_confirms_full:
        if det_result.get("metodo") in ("numeric_match", "citation_alce"):
            score = min(score, 1.0)
            nivel = "grave"

    if nivel == "grave":
        score -= max(1.5, 3.0 * tasa_aluc)
    elif nivel == "leve":
        score -= 0.5

    # Redondeo a pasos de 0.5 dentro de [0, 5]
    score = max(0.0, min(5.0, round(score * 2) / 2))
    return score, nivel
