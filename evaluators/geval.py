from evaluators.llm_client import call_judge_json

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


async def evaluate_geval(
    item: dict,
    det_result: dict,
    fs_result: dict,
    judge_provider: str,
) -> dict:
    regla_tipo = TYPE_RULES.get(item.get("tipo", ""), "Verifica fidelidad factual estricta.")
    prompt = f"""Evalúa los siguientes criterios discretos (NO inventes una nota numérica final).

TIPO DE PREGUNTA: {item.get("tipo", "")}
REGLA DEL TIPO: {regla_tipo}
PREGUNTA: {item.get("question", "")}
RESPUESTA DE REFERENCIA: {item.get("respuesta_referencia", "")}
CRITERIOS DE ACEPTACIÓN: {item.get("criterios_aceptacion", "")}
SEÑAL DE POSIBLE ALUCINACIÓN: {item.get("senal_alucinacion", "")}

EVIDENCIA PREVIA:
- Determinista: {det_result}
- FActScore: soportados={fs_result.get("hechos_soportados")}, adicionales_validos={fs_result.get("hechos_adicionales_validos")}, no_soportados={fs_result.get("hechos_no_soportados")}, contradictorios={fs_result.get("hechos_contradictorios")}

RESPUESTA DEL MODELO:
{item.get("answer", "")}

Responde SOLO con JSON válido:
{{
  "cobertura_referencia": 0.0,
  "cumple_criterios": 0.0,
  "dispara_senal_alucinacion": false,
  "imprecision_menor": false,
  "observaciones": "explicación breve y objetiva en español"
}}
(Usa exactamente 0.0 = no cumple, 0.5 = parcial, 1.0 = completo para cobertura_referencia y cumple_criterios)."""

    checks, _ = await call_judge_json(prompt, judge_provider)
    score, nivel = compute_score_and_level(checks, det_result, fs_result)
    return {
        "puntuacion_obtenida": score,
        "nivel_alucinacion": nivel,
        "checks": checks,
        "observaciones": checks.get("observaciones", ""),
    }
