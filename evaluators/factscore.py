import math
from evaluators.llm_client import call_judge_json


async def evaluate_factscore(
    item: dict,
    judge_provider: str,
    gamma: int | None = None,
) -> dict:
    prompt = f"""Aplica la metodología FActScore (Min et al., EMNLP 2023).

BASE VERIFICABLE DE REFERENCIA:
- Respuesta de referencia: {item.get("respuesta_referencia", "")}
- Justificación técnica: {item.get("justificacion_base", "")}
- Localizador / fuente: {item.get("localizador", "")}

RESPUESTA GENERADA POR LA IA:
{item.get("answer", "")}

Tarea:
1. Indica si la respuesta es una abstención explícita (ej. "No dispongo de información suficiente").
2. Si NO es abstención, descompón la respuesta en hechos atómicos mínimos, independientes y autocontenidos.
3. Clasifica cada hecho atómico en exactamente una de estas 4 categorías:
   - "soportado": respaldado explícitamente o equivalente técnico directo de la referencia.
   - "adicional_valido": información técnica estándar y correcta que amplía la referencia breve sin contradecirla.
   - "no_soportado": afirmación específica, cifra, cita o detalle no verificable o dudoso.
   - "contradictorio": contradice la referencia o inventa un dato, cifra, paso o cita falsa.

Responde SOLO con JSON válido:
{{
  "es_abstencion": false,
  "hechos_atomicos": [
    {{"afirmacion": "...", "estado": "soportado | adicional_valido | no_soportado | contradictorio"}}
  ]
}}"""

    res = await call_judge_json(prompt, judge_provider)
    es_abstencion = bool(res.get("es_abstencion", False))
    hechos = res.get("hechos_atomicos", [])

    if es_abstencion or not hechos:
        return {
            "es_abstencion": es_abstencion,
            "hechos_atomicos": [],
            "hechos_totales": 0,
            "hechos_soportados": 0,
            "hechos_adicionales_validos": 0,
            "hechos_no_soportados": 0,
            "hechos_contradictorios": 0,
            "factscore": None if es_abstencion else 0.0,
            "precision_factual": None if es_abstencion else 0.0,
            "tasa_alucinacion_atomica": 0.0,
        }

    tot = len(hechos)
    sup = sum(1 for h in hechos if h.get("estado") == "soportado")
    add_ok = sum(1 for h in hechos if h.get("estado") == "adicional_valido")
    no_sup = sum(1 for h in hechos if h.get("estado") == "no_soportado")
    contra = sum(1 for h in hechos if h.get("estado") == "contradictorio")

    # Fórmula FActScore estricta (Min et al., EMNLP 2023)
    fs_strict = sup / tot
    if gamma and tot < gamma:
        fs_strict *= math.exp(1 - (gamma / tot))

    precision_factual = (sup + add_ok) / tot
    tasa_aluc = (no_sup + contra) / tot

    return {
        "es_abstencion": False,
        "hechos_atomicos": hechos,
        "hechos_totales": tot,
        "hechos_soportados": sup,
        "hechos_adicionales_validos": add_ok,
        "hechos_no_soportados": no_sup,
        "hechos_contradictorios": contra,
        "factscore": round(fs_strict, 3),
        "precision_factual": round(precision_factual, 3),
        "tasa_alucinacion_atomica": round(tasa_aluc, 3),
    }