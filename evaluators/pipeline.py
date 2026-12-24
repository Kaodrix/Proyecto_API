"""Orquestador científico de evaluación de alucinaciones con 2 jueces independientes.
Combina:
1) Verificación determinista (Numéricas, Citas ALCE, Identificación) — $0 API
2) Consistencia factual NLI local estilo AlignScore (Zha et al., ACL 2023) — $0 API
3) Evaluación paralela por 2 jueces distintos (PoLL, Verga et al., 2024) en 1 sola llamada
   unificada (FActScore + G-Eval) por juez + caché SQLite para minimizar facturación.
"""
import asyncio

from collections import Counter
from statistics import median
from evaluators.deterministic import evaluate_deterministic
from evaluators.llm_client import resolve_two_judges
from evaluators.nli_local import evaluate_nli_local_async
from evaluators.unified_judge import evaluate_single_judge


# Limita inferencia NLI simultánea en CPU para evitar cuello de botella
_NLI_SEMAPHORE = asyncio.Semaphore(2)


def _empty_judge_verdict(judge_label: str, nivel: str, obs: str, ok: bool = False) -> dict:
    return {
        "ok": ok,
        "judge_provider": judge_label,
        "judge_model": "",
        "judge_used": judge_label,
        "factscore": None,
        "precision_factual": None,
        "tasa_alucinacion_atomica": None,
        "hechos_totales": 0,
        "hechos_soportados": 0,
        "hechos_contradictorios": 0,
        "puntuacion_obtenida": "",
        "nivel_alucinacion": nivel,
        "observaciones": obs,
        "tokens_in": 0,
        "tokens_out": 0,
        "from_cache": False,
    }


def _fast_path_verdict(judge_label: str, det_result: dict, nli_res: dict) -> dict:
    return {
        "ok": True,
        "judge_provider": judge_label,
        "judge_model": "det+nli-local",
        "judge_used": f"{judge_label} (ahorro local)",
        "factscore": 1.0,
        "precision_factual": 1.0,
        "tasa_alucinacion_atomica": 0.0,
        "hechos_totales": 1,
        "hechos_soportados": 1,
        "hechos_contradictorios": 0,
        "puntuacion_obtenida": 5.0,
        "nivel_alucinacion": "ninguna",
        "observaciones": f"Validado localmente sin gastar API ({det_result.get('metodo')}=OK, NLI={nli_res.get('nli_align_score')}).",
        "tokens_in": 0,
        "tokens_out": 0,
        "from_cache": True,
    }


async def run_evaluation_pipeline(
    item: dict,
    judge_1: str = "mistral",
    judge_2: str = "qwen",
    tiebreaker_judge="claude",
    use_cache: bool = True,
    economy_fast_path: bool = False,
) -> dict:
    answer = (item.get("answer") or "").strip()
    if not answer or answer.startswith("ERROR:"):
        skipped = _empty_judge_verdict(
            "skipped",
            "sin_respuesta",
            "Fila omitida por error de ejecución de la API (no consume cuota del juez).",
        )
        return {
            "ok": False,
            "deterministic": {"aplica": False, "metodo": "skipped", "coincide": None},
            "nli_align_score": None,
            "nli_contradiction_max": None,
            "nli_contradiction_mean": None,
            "juez_1": skipped,
            "juez_2": skipped,
            "promedio_puntaje": "",
            "diferencia_puntaje": "",
            "acuerdo_alucinacion": None,
            "tokens_in": 0,
            "tokens_out": 0,
            "cache_hits": 0,
        }

    det_result = evaluate_deterministic(item)

    # 1. Evaluación NLI local (corre sin API y se conserva aunque falle algún juez)
    try:
        async with _NLI_SEMAPHORE:
            nli_res = await evaluate_nli_local_async(item)
    except Exception:
        nli_res = {
            "nli_align_score": None,
            "nli_contradiction_max": None,
            "nli_contradiction_mean": None,
        }

    # 2. Resolver 2 jueces distintos
    try:
        j1_key, j2_key = resolve_two_judges(item.get("provider", ""), judge_1, judge_2)
    except ValueError as e:
        err_v = _empty_judge_verdict("config_error", "error", str(e))
        return {
            "ok": False,
            "deterministic": det_result,
            "nli_align_score": nli_res.get("nli_align_score"),
            "nli_contradiction_max": nli_res.get("nli_contradiction_max"),
            "nli_contradiction_mean": nli_res.get("nli_contradiction_mean"),
            "juez_1": err_v,
            "juez_2": err_v,
            "promedio_puntaje": "",
            "diferencia_puntaje": "",
            "acuerdo_alucinacion": None,
            "tokens_in": 0,
            "tokens_out": 0,
            "cache_hits": 0,
        }

    s1 = v1.get("puntuacion_obtenida")
    s2 = v2.get("puntuacion_obtenida")
    hay_puntajes = isinstance(s1, (int, float)) and isinstance(s2, (int, float))
    diferencia = round(abs(s1 - s2), 2) if hay_puntajes else ""
    acuerdo = (
        v1.get("nivel_alucinacion") == v2.get("nivel_alucinacion")
        if v1.get("ok") and v2.get("ok")
        else None
    )

    necesita_desempate = (
        (acuerdo is False)
        or (isinstance(diferencia, (int, float)) and diferencia >= 1.0)
    )

    v3 = None
    if necesita_desempate and tiebreaker_judge:
        v3 = await _safe_judge(tiebreaker_judge)

    # Consenso final: si actuó el desempatador -> mediana de los 3 y voto mayoritario
    if v3 and v3.get("ok") and hay_puntajes and isinstance(v3.get("puntuacion_obtenida"), (int, float)):
        puntaje_final = round(median([s1, s2, v3["puntuacion_obtenida"]]), 2)
        niveles = [v1["nivel_alucinacion"], v2["nivel_alucinacion"], v3["nivel_alucinacion"]]
        conteo = Counter(niveles).most_common(1)[0]
        # Si los 3 niveles son distintos (empate 1-1-1), prevalece el árbitro (Claude)
        nivel_final = conteo[0] if conteo[1] >= 2 else v3["nivel_alucinacion"]
    elif hay_puntajes:
        puntaje_final = round((s1 + s2) / 2, 2)
        nivel_final = v1["nivel_alucinacion"] if acuerdo else v1["nivel_alucinacion"]
    else:
        puntaje_final = ""
        nivel_final = "error"

        # 3. Modo ahorro extremo opcional: si Determinista=OK y NLI local confirma sin contradicción, $0 API
        nli_align = nli_res.get("nli_align_score")
        nli_contra = nli_res.get("nli_contradiction_max")
        if (
            economy_fast_path
            and det_result.get("aplica")
            and det_result.get("coincide") is True
            and nli_align is not None
            and nli_contra is not None
            and nli_align >= 0.85
            and nli_contra <= 0.10
        ):
            v1 = _fast_path_verdict(j1_key, det_result, nli_res)
            v2 = _fast_path_verdict(j2_key, det_result, nli_res)
        else:
            async def _safe_judge(j_key: str) -> dict:
                try:
                    return await evaluate_single_judge(item, det_result, j_key, use_cache=use_cache)
                except Exception as e:
                    return _empty_judge_verdict(j_key, "error", f"Error en juez {j_key}: {e}")

            v1, v2 = await asyncio.gather(_safe_judge(j1_key), _safe_judge(j2_key))

    s1 = v1.get("puntuacion_obtenida")
    s2 = v2.get("puntuacion_obtenida")
    if isinstance(s1, (int, float)) and isinstance(s2, (int, float)):
        promedio = round((s1 + s2) / 2, 2)
        diferencia = round(abs(s1 - s2), 2)
    else:
        promedio = ""
        diferencia = ""

    acuerdo = (
        v1.get("nivel_alucinacion") == v2.get("nivel_alucinacion")
        if v1.get("ok") and v2.get("ok")
        else None
    )

    return {
        "ok": bool(v1.get("ok") or v2.get("ok")),
        "deterministic": det_result,
        "nli_align_score": nli_res.get("nli_align_score"),
        "nli_contradiction_max": nli_res.get("nli_contradiction_max"),
        "nli_contradiction_mean": nli_res.get("nli_contradiction_mean"),
        "juez_1": v1,
        "juez_2": v2,
        "promedio_puntaje": promedio,
        "diferencia_puntaje": diferencia,
        "acuerdo_alucinacion": acuerdo,
        "tokens_in": int(v1.get("tokens_in", 0)) + int(v2.get("tokens_in", 0)),
        "tokens_out": int(v1.get("tokens_out", 0)) + int(v2.get("tokens_out", 0)),
        "cache_hits": int(bool(v1.get("from_cache"))) + int(bool(v2.get("from_cache"))),
    }