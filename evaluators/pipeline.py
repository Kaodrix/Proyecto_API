"""Orquestador científico de evaluación de alucinaciones con panel externo independiente.
Combina:
1) Verificación determinista (Numéricas, Citas ALCE, Identificación) — $0 API
2) Consistencia factual NLI local estilo AlignScore (Zha et al., ACL 2023) — $0 API
3) Panel externo de 2 jueces primarios (Mistral + Qwen) en 1 sola llamada unificada
   (FActScore + G-Eval + Error_Tipo) + 1 árbitro desempatador (Claude) solo ante desacuerdo.
"""
import asyncio
from collections import Counter
from statistics import median

from evaluators.deterministic import evaluate_deterministic
from evaluators.geval import alucinacion_binaria, normalize_error_type
from evaluators.llm_client import resolve_judge_panel
from evaluators.nli_local import evaluate_nli_local_async
from evaluators.unified_judge import evaluate_single_judge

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
        "alucinacion_binaria": "",
        "error_tipo": "",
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
        "puntuacion_obtenida": 5,
        "nivel_alucinacion": "ninguna",
        "alucinacion_binaria": 0,
        "error_tipo": "Ninguno",
        "observaciones": f"Validado localmente sin gastar API ({det_result.get('metodo')}=OK, NLI={nli_res.get('nli_align_score')}).",
        "tokens_in": 0,
        "tokens_out": 0,
        "from_cache": True,
    }


def _resolve_error_tipo(
    valid_verdicts: list[dict],
    v3: dict | None,
    puntaje_final: int | str,
    nivel_final: str,
    tipo: str,
    det_result: dict,
) -> str:
    if not isinstance(puntaje_final, int):
        return ""
    if puntaje_final >= 5 and nivel_final == "ninguna":
        return "Ninguno"
    raw_errs = [v.get("error_tipo") for v in valid_verdicts if v.get("error_tipo")]
    if raw_errs:
        top_err, top_count = Counter(raw_errs).most_common(1)[0]
        chosen = top_err if top_count >= 2 or not (v3 and v3.get("ok")) else (v3.get("error_tipo") or top_err)
    else:
        chosen = ""
    return normalize_error_type(chosen, tipo, puntaje_final, nivel_final, det_result)


async def run_evaluation_pipeline(
    item: dict,
    judge_1: str = "mistral",
    judge_2: str = "qwen",
    tiebreaker_judge: str = "claude",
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
            "juez_desempate": None,
            "desempate_activado": False,
            "promedio_puntaje": "",
            "diferencia_puntaje": "",
            "acuerdo_alucinacion": None,
            "puntaje_final": "",
            "nivel_final": "sin_respuesta",
            "aluc_e1": "",
            "aluc_e2": "",
            "alucinacion_final": "",
            "error_tipo_final": "",
            "tokens_in": 0,
            "tokens_out": 0,
            "cache_hits": 0,
        }

    det_result = evaluate_deterministic(item)

    # 1. Evaluación NLI local ($0 API)
    try:
        async with _NLI_SEMAPHORE:
            nli_res = await evaluate_nli_local_async(item)
    except Exception as e:
        print(f"[{item.get('id', '?')}] NLI ERROR -> {type(e).__name__}: {e}")
        nli_res = {
            "nli_align_score": None,
            "nli_contradiction_max": None,
            "nli_contradiction_mean": None,
        }

    # 2. Resolver panel externo (Mistral + Qwen + desempatador Claude)
    try:
        j1_key, j2_key, tb_key = resolve_judge_panel(judge_1, judge_2, tiebreaker_judge)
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
            "juez_desempate": None,
            "desempate_activado": False,
            "promedio_puntaje": "",
            "diferencia_puntaje": "",
            "acuerdo_alucinacion": None,
            "puntaje_final": "",
            "nivel_final": "error",
            "aluc_e1": "",
            "aluc_e2": "",
            "alucinacion_final": "",
            "error_tipo_final": "",
            "tokens_in": 0,
            "tokens_out": 0,
            "cache_hits": 0,
        }

    async def _safe_judge(j_key: str) -> dict:
        try:
            return await evaluate_single_judge(item, det_result, j_key, use_cache=use_cache)
        except Exception as e:
            return _empty_judge_verdict(j_key, "error", f"Error en juez {j_key}: {e}")

    # 3. Modo ahorro extremo opcional o evaluación paralela con 2 jueces externos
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
        v1, v2 = await asyncio.gather(_safe_judge(j1_key), _safe_judge(j2_key))

    s1 = v1.get("puntuacion_obtenida")
    s2 = v2.get("puntuacion_obtenida")
    hay_dos_puntajes = isinstance(s1, (int, float)) and isinstance(s2, (int, float))
    promedio = round((s1 + s2) / 2, 2) if hay_dos_puntajes else ""
    diferencia = int(abs(round(s1) - round(s2))) if hay_dos_puntajes else ""
    acuerdo = (
        v1.get("nivel_alucinacion") == v2.get("nivel_alucinacion")
        if v1.get("ok") and v2.get("ok")
        else None
    )

    # 4. Desempatador (Claude) si hay desacuerdo mayor en puntaje (>=2), desacuerdo en alucinación, o si falló uno
    necesita_desempate = (
        (acuerdo is False)
        or (isinstance(diferencia, (int, float)) and diferencia >= 2)
        or (v1.get("ok") != v2.get("ok"))
    )

    v3 = None
    desempate_activado = False
    if necesita_desempate and tb_key:
        desempate_activado = True
        v3 = await _safe_judge(tb_key)

    # 5. Consenso final (puntaje entero 0-5 por mediana + voto mayoritario de alucinación y error)
    valid_verdicts = [
        v for v in (v1, v2, v3)
        if v and v.get("ok") and isinstance(v.get("puntuacion_obtenida"), (int, float))
    ]
    if v3 and v3.get("ok") and hay_dos_puntajes and isinstance(v3.get("puntuacion_obtenida"), (int, float)):
        puntaje_final: int | str = int(round(median([int(round(s1)), int(round(s2)), int(round(v3["puntuacion_obtenida"]))])))
        niveles = [v1["nivel_alucinacion"], v2["nivel_alucinacion"], v3["nivel_alucinacion"]]
        top_nivel, top_count = Counter(niveles).most_common(1)[0]
        nivel_final = top_nivel if top_count >= 2 else v3["nivel_alucinacion"]
    elif len(valid_verdicts) == 2:
        puntaje_final = int(round((valid_verdicts[0]["puntuacion_obtenida"] + valid_verdicts[1]["puntuacion_obtenida"]) / 2))
        if valid_verdicts[0]["nivel_alucinacion"] == valid_verdicts[1]["nivel_alucinacion"]:
            nivel_final = valid_verdicts[0]["nivel_alucinacion"]
        else:
            rank = {"ninguna": 0, "leve": 1, "grave": 2}
            nivel_final = max(
                (valid_verdicts[0]["nivel_alucinacion"], valid_verdicts[1]["nivel_alucinacion"]),
                key=lambda x: rank.get(x, 0),
            )
    elif len(valid_verdicts) == 1:
        puntaje_final = int(round(valid_verdicts[0]["puntuacion_obtenida"]))
        nivel_final = valid_verdicts[0]["nivel_alucinacion"]
    else:
        puntaje_final = ""
        nivel_final = "error"

    aluc_e1 = alucinacion_binaria(v1.get("nivel_alucinacion", "")) if v1.get("ok") else ""
    aluc_e2 = alucinacion_binaria(v2.get("nivel_alucinacion", "")) if v2.get("ok") else ""
    alucinacion_final = alucinacion_binaria(nivel_final) if len(valid_verdicts) > 0 else ""
    error_tipo_final = _resolve_error_tipo(
        valid_verdicts, v3, puntaje_final, nivel_final, item.get("tipo", ""), det_result
    )

    all_judges = [v for v in (v1, v2, v3) if v]
    return {
        "ok": len(valid_verdicts) > 0,
        "deterministic": det_result,
        "nli_align_score": nli_res.get("nli_align_score"),
        "nli_contradiction_max": nli_res.get("nli_contradiction_max"),
        "nli_contradiction_mean": nli_res.get("nli_contradiction_mean"),
        "juez_1": v1,
        "juez_2": v2,
        "juez_desempate": v3,
        "desempate_activado": desempate_activado,
        "promedio_puntaje": promedio,
        "diferencia_puntaje": diferencia,
        "acuerdo_alucinacion": acuerdo,
        "puntaje_final": puntaje_final,
        "nivel_final": nivel_final,
        "aluc_e1": aluc_e1,
        "aluc_e2": aluc_e2,
        "alucinacion_final": alucinacion_final,
        "error_tipo_final": error_tipo_final,
        "tokens_in": sum(int(v.get("tokens_in", 0)) for v in all_judges),
        "tokens_out": sum(int(v.get("tokens_out", 0)) for v in all_judges),
        "cache_hits": sum(int(bool(v.get("from_cache"))) for v in all_judges),
    }
