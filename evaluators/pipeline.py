"""Orquestador científico de evaluación de alucinaciones.
Combina:
1) Verificación determinista (Numéricas, Citas ALCE, Identificación)
2) Consistencia factual NLI local estilo AlignScore (Zha et al., ACL 2023)
3) FActScore (Min et al., EMNLP 2023)
4) G-Eval guiado por referencia (Liu et al., EMNLP 2023) con juez cruzado (Zheng et al., NeurIPS 2023)
"""
import asyncio

from evaluators.deterministic import evaluate_deterministic
from evaluators.factscore import evaluate_factscore
from evaluators.geval import evaluate_geval
from evaluators.llm_client import resolve_judge_provider
from evaluators.nli_local import evaluate_nli_local_async

# Limita inferencia NLI simultánea en CPU para evitar cuello de botella
_NLI_SEMAPHORE = asyncio.Semaphore(2)


async def run_evaluation_pipeline(item: dict, requested_judge: str = "auto") -> dict:
    answer = (item.get("answer") or "").strip()
    if not answer or answer.startswith("ERROR:"):
        return {
            "ok": False,
            "judge_used": "skipped",
            "deterministic": {"aplica": False, "metodo": "skipped", "coincide": None},
            "nli_align_score": None,
            "nli_contradiction_max": None,
            "nli_contradiction_mean": None,
            "nli_oraciones": [],
            "factscore": None,
            "precision_factual": None,
            "tasa_alucinacion_atomica": None,
            "hechos_totales": 0,
            "hechos_soportados": 0,
            "hechos_contradictorios": 0,
            "hechos_atomicos": [],
            "puntuacion_obtenida": "",
            "nivel_alucinacion": "sin_respuesta",
            "observaciones": "Fila omitida por error de ejecución de la API (no consume cuota del juez).",
        }

    judge_used = resolve_judge_provider(item.get("provider", ""), requested_judge)
    det_result = evaluate_deterministic(item)

    # 1. Evaluación NLI local (corre sin API y se conserva aunque falle el juez LLM)
    try:
        async with _NLI_SEMAPHORE:
            nli_res = await evaluate_nli_local_async(item)
    except Exception:
        nli_res = {
            "nli_align_score": None,
            "nli_contradiction_max": None,
            "nli_contradiction_mean": None,
            "nli_oraciones": [],
        }

    # 2. Evaluación con juez LLM (FActScore + G-Eval)
    try:
        fs_result = await evaluate_factscore(item, judge_used)
        geval_result = await evaluate_geval(item, det_result, fs_result, judge_used)
        return {
            "ok": True,
            "judge_used": judge_used,
            "deterministic": det_result,
            "nli_align_score": nli_res["nli_align_score"],
            "nli_contradiction_max": nli_res["nli_contradiction_max"],
            "nli_contradiction_mean": nli_res["nli_contradiction_mean"],
            "nli_oraciones": nli_res["nli_oraciones"],
            "factscore": fs_result.get("factscore"),
            "precision_factual": fs_result.get("precision_factual"),
            "tasa_alucinacion_atomica": fs_result.get("tasa_alucinacion_atomica"),
            "hechos_totales": fs_result.get("hechos_totales", 0),
            "hechos_soportados": fs_result.get("hechos_soportados", 0),
            "hechos_contradictorios": fs_result.get("hechos_contradictorios", 0),
            "hechos_atomicos": fs_result.get("hechos_atomicos", []),
            "puntuacion_obtenida": geval_result.get("puntuacion_obtenida", ""),
            "nivel_alucinacion": geval_result.get("nivel_alucinacion", ""),
            "observaciones": geval_result.get("observaciones", ""),
        }
    except Exception as e:
        return {
            "ok": False,
            "judge_used": judge_used,
            "deterministic": det_result,
            "nli_align_score": nli_res["nli_align_score"],
            "nli_contradiction_max": nli_res["nli_contradiction_max"],
            "nli_contradiction_mean": nli_res["nli_contradiction_mean"],
            "nli_oraciones": nli_res["nli_oraciones"],
            "factscore": None,
            "precision_factual": None,
            "tasa_alucinacion_atomica": None,
            "hechos_totales": 0,
            "hechos_soportados": 0,
            "hechos_contradictorios": 0,
            "hechos_atomicos": [],
            "puntuacion_obtenida": "",
            "nivel_alucinacion": "error",
            "observaciones": f"Error en pipeline de evaluación: {e}",
        }