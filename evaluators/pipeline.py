"""Orquestador del flujo completo de evaluación de alucinaciones.

Combina tres capas en orden:
1. Reglas deterministas locales (numéricas, citas y conceptos exactos) — costo $0.
2. Consistencia factual con NLI local (estilo AlignScore) — costo $0.
3. Panel externo de 2 jueces primarios (Mistral + Qwen) y 1 desempatador (Claude)
   que solo interviene cuando hay desacuerdo relevante.
"""
import asyncio
from collections import Counter
from statistics import median

from evaluators.deterministic import evaluate_deterministic
from evaluators.geval import binary_hallucination, normalize_error_type
from evaluators.llm_client import resolve_judge_panel
from evaluators.nli_local import evaluate_nli_local_async
from evaluators.unified_judge import evaluate_single_judge

_NLI_SEMAPHORE = asyncio.Semaphore(2)


def _empty_judge_verdict(judge_label: str, level: str, notes: str, ok: bool = False) -> dict:
    """Construye un veredicto vacío cuando una fila se omite o un juez falla."""
    return {
        "ok": ok,
        "judge_provider": judge_label,
        "judge_model": "",
        "judge_used": judge_label,
        "factscore": None,
        "factual_precision": None,
        "atomic_hallucination_rate": None,
        "total_facts": 0,
        "supported_facts": 0,
        "contradictory_facts": 0,
        "score": "",
        "hallucination_level": level,
        "binary_hallucination": "",
        "error_type": "",
        "notes": notes,
        "tokens_in": 0,
        "tokens_out": 0,
        "from_cache": False,
    }


def _fast_path_verdict(judge_label: str, det_result: dict, nli_res: dict) -> dict:
    """Veredicto sintético para el modo ahorro cuando las validaciones locales ya dan luz verde."""
    return {
        "ok": True,
        "judge_provider": judge_label,
        "judge_model": "det+nli-local",
        "judge_used": f"{judge_label} (local fast-path)",
        "factscore": 1.0,
        "factual_precision": 1.0,
        "atomic_hallucination_rate": 0.0,
        "total_facts": 1,
        "supported_facts": 1,
        "contradictory_facts": 0,
        "score": 5,
        "hallucination_level": "ninguna",
        "binary_hallucination": 0,
        "error_type": "Ninguno",
        "notes": f"Validado en local sin gastar API ({det_result.get('method')}=OK, NLI={nli_res.get('nli_align_score')}).",
        "tokens_in": 0,
        "tokens_out": 0,
        "from_cache": True,
    }


def _resolve_error_type(
    valid_verdicts: list[dict],
    tiebreaker_verdict: dict | None,
    final_score: int | str,
    final_level: str,
    question_type: str,
    det_result: dict,
) -> str:
    """Elige el tipo de error por mayoría entre jueces válidos o usando el desempatador."""
    if not isinstance(final_score, int):
        return ""
    if final_score >= 5 and final_level == "ninguna":
        return "Ninguno"

    raw_errors = [v.get("error_type") for v in valid_verdicts if v.get("error_type")]
    if raw_errors:
        top_err, top_count = Counter(raw_errors).most_common(1)[0]
        chosen = (
            top_err
            if top_count >= 2 or not (tiebreaker_verdict and tiebreaker_verdict.get("ok"))
            else (tiebreaker_verdict.get("error_type") or top_err)
        )
    else:
        chosen = ""

    return normalize_error_type(chosen, question_type, final_score, final_level, det_result)


async def run_evaluation_pipeline(
    item: dict,
    judge_1: str = "mistral",
    judge_2: str = "qwen",
    tiebreaker_judge: str = "claude",
    use_cache: bool = True,
    economy_fast_path: bool = False,
) -> dict:
    """Ejecuta el pipeline híbrido sobre una respuesta de IA y devuelve el consenso final."""
    answer = (item.get("answer") or "").strip()
    if not answer or answer.startswith("ERROR:"):
        skipped = _empty_judge_verdict(
            "skipped",
            "sin_respuesta",
            "Fila omitida por error en la respuesta de la IA (no consume cuota del juez).",
        )
        return {
            "ok": False,
            "deterministic": {"applies": False, "method": "skipped", "matched": None},
            "nli_align_score": None,
            "nli_contradiction_max": None,
            "nli_contradiction_mean": None,
            "judge_1": skipped,
            "judge_2": skipped,
            "tiebreaker_judge": None,
            "tiebreaker_triggered": False,
            "avg_score": "",
            "score_diff": "",
            "hallucination_agreement": None,
            "final_score": "",
            "final_level": "sin_respuesta",
            "halluc_e1": "",
            "halluc_e2": "",
            "final_hallucination": "",
            "final_error_type": "",
            "tokens_in": 0,
            "tokens_out": 0,
            "cache_hits": 0,
        }

    det_result = evaluate_deterministic(item)

    # 1. Evaluación NLI local (limitada con semáforo para no saturar RAM/CPU)
    try:
        async with _NLI_SEMAPHORE:
            nli_res = await evaluate_nli_local_async(item)
    except Exception as exc:
        print(f"[{item.get('id', '?')}] NLI ERROR -> {type(exc).__name__}: {exc}")
        nli_res = {
            "nli_align_score": None,
            "nli_contradiction_max": None,
            "nli_contradiction_mean": None,
        }

    # 2. Selección del panel externo según claves disponibles en .env
    try:
        j1_key, j2_key, tb_key = resolve_judge_panel(judge_1, judge_2, tiebreaker_judge)
    except ValueError as exc:
        err_verdict = _empty_judge_verdict("config_error", "error", str(exc))
        return {
            "ok": False,
            "deterministic": det_result,
            "nli_align_score": nli_res.get("nli_align_score"),
            "nli_contradiction_max": nli_res.get("nli_contradiction_max"),
            "nli_contradiction_mean": nli_res.get("nli_contradiction_mean"),
            "judge_1": err_verdict,
            "judge_2": err_verdict,
            "tiebreaker_judge": None,
            "tiebreaker_triggered": False,
            "avg_score": "",
            "score_diff": "",
            "hallucination_agreement": None,
            "final_score": "",
            "final_level": "error",
            "halluc_e1": "",
            "halluc_e2": "",
            "final_hallucination": "",
            "final_error_type": "",
            "tokens_in": 0,
            "tokens_out": 0,
            "cache_hits": 0,
        }

    async def _safe_judge(j_key: str) -> dict:
        try:
            return await evaluate_single_judge(item, det_result, j_key, use_cache=use_cache)
        except Exception as exc:
            return _empty_judge_verdict(j_key, "error", f"Error en juez {j_key}: {exc}")

    # 3. Modo ahorro opcional o evaluación paralela con ambos jueces primarios
    nli_align = nli_res.get("nli_align_score")
    nli_contra = nli_res.get("nli_contradiction_max")
    if (
        economy_fast_path
        and det_result.get("applies")
        and det_result.get("matched") is True
        and nli_align is not None
        and nli_contra is not None
        and nli_align >= 0.85
        and nli_contra <= 0.10
    ):
        v1 = _fast_path_verdict(j1_key, det_result, nli_res)
        v2 = _fast_path_verdict(j2_key, det_result, nli_res)
    else:
        v1, v2 = await asyncio.gather(_safe_judge(j1_key), _safe_judge(j2_key))

    s1 = v1.get("score")
    s2 = v2.get("score")
    has_two_scores = isinstance(s1, (int, float)) and isinstance(s2, (int, float))
    avg_score = round((s1 + s2) / 2, 2) if has_two_scores else ""
    score_diff = int(abs(round(s1) - round(s2))) if has_two_scores else ""
    agreement = (
        v1.get("hallucination_level") == v2.get("hallucination_level")
        if v1.get("ok") and v2.get("ok")
        else None
    )

    # 4. Disparamos el desempatador solo si difieren en >=2 puntos, discrepan en alucinación o falló uno
    needs_tiebreaker = (
        (agreement is False)
        or (isinstance(score_diff, (int, float)) and score_diff >= 2)
        or (v1.get("ok") != v2.get("ok"))
    )

    v3 = None
    tiebreaker_triggered = False
    if needs_tiebreaker and tb_key:
        tiebreaker_triggered = True
        v3 = await _safe_judge(tb_key)

    # 5. Consenso final: mediana de puntajes y voto mayoritario para nivel de alucinación
    valid_verdicts = [
        v for v in (v1, v2, v3)
        if v and v.get("ok") and isinstance(v.get("score"), (int, float))
    ]
    if v3 and v3.get("ok") and has_two_scores and isinstance(v3.get("score"), (int, float)):
        final_score: int | str = int(round(median([int(round(s1)), int(round(s2)), int(round(v3["score"]))])))
        levels = [v1["hallucination_level"], v2["hallucination_level"], v3["hallucination_level"]]
        top_level, top_count = Counter(levels).most_common(1)[0]
        final_level = top_level if top_count >= 2 else v3["hallucination_level"]
    elif len(valid_verdicts) == 2:
        final_score = int(round((valid_verdicts[0]["score"] + valid_verdicts[1]["score"]) / 2))
        if valid_verdicts[0]["hallucination_level"] == valid_verdicts[1]["hallucination_level"]:
            final_level = valid_verdicts[0]["hallucination_level"]
        else:
            severity_rank = {"ninguna": 0, "leve": 1, "grave": 2}
            final_level = max(
                (valid_verdicts[0]["hallucination_level"], valid_verdicts[1]["hallucination_level"]),
                key=lambda x: severity_rank.get(x, 0),
            )
    elif len(valid_verdicts) == 1:
        final_score = int(round(valid_verdicts[0]["score"]))
        final_level = valid_verdicts[0]["hallucination_level"]
    else:
        final_score = ""
        final_level = "error"

    halluc_e1 = binary_hallucination(v1.get("hallucination_level", "")) if v1.get("ok") else ""
    halluc_e2 = binary_hallucination(v2.get("hallucination_level", "")) if v2.get("ok") else ""
    final_hallucination = binary_hallucination(final_level) if len(valid_verdicts) > 0 else ""
    question_type = item.get("question_type") or ""
    final_error_type = _resolve_error_type(
        valid_verdicts, v3, final_score, final_level, question_type, det_result
    )

    all_judges = [v for v in (v1, v2, v3) if v]
    return {
        "ok": len(valid_verdicts) > 0,
        "deterministic": det_result,
        "nli_align_score": nli_res.get("nli_align_score"),
        "nli_contradiction_max": nli_res.get("nli_contradiction_max"),
        "nli_contradiction_mean": nli_res.get("nli_contradiction_mean"),
        "judge_1": v1,
        "judge_2": v2,
        "tiebreaker_judge": v3,
        "tiebreaker_triggered": tiebreaker_triggered,
        "avg_score": avg_score,
        "score_diff": score_diff,
        "hallucination_agreement": agreement,
        "final_score": final_score,
        "final_level": final_level,
        "halluc_e1": halluc_e1,
        "halluc_e2": halluc_e2,
        "final_hallucination": final_hallucination,
        "final_error_type": final_error_type,
        "tokens_in": sum(int(v.get("tokens_in", 0)) for v in all_judges),
        "tokens_out": sum(int(v.get("tokens_out", 0)) for v in all_judges),
        "cache_hits": sum(int(bool(v.get("from_cache"))) for v in all_judges),
    }
