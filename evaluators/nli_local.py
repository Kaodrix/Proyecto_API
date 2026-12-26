import asyncio
import os
import re
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import threading

_NLI_LOCK = threading.Lock()
_NLI_CACHE = {}

DEFAULT_NLI_MODEL = os.getenv(
    "NLI_MODEL_NAME",
    "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
)

def _load_nli_model(model_name: str = DEFAULT_NLI_MODEL):
    with _NLI_LOCK:
        if model_name in _NLI_CACHE:
            return _NLI_CACHE[model_name]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model = model.float().to(device)
        model.eval()
        label_to_id = {v.lower(): int(k) for k, v in model.config.id2label.items()}
        entail_id = label_to_id.get("entailment", 0)
        contra_id = label_to_id.get("contradiction", 2)
        _NLI_CACHE[model_name] = (tokenizer, model, device, entail_id, contra_id)
        return _NLI_CACHE[model_name]


def _split_sentences(text: str) -> list[str]:
    """Divide texto plano en oraciones sin requerir descargas de spaCy."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ0-9])", clean)
    return [p.strip() for p in parts if len(p.strip()) >= 3]


def _chunk_context(context: str, max_words: int = 250) -> list[str]:
    """
    Divide el contexto en bloques (~350 tokens ≈ 250 palabras) respetando
    límites de oración, siguiendo la sección 3.2 de Zha et al. (2023).
    """
    sentences = _split_sentences(context)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    word_count = 0

    for sent in sentences:
        words = len(sent.split())
        if current and word_count + words > max_words:
            chunks.append(" ".join(current))
            current = [sent]
            word_count = words
        else:
            current.append(sent)
            word_count += words

    if current:
        chunks.append(" ".join(current))
    return chunks


def evaluate_nli_local(item: dict, model_name: str = DEFAULT_NLI_MODEL) -> dict:
    """
    Calcula consistencia factual estilo AlignScore (Zha et al., ACL 2023)
    100% local en Python sin llamadas a APIs ni LLMs.
    """
    answer = (item.get("answer") or "").strip()
    if not answer or answer.startswith("ERROR:"):
        return {
            "nli_align_score": None,
            "nli_contradiction_max": None,
            "nli_contradiction_mean": None,
            "nli_oraciones": [],
            "nli_modelo": model_name,
        }

    context_parts = [
        (item.get("respuesta_referencia") or "").strip(),
        (item.get("justificacion_base") or "").strip(),
    ]
    context = " ".join(p for p in context_parts if p)

    chunks = _chunk_context(context)
    claim_sentences = _split_sentences(answer)

    if not chunks or not claim_sentences:
        return {
            "nli_align_score": None,
            "nli_contradiction_max": None,
            "nli_contradiction_mean": None,
            "nli_oraciones": [],
            "nli_modelo": model_name,
        }

    tokenizer, model, device, entail_id, contra_id = _load_nli_model(model_name)

    # Construye todos los pares (chunk_premisa, oracion_hipotesis) en un solo batch
    premises: list[str] = []
    hypotheses: list[str] = []
    for sent in claim_sentences:
        for chunk in chunks:
            premises.append(chunk)
            hypotheses.append(sent)

    with torch.no_grad():
        encoded = tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).cpu().tolist()

    # Agrega: max_i por cada oración j, y luego promedio sobre j
    num_chunks = len(chunks)
    best_entail_scores: list[float] = []
    worst_contra_scores: list[float] = []
    detalle_oraciones: list[dict] = []

    for j, sent in enumerate(claim_sentences):
        slice_probs = probs[j * num_chunks : (j + 1) * num_chunks]
        max_entail = max(p[entail_id] for p in slice_probs)
        max_contra = max(p[contra_id] for p in slice_probs)

        best_entail_scores.append(max_entail)
        worst_contra_scores.append(max_contra)

        if max_contra >= 0.50:
            etiqueta = "contradictorio"
        elif max_entail >= 0.50:
            etiqueta = "soportado"
        else:
            etiqueta = "neutral"

        detalle_oraciones.append(
            {
                "oracion": sent,
                "p_entailment": round(max_entail, 4),
                "p_contradiction": round(max_contra, 4),
                "etiqueta": etiqueta,
            }
        )

    align_score = sum(best_entail_scores) / len(best_entail_scores)
    contra_mean = sum(worst_contra_scores) / len(worst_contra_scores)
    contra_max = max(worst_contra_scores)

    return {
        "nli_align_score": round(align_score, 4),
        "nli_contradiction_max": round(contra_max, 4),
        "nli_contradiction_mean": round(contra_mean, 4),
        "nli_oraciones": detalle_oraciones,
        "nli_modelo": model_name,
    }


async def evaluate_nli_local_async(
    item: dict,
    model_name: str = DEFAULT_NLI_MODEL,
) -> dict:
    """Ejecuta la inferencia NLI en un hilo aparte para no bloquear FastAPI."""
    return await asyncio.to_thread(evaluate_nli_local, item, model_name)