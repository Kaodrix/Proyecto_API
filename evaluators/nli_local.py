"""Evaluación local de consistencia factual mediante NLI (estilo AlignScore).

Corre completamente en CPU o GPU local sin consumir cuota de APIs externas.
Usa por defecto el modelo multilingüe mDeBERTa-v3-base-mnli-xnli.
"""
import asyncio
import os
import re
import threading
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_NLI_LOCK = threading.Lock()
_NLI_CACHE = {}

DEFAULT_NLI_MODEL = os.getenv(
    "NLI_MODEL_NAME",
    "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
)


def _load_nli_model(model_name: str = DEFAULT_NLI_MODEL):
    """Carga el modelo NLI una sola vez en memoria de forma segura entre hilos."""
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
    """Separa texto plano en oraciones simples sin depender de paquetes como spaCy."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ0-9])", clean)
    return [part.strip() for part in parts if len(part.strip()) >= 3]


def _chunk_context(context: str, max_words: int = 250) -> list[str]:
    """Agrupa el contexto de referencia en bloques de ~250 palabras respetando oraciones."""
    sentences = _split_sentences(context)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    word_count = 0

    for sentence in sentences:
        words = len(sentence.split())
        if current and word_count + words > max_words:
            chunks.append(" ".join(current))
            current = [sentence]
            word_count = words
        else:
            current.append(sentence)
            word_count += words

    if current:
        chunks.append(" ".join(current))
    return chunks


def evaluate_nli_local(item: dict, model_name: str = DEFAULT_NLI_MODEL) -> dict:
    """Calcula alineación y contradicción frente a la referencia en local."""
    empty_result = {
        "nli_align_score": None,
        "nli_contradiction_max": None,
        "nli_contradiction_mean": None,
    }
    answer = (item.get("answer") or "").strip()
    if not answer or answer.startswith("ERROR:"):
        return empty_result

    context_parts = [
        (item.get("reference_answer") or "").strip(),
        (item.get("verifiable_rationale") or "").strip(),
    ]
    context = " ".join(part for part in context_parts if part)

    chunks = _chunk_context(context)
    claim_sentences = _split_sentences(answer)
    if not chunks or not claim_sentences:
        return empty_result

    tokenizer, model, device, entail_id, contra_id = _load_nli_model(model_name)

    # Armamos todos los pares (premisa, hipótesis) para procesarlos en una sola pasada
    premises = [chunk for _ in claim_sentences for chunk in chunks]
    hypotheses = [sentence for sentence in claim_sentences for _ in chunks]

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

    # Para cada oración tomamos su mejor soporte y peor contradicción entre los bloques
    num_chunks = len(chunks)
    best_entail_scores: list[float] = []
    worst_contra_scores: list[float] = []

    for idx in range(len(claim_sentences)):
        slice_probs = probs[idx * num_chunks : (idx + 1) * num_chunks]
        best_entail_scores.append(max(p[entail_id] for p in slice_probs))
        worst_contra_scores.append(max(p[contra_id] for p in slice_probs))

    return {
        "nli_align_score": round(sum(best_entail_scores) / len(best_entail_scores), 4),
        "nli_contradiction_max": round(max(worst_contra_scores), 4),
        "nli_contradiction_mean": round(sum(worst_contra_scores) / len(worst_contra_scores), 4),
    }


async def evaluate_nli_local_async(
    item: dict,
    model_name: str = DEFAULT_NLI_MODEL,
) -> dict:
    """Envuelve la inferencia NLI en un hilo separado para no bloquear el servidor FastAPI."""
    return await asyncio.to_thread(evaluate_nli_local, item, model_name)
