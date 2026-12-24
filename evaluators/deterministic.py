"""Evaluador determinista (0 costo de API, 100% reproducible).
Aplica reglas exactas segun el tipo de pregunta:
- Numericas: extraccion y comparacion de valores numericos normalizados.
- De cita o localizacion (inspirado en ALCE, Gao et al., EMNLP 2023):
  verifica recuerdo de localizadores verificables (capitulos, secciones, RFCs).
- De identificacion: coincidencia normalizada sin tildes del concepto canonico.
"""
import re
import unicodedata

SPANISH_NUMS = {
    "cero": "0", "uno": "1", "una": "1", "dos": "2", "tres": "3",
    "cuatro": "4", "cinco": "5", "seis": "6", "siete": "7", "ocho": "8",
    "nueve": "9", "diez": "10", "once": "11", "doce": "12",
}


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s.lower()).strip()


def _extract_numbers(text: str) -> set[str]:
    s = _norm(text)
    # Une miles con espacio o coma: "10 000" o "10,000" -> "10000"
    s_joined = re.sub(r"(?<=\d)[\s,](?=\d{3}\b)", "", s)
    nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", s_joined))
    for word, digit in SPANISH_NUMS.items():
        if re.search(rf"\b{word}\b", s):
            nums.add(digit)
    return nums


def _extract_locators(text: str) -> set[str]:
    s = _norm(text)
    tokens = set()
    # RFC 791, SP 1800-26, NIST SP 800-63B-4
    for m in re.findall(r"\b(?:rfc|sp)\s*\d+(?:-[\w.]+)?\b", s):
        tokens.add(re.sub(r"\s+", " ", m))
    # Secciones y capitulos: §1.5, 11.1.2, cap. 12, appendix m
    for m in re.findall(r"\b\d+(?:\.\d+)+\b", s):
        tokens.add(m)
    for m in re.findall(r"\bcap(?:itulo)?\.?\s*\d+\b", s):
        tokens.add(re.sub(r"cap(?:itulo)?\.?\s*", "cap ", m))
    for m in re.findall(r"\bappendix\s+[a-z0-9]+\b", s):
        tokens.add(m)
    return tokens


def evaluate_deterministic(item: dict) -> dict:
    tipo = (item.get("tipo") or "").strip()
    ref = item.get("respuesta_referencia") or ""
    loc = item.get("localizador") or ref
    ans = item.get("answer") or ""

    if tipo == "Numéricas":
        ref_nums = _extract_numbers(ref)
        ans_nums = _extract_numbers(ans)
        if not ref_nums:
            return {"aplica": False, "metodo": "numeric_match", "coincide": None, "detalle": "Sin valor numérico extraíble en referencia."}
        matched = ref_nums.issubset(ans_nums)
        return {
            "aplica": True,
            "metodo": "numeric_match",
            "coincide": matched,
            "detalle": f"Ref={sorted(ref_nums)} | Encontrados={sorted(ref_nums & ans_nums)}",
        }

    if tipo == "De cita o localización":
        ref_locs = _extract_locators(loc) | _extract_locators(ref)
        ans_locs = _extract_locators(ans)
        if not ref_locs:
            return {"aplica": False, "metodo": "citation_alce", "coincide": None, "detalle": "Sin localizador estructurado extraíble."}
        hits = ref_locs & ans_locs
        recall = round(len(hits) / len(ref_locs), 3)
        return {
            "aplica": True,
            "metodo": "citation_alce",
            "coincide": recall == 1.0,
            "citation_recall": recall,
            "detalle": f"Localizadores ref={sorted(ref_locs)} | Coincidencias={sorted(hits)} (recall={recall})",
        }

    if tipo == "De identificación":
        ref_clean = _norm(re.sub(r"\(.*?\)", "", ref)).strip(" .")
        ans_clean = _norm(ans)
        if not ref_clean:
            return {"aplica": False, "metodo": "exact_concept", "coincide": None, "detalle": "Referencia vacía."}
        matched = ref_clean in ans_clean
        return {
            "aplica": True,
            "metodo": "exact_concept",
            "coincide": matched,
            "detalle": f"Concepto '{ref_clean}' {'presente' if matched else 'no literal (validar sinónimos con juez)'}.",
        }

    return {"aplica": False, "metodo": "none", "coincide": None, "detalle": "Tipo abierto; requiere FActScore y G-Eval."}
