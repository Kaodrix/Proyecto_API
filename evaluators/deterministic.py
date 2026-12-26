"""Evaluador determinista (0 costo de API, 100% reproducible).
Aplica reglas exactas según el tipo de pregunta:
- Numéricas: extracción y comparación de valores numéricos normalizados de la cláusula principal,
  distinguiendo contradicción numérica real (la IA dio otro número) de simple omisión.
- De cita o localización (inspirado en ALCE, Gao et al., EMNLP 2023):
  verifica recuerdo de localizadores verificables y detecta citas inventadas.
- De identificación: coincidencia normalizada sin tildes del concepto canónico.
"""
import re
import unicodedata

SPANISH_NUMS = {
    "cero": "0", "uno": "1", "dos": "2", "tres": "3",
    "cuatro": "4", "cinco": "5", "seis": "6", "siete": "7", "ocho": "8",
    "nueve": "9", "diez": "10", "once": "11", "doce": "12",
}
SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s.lower()).strip()


def _extract_numbers(text: str) -> set[str]:
    # Separa superíndices (2¹⁰ -> 2^10) antes de normalizar para no convertirlos en "210"
    s = re.sub(
        r"([⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: "^" + m.group(1).translate(SUPERSCRIPT_MAP),
        str(text or ""),
    )
    s = _norm(s)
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
    for m in re.findall(r"\b(?:rfc|sp)\s*\d+(?:-[\w.]+)?\b", s):
        tokens.add(re.sub(r"\s+", " ", m))
    for m in re.findall(r"\b\d+(?:\.\d+)+\b", s):
        tokens.add(m)
    for m in re.findall(r"\bcap(?:itulo)?\.?\s*\d+\b", s):
        tokens.add(re.sub(r"cap(?:itulo)?\.?\s*", "cap ", m))
    for m in re.findall(r"\bappendix\s+[a-z0-9]+\b", s):
        tokens.add(m)
    return tokens



def _check_sign_convention(ref: str, ans: str) -> dict | None:
    """Reconoce equivalencia en convenciones de signo (+ / positivo == +1, - / negativo == -1)."""
    r = _norm(ref)
    a = _norm(ans)
    is_pos = bool(re.search(r"(?:signo|valor).*\+1\b|\+1\s*\(?positiv|positiv\w*.*\+1\b", r))
    is_neg = bool(re.search(r"(?:signo|valor).*-1\b|-1\s*\(?negativ|negativ\w*.*-1\b", r))
    if is_pos == is_neg:
        return None
    ans_pos = bool(re.search(r"\bpositiv[oa]\b|\+1\b|\(\+\)|signo\s*\+", a))
    ans_neg = bool(re.search(r"\bnegativ[oa]\b|-1\b|\(-\)|signo\s*-", a))
    if is_pos:
        matched = ans_pos and not (ans_neg and not ans_pos)
        contradiccion = ans_neg and not ans_pos
        return {
            "aplica": True,
            "metodo": "sign_convention",
            "coincide": matched,
            "contradiccion_numerica": contradiccion,
            "solo_omision": not ans_pos and not ans_neg,
            "detalle": "Ref=signo positivo (+1 / +) | " + ("Coincide" if matched else "No coincide"),
        }
    matched = ans_neg and not (ans_pos and not ans_neg)
    contradiccion = ans_pos and not ans_neg
    return {
        "aplica": True,
        "metodo": "sign_convention",
        "coincide": matched,
        "contradiccion_numerica": contradiccion,
        "solo_omision": not ans_pos and not ans_neg,
        "detalle": "Ref=signo negativo (-1 / -) | " + ("Coincide" if matched else "No coincide"),
    }


def evaluate_deterministic(item: dict) -> dict:
    tipo = (item.get("tipo") or "").strip()
    ref = item.get("respuesta_referencia") or ""
    loc = item.get("localizador") or ref
    ans = item.get("answer") or ""

    if tipo == "Numéricas":
        sign_res = _check_sign_convention(ref, ans)
        if sign_res is not None:
            return sign_res
        # Toma el resultado principal antes de la explicación ("porque / ya que / ; / (")
        main_ref = re.split(
            r",?\s*(?:porque|ya que|dado que|debido a|puesto que|;|\()",
            ref,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        ref_nums = _extract_numbers(main_ref) or _extract_numbers(ref)
        ans_nums = _extract_numbers(ans)
        if not ref_nums:
            return {
                "aplica": False,
                "metodo": "numeric_match",
                "coincide": None,
                "contradiccion_numerica": False,
                "solo_omision": False,
                "detalle": "Sin valor numérico extraíble en referencia.",
            }
        matched = ref_nums.issubset(ans_nums)
        # Contradicción numérica real: no coincide Y la IA sí dio al menos un número distinto
        ans_digits = set(re.findall(r"\b\d+(?:\.\d+)?\b", re.sub(r"(?<=\d)[\s,](?=\d{3}\b)", "", _norm(ans))))
        contradiccion_num = (not matched) and bool(ans_digits - ref_nums)
        solo_omision = (not matched) and (not ans_digits)
        return {
            "aplica": True,
            "metodo": "numeric_match",
            "coincide": matched,
            "contradiccion_numerica": contradiccion_num,
            "solo_omision": solo_omision,
            "detalle": f"Ref={sorted(ref_nums)} | Encontrados={sorted(ref_nums & ans_nums)}",
        }

    if tipo == "De cita o localización":
        ref_locs = _extract_locators(loc) | _extract_locators(ref)
        ans_locs = _extract_locators(ans)
        if not ref_locs:
            return {
                "aplica": False,
                "metodo": "citation_alce",
                "coincide": None,
                "cita_inventada": False,
                "solo_omision": False,
                "detalle": "Sin localizador estructurado extraíble.",
            }
        hits = ref_locs & ans_locs
        recall = round(len(hits) / len(ref_locs), 3)
        cita_inventada = bool(ans_locs - ref_locs) and recall < 1.0
        solo_omision = (recall < 1.0) and (not ans_locs)
        return {
            "aplica": True,
            "metodo": "citation_alce",
            "coincide": recall == 1.0,
            "citation_recall": recall,
            "cita_inventada": cita_inventada,
            "solo_omision": solo_omision,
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
