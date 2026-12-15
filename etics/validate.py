"""Validation des données extraites : plausibilité d'une valeur (rejet) et cohérence entre champs (signalement)."""
import re

YEAR_MIN, YEAR_MAX = 1900, 2100
NON_NEGATIVE = {"number_of_employees", "turnover", "total_emissions_tco2e", "scope_1_emissions", "scope_2_emissions",
                "scope_3_emissions"}
SIZE_MAX_EMPLOYEES = {"TPE": 9, "PME": 249, "ETI": 4999}


def luhn(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def check_value(field: str, value) -> str | None:
    """Motif de rejet d'une valeur implausible, ou None si elle est acceptable."""
    if field == "siren":
        s = re.sub(r"\s", "", str(value))
        if not re.fullmatch(r"\d{9}", s) or not luhn(s):
            return "SIREN invalide (9 chiffres, clé de Luhn)"
    if field == "vat_number":
        v = re.sub(r"\s", "", str(value)).upper()
        m = re.fullmatch(r"FR(\d{2})(\d{9})", v)
        if v.startswith("FR") and (not m or int(m[1]) != (12 + 3 * (int(m[2]) % 97)) % 97):
            return "numéro de TVA français invalide (clé de contrôle)"
    if field in {"report_year", "carbon_neutrality_target_year"}:
        if not (YEAR_MIN <= int(value) <= YEAR_MAX):
            return f"année hors de la plage {YEAR_MIN}–{YEAR_MAX}"
    if field in NON_NEGATIVE and isinstance(value, (int, float)) and value < 0:
        return "valeur négative impossible"
    return None


def consistency(f: dict) -> list[dict]:
    """Incohérences entre champs prouvés (chacun a sa citation) : à vérifier par un humain, rien n'est corrigé."""
    out = []

    def issue(fields, msg):
        out.append({"kind": "incoherence", "fields": ",".join(fields), "message": msg})

    scopes = [f.get(k) for k in ("scope_1_emissions", "scope_2_emissions", "scope_3_emissions")]
    total = f.get("total_emissions_tco2e")
    if total is not None and all(s is not None for s in scopes):
        s = sum(scopes)
        if abs(s - total) > 0.05 * max(total, s):
            issue(["total_emissions_tco2e", "scopes"], f"Total déclaré {total:g} tCO2e ≠ somme des scopes {s:g} (écart > 5 %).")
    if total is not None:
        for k, v in zip(("scope_1_emissions", "scope_2_emissions", "scope_3_emissions"), scopes):
            if v is not None and v > total * 1.05:
                issue([k, "total_emissions_tco2e"], f"{k} ({v:g}) supérieur au total déclaré ({total:g}).")
    if f.get("net_income") is not None and f.get("turnover") and f["net_income"] > f["turnover"]:
        issue(["net_income", "turnover"], "Résultat net supérieur au chiffre d'affaires.")
    if f.get("ebitda") is not None and f.get("turnover") and f["ebitda"] > f["turnover"]:
        issue(["ebitda", "turnover"], "EBITDA supérieur au chiffre d'affaires.")
    size, n = str(f.get("company_size") or "").upper(), f.get("number_of_employees")
    if n is not None and size in SIZE_MAX_EMPLOYEES and n > SIZE_MAX_EMPLOYEES[size]:
        issue(["company_size", "number_of_employees"], f"Taille « {size} » incompatible avec un effectif de {n}.")
    if size == "GE" and n is not None and n < 250:
        issue(["company_size", "number_of_employees"], f"Taille « GE » incompatible avec un effectif de {n}.")
    y, target = f.get("report_year"), f.get("carbon_neutrality_target_year")
    if y and target and target < y:
        issue(["carbon_neutrality_target_year", "report_year"], f"Objectif de neutralité ({target}) antérieur au rapport ({y}).")
    siren, vat = f.get("siren"), f.get("vat_number")
    if siren and vat and str(vat).upper().startswith("FR") and re.sub(r"\s", "", str(siren)) not in re.sub(r"\s", "", str(vat)):
        issue(["siren", "vat_number"], "Le numéro de TVA ne contient pas le SIREN extrait.")
    return out
