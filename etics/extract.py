"""Agent d'extraction : un seul appel LLM groupé par document (champs du schéma p.5 + grille Doc × Q),
puis validation de type, vérification des citations et liste des questions sur les données manquantes."""
import re

from pydantic import ValidationError

from .evidence import locate, number_in
from . import security, validate
from .llm import LLM
from .schema import Organization, Report

MAX_CONTEXT_CHARS = 60000
FIELD_MODELS = {f: Organization for f in Organization.model_fields} | {
    f: Report for f in Report.model_fields if f not in {"extraction_date", "report_source"}
}
IDENTITY_FIELDS = list(Organization.model_fields)
FIELDS_BY_TYPE = {
    "rapport": list(FIELD_MODELS),
    "contrat": IDENTITY_FIELDS + ["report_title", "report_year"],
    "message": [],
}
NUMERIC = {f for f, m in FIELD_MODELS.items() if m.model_fields[f].annotation in (int | None, float | None)}
LABELS = {
    "company_name": "le nom de l'organisation", "siren": "le numéro SIREN", "vat_number": "le numéro de TVA",
    "country": "le pays", "region": "la région", "industry_sector": "le secteur d'activité",
    "company_size": "la taille (PME/ETI/GE)", "number_of_employees": "le nombre de salariés",
    "report_title": "le titre du document", "report_year": "l'année du document", "turnover": "le chiffre d'affaires",
    "net_income": "le résultat net", "ebitda": "l'EBITDA", "total_emissions_tco2e": "le total des émissions (tCO2e)",
    "scope_1_emissions": "les émissions scope 1", "scope_2_emissions": "les émissions scope 2",
    "scope_3_emissions": "les émissions scope 3", "carbon_neutrality_target_year": "l'année cible de neutralité carbone",
    "has_sustainability_policy": "l'existence d'une politique RSE", "esg_goals": "les objectifs ESG",
    "climate_risk_management": "la gestion du risque climatique", "certifications": "les certifications",
}


FIELD_KEYWORDS = {
    "turnover": ["chiffre d'affaires", "chiffre d’affaires", "ca ", "revenu", "ventes", "turnover", "revenue", "sales"],
    "net_income": ["résultat net", "bénéfice", "perte", "net income", "profit"],
    "ebitda": ["ebitda", "ebe", "excédent brut"],
    "total_emissions_tco2e": ["co2", "co₂", "ges", "carbone", "émission", "emission"],
    "scope_1_emissions": ["scope 1", "scope1", "périmètre 1", "directes"],
    "scope_2_emissions": ["scope 2", "scope2", "périmètre 2", "énergie"],
    "scope_3_emissions": ["scope 3", "scope3", "périmètre 3", "indirectes"],
    "number_of_employees": ["collaborat", "salarié", "employé", "effectif", "personnes", "employees", "staff"],
    "company_size": ["pme", "eti", "grande entreprise", "effectif", "salarié", "collaborat", "employees"],
    "siren": ["siren", "rcs", "siret"],
    "carbon_neutrality_target_year": ["neutralité", "neutre en carbone", "net zéro", "net zero", "zéro émission", "carbon neutral"],
}
LIST_FIELDS = {"esg_goals", "certifications"}


def select_context(chunks: list[dict], queries: list[str], search) -> tuple[list[dict], float]:
    """Document entier s'il tient ; sinon passages les plus pertinents. Renvoie aussi la part du texte transmise."""
    total = sum(len(c["text"]) for c in chunks)
    if total <= MAX_CONTEXT_CHARS:
        return chunks, 1.0
    picked, size = {}, 0
    for c in search(queries):
        if c["seq"] not in picked and size + len(c["text"]) <= MAX_CONTEXT_CHARS:
            picked[c["seq"]], size = c, size + len(c["text"])
    ordered = sorted(picked.values(), key=lambda c: c["seq"])
    return ordered, size / total


def label(chunks: list[dict]) -> str:
    return "\n\n".join(f"[C{c['seq']} p.{c['page']}]\n{c['text']}" for c in chunks)


def _evidence(item: dict, by_id: dict[str, dict]) -> tuple[dict | None, str, str]:
    hint = by_id.get(str(item.get("chunk", "")).strip())
    return locate(str(item.get("quote") or ""), list(by_id.values()), hint)


def _items(value) -> list[dict]:
    return [i for i in value if isinstance(i, dict)] if isinstance(value, list) else []


def extract(chunks: list[dict], questions: dict[str, str], llm: LLM, search, system: str,
            wanted: list[str] | None = None) -> dict:
    """`wanted` : champs applicables au type de document (FIELDS_BY_TYPE) ; les autres sont « non applicables »."""
    wanted = list(FIELD_MODELS) if wanted is None else wanted
    context, share = select_context(chunks, [LABELS[f] for f in wanted] + list(questions.values()), search)
    by_id = {f"C{c['seq']}": c for c in context}
    user = (
        f"Champs à extraire : {', '.join(wanted)}\n"
        f"Questions : {questions}\n\n{security.wrap(label(context))}"
    )
    raw = llm.complete_json(system + "\n" + security.GUARD, user)
    got = {i.get("field"): i for i in _items(raw.get("fields"))}
    fields, provenance, missing, rejected, aligned = {}, [], [], [], 0
    for name in wanted:
        item = got.get(name)
        if item is None or item.get("value") in (None, "", []):
            missing.append((name, f"Quel est {LABELS.get(name, name)} ?"))
            continue
        value = item["value"]
        if name in LIST_FIELDS and isinstance(value, str):
            value = [v.strip() for v in re.split(r"[;,]", value) if v.strip()]
        chunk, quote, mode = _evidence(item, by_id)
        aligned += mode == "aligne"
        reason = None
        if chunk is None:
            reason = "citation introuvable dans le document"
        elif name in NUMERIC and not number_in(value, quote):
            reason = "valeur absente de la citation"
        elif name in FIELD_KEYWORDS and not any(k in quote.lower() for k in FIELD_KEYWORDS[name]):
            reason = "la citation ne mentionne pas la notion demandée"
        else:
            try:
                value = getattr(FIELD_MODELS[name].model_validate({name: value}), name)
                reason = validate.check_value(name, value)
            except ValidationError:
                reason = "type invalide"
        if reason:
            rejected.append((name, value, reason))
            missing.append((name, f"Quel est {LABELS.get(name, name)} ? (proposition rejetée : {reason})"))
            continue
        fields[name] = value
        provenance.append({"field": name, "value": str(value), "page": chunk["page"], "quote": quote, "match": mode})
    answers, got = {}, {i.get("id"): i for i in _items(raw.get("answers"))}
    for qid in questions:
        item = got.get(qid)
        if item is None or not item.get("answer"):
            continue
        chunk, quote, mode = _evidence(item, by_id)
        aligned += mode == "aligne"
        if chunk is None:
            rejected.append((qid, item.get("answer"), "citation introuvable dans le document"))
            continue
        answers[qid] = {"answer": str(item["answer"]), "page": chunk["page"], "quote": quote}
    return {"fields": fields, "provenance": provenance, "missing": missing, "rejected": rejected,
            "answers": answers, "context_share": share, "aligned": aligned}
