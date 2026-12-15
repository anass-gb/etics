"""Modèles de données (schéma p.5 du sujet) et résultats de toxicité."""
from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    page: int | None = None
    quote: str = ""


class Organization(BaseModel):
    company_name: str | None = None
    siren: str | None = None
    vat_number: str | None = None
    country: str | None = None
    region: str | None = None
    industry_sector: str | None = None
    company_size: str | None = None
    number_of_employees: int | None = None


class Report(BaseModel):
    report_title: str | None = None
    report_year: int | None = None
    report_source: str | None = None
    extraction_date: date = Field(default_factory=date.today)
    turnover: float | None = None
    net_income: float | None = None
    ebitda: float | None = None
    total_emissions_tco2e: float | None = None
    scope_1_emissions: float | None = None
    scope_2_emissions: float | None = None
    scope_3_emissions: float | None = None
    carbon_neutrality_target_year: int | None = None
    has_sustainability_policy: bool | None = None
    esg_goals: list[str] = []
    climate_risk_management: str | None = None
    certifications: list[str] = []


class Axis(str, Enum):
    ETHICAL = "toxicite_ethique"
    COMPLEXITY = "complexite"
    LEGAL_ABUSE = "abus_juridique"


class Verdict(str, Enum):
    TOXIC = "toxique"
    NON_TOXIC = "non_toxique"
    UNDETERMINED = "indetermine"


class LegalStatus(str, Enum):
    RISK = "risque"
    ESTABLISHED = "etabli"


class Finding(BaseModel):
    axis: Axis
    category: str
    score: float = Field(ge=0, le=1)
    evidence: Evidence
    rationale: str = ""
    status: LegalStatus | None = None
    legal_basis: str = ""
    match: str = "exact"
    nature: str | None = None  # explicite | implicite (axe éthique et juridique)


class AxisResult(BaseModel):
    axis: Axis
    verdict: Verdict
    score: float | None = None
    findings: list[Finding] = []


class ToxicityResult(BaseModel):
    verdict: Verdict
    axes: list[AxisResult]
    coverage: float = Field(ge=0, le=1)
    model: str = ""
