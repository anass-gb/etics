"""Base SQLite : schéma relationnel et insertion validée."""
import csv
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS organization(
  id INTEGER PRIMARY KEY, company_name TEXT, siren TEXT, vat_number TEXT, country TEXT, region TEXT,
  industry_sector TEXT, company_size TEXT, number_of_employees INTEGER);
CREATE TABLE IF NOT EXISTS document(
  id INTEGER PRIMARY KEY, organization_id INTEGER REFERENCES organization(id), file_name TEXT NOT NULL,
  file_type TEXT, doc_type TEXT, language TEXT, n_pages INTEGER, ocr_pages INTEGER, sha256 TEXT UNIQUE,
  warnings TEXT, tox_coverage REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS chunk(
  id INTEGER PRIMARY KEY, document_id INTEGER REFERENCES document(id) ON DELETE CASCADE,
  seq INTEGER, page INTEGER, text TEXT, embedding BLOB);
CREATE TABLE IF NOT EXISTS report(
  document_id INTEGER PRIMARY KEY REFERENCES document(id) ON DELETE CASCADE,
  report_title TEXT, report_year INTEGER, report_source TEXT, extraction_date TEXT,
  turnover REAL, net_income REAL, ebitda REAL,
  total_emissions_tco2e REAL, scope_1_emissions REAL, scope_2_emissions REAL, scope_3_emissions REAL,
  carbon_neutrality_target_year INTEGER, has_sustainability_policy INTEGER,
  esg_goals TEXT, climate_risk_management TEXT, certifications TEXT);
CREATE TABLE IF NOT EXISTS field_provenance(
  document_id INTEGER REFERENCES document(id) ON DELETE CASCADE, field TEXT, value TEXT, page INTEGER, quote TEXT);
CREATE TABLE IF NOT EXISTS finding(
  id INTEGER PRIMARY KEY, document_id INTEGER REFERENCES document(id) ON DELETE CASCADE,
  axis TEXT, category TEXT, score REAL, page INTEGER, quote TEXT, rationale TEXT, status TEXT, legal_basis TEXT);
CREATE TABLE IF NOT EXISTS toxicity(
  document_id INTEGER REFERENCES document(id) ON DELETE CASCADE, axis TEXT, score REAL, verdict TEXT,
  model TEXT, PRIMARY KEY(document_id, axis));
CREATE TABLE IF NOT EXISTS question_answer(
  document_id INTEGER REFERENCES document(id) ON DELETE CASCADE, question_id TEXT, answer TEXT, page INTEGER, quote TEXT,
  PRIMARY KEY(document_id, question_id));
CREATE TABLE IF NOT EXISTS issue(
  id INTEGER PRIMARY KEY, document_id INTEGER REFERENCES document(id) ON DELETE CASCADE,
  kind TEXT, fields TEXT, message TEXT, page_a INTEGER, quote_a TEXT, page_b INTEGER, quote_b TEXT);
CREATE TABLE IF NOT EXISTS annotation(
  id INTEGER PRIMARY KEY, document_id INTEGER REFERENCES document(id) ON DELETE CASCADE, target TEXT, target_id INTEGER,
  field TEXT, predicted TEXT, corrected TEXT, annotator TEXT NOT NULL, comment TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS rewrite(
  finding_id INTEGER PRIMARY KEY REFERENCES finding(id) ON DELETE CASCADE, original TEXT, rewrite TEXT, changes TEXT,
  explanation TEXT, residual_risk TEXT, model TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS conversation(
  id INTEGER PRIMARY KEY, title TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS message(
  id INTEGER PRIMARY KEY, conversation_id INTEGER REFERENCES conversation(id) ON DELETE CASCADE,
  role TEXT, content TEXT, sources TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS missing_info(
  document_id INTEGER REFERENCES document(id) ON DELETE CASCADE, field TEXT, question TEXT);
"""


MIGRATIONS = [("finding", "status", "TEXT"), ("finding", "legal_basis", "TEXT"), ("finding", "match", "TEXT"),
              ("finding", "review", "TEXT"), ("field_provenance", "match", "TEXT"), ("field_provenance", "review", "TEXT"),
              ("finding", "nature", "TEXT"), ("document", "path", "TEXT")]


def connect(path: str | Path) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    for table, column, kind in MIGRATIONS:
        if column not in _columns(conn, table):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
    return conn


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r["name"] for r in conn.execute("SELECT name FROM pragma_table_info(?) ORDER BY cid", (table,))]


def insert(conn: sqlite3.Connection, table: str, row: dict, replace: bool = False) -> int:
    """Les noms de colonnes peuvent venir d'une sortie LLM : ils sont vérifiés contre le schéma."""
    cols = _columns(conn, table)
    if not cols:
        raise ValueError(f"Table inconnue : {table}")
    if unknown := set(row) - set(cols):
        raise ValueError(f"Colonnes inconnues pour {table} : {sorted(unknown)}")
    keys = list(row)
    verb = "INSERT OR REPLACE" if replace else "INSERT"
    sql = f"{verb} INTO {table}({','.join(keys)}) VALUES({','.join('?' * len(keys))})"
    with conn:
        return conn.execute(sql, [row[k] for k in keys]).lastrowid


def export_csv(conn: sqlite3.Connection, table: str, out: str | Path) -> None:
    if not _columns(conn, table):
        raise ValueError(f"Table inconnue : {table}")
    rows = conn.execute(f"SELECT * FROM {table}").fetchall()
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(_columns(conn, table))
        w.writerows([tuple(r) for r in rows])

