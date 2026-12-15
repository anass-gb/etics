"""Préparation reproductible des jeux d'évaluation (splits officiels, échantillons bornés, seed fixé).

Usage : python -m eval.data   (télécharge ~240 Mo au plus, n'en conserve que quelques Mo)
"""
import json
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "eval" / "raw"
OUT = ROOT / "data" / "eval"
SEED = 42
HF = "https://huggingface.co/datasets"
# Ordre officiel (métadonnées ClassLabel du parquet) : Limitation of liability, Unilateral termination,
# Unilateral change, Content removal, Contract by using, Choice of law, Jurisdiction, Arbitration.
UNFAIR_LABELS = ["limitation_responsabilite", "resiliation_unilaterale", "modification_unilaterale",
                 "suppression_contenu", "acceptation_par_usage", "loi_applicable", "juridiction", "arbitrage"]
CIVIL_TRAIN_N = 30000


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sSL", "--fail", "--max-time", "900", "-o", str(dest), url], check=True)
    return dest


def unfair_tos() -> None:
    """LexGLUE unfair_tos : ordre des labels = ordre officiel LexGLUE (0 Limitation of liability … 7 Arbitration)."""
    for split in ("train", "validation", "test"):
        p = fetch(f"{HF}/coastalcph/lex_glue/resolve/refs%2Fconvert%2Fparquet/unfair_tos/{split}/0000.parquet",
                  RAW / f"unfair_tos_{split}.parquet")
        df = pd.read_parquet(p)
        df["labels"] = df["labels"].map(list)
        df.to_parquet(OUT / f"unfair_tos_{split}.parquet")


def civil_comments() -> None:
    """Civil Comments : validation et test officiels complets ; train = échantillon aléatoire (seed 42) du 1er
    fichier parquet officiel du split train (pas de mélange avec validation/test, donc pas de fuite)."""
    for split in ("validation", "test"):
        p = fetch(f"{HF}/google/civil_comments/resolve/refs%2Fconvert%2Fparquet/default/{split}/0000.parquet",
                  RAW / f"civil_{split}.parquet")
        pd.read_parquet(p, columns=["text", "toxicity"]).to_parquet(OUT / f"civil_{split}.parquet")
    p = fetch(f"{HF}/google/civil_comments/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
              RAW / "civil_train_0000.parquet")
    df = pd.read_parquet(p, columns=["text", "toxicity"]).sample(n=CIVIL_TRAIN_N, random_state=SEED)
    df.to_parquet(OUT / "civil_train.parquet")
    p.unlink()


def cuad() -> None:
    """CUAD : split officiel test (test.json de l'archive GitHub de The Atticus Project)."""
    z = fetch("https://github.com/TheAtticusProject/cuad/raw/main/data.zip", RAW / "cuad_data.zip")
    with zipfile.ZipFile(z) as f:
        data = json.loads(f.read("test.json"))
    rows = []
    for doc in data["data"]:
        for para in doc["paragraphs"]:
            for qa in para["qas"]:
                rows.append({"contract": doc["title"], "context": para["context"], "id": qa["id"],
                             "question": qa["question"], "answers": [a["text"] for a in qa["answers"]]})
    pd.DataFrame(rows).to_parquet(OUT / "cuad_test.parquet")
    z.unlink()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    unfair_tos()
    civil_comments()
    cuad()
    for p in sorted(OUT.glob("*.parquet")):
        print(p.name, len(pd.read_parquet(p)))
