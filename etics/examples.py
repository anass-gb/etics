"""Approche M7 dans le moteur : exemples annotés les plus proches (jeu d'ENTRAÎNEMENT LexGLUE unfair_tos) ajoutés
au message envoyé au LLM pour guider la détection des clauses abusives. Aucune donnée de validation ou de test."""
from pathlib import Path

import numpy as np
import pandas as pd

UNFAIR_TYPES = ["Limitation of liability", "Unilateral termination", "Unilateral change", "Content removal",
                "Contract by using", "Choice of law", "Jurisdiction", "Arbitration"]
HEADER = ("Exemples annotés les plus proches des passages (CGU en anglais, jeu d'entraînement LexGLUE unfair_tos). "
          "Ils servent de référence de jugement : ne pas les analyser ni les citer.\n")


class ExampleStore:
    def __init__(self, texts: list[str], labels: list[list[str]], vectors: np.ndarray, embed, k: int = 4,
                 max_examples: int = 60):
        self.texts, self.labels, self.vectors, self.embed = texts, labels, vectors, embed
        self.k, self.max_examples = k, max_examples

    def __call__(self, passages: list[str]) -> str:
        """k plus proches voisins de chaque passage, dédoublonnés, au plus `max_examples`."""
        nn = np.argsort(-(self.embed(passages) @ self.vectors.T), axis=1)[:, :self.k]
        idx = list(dict.fromkeys(nn.T.ravel().tolist()))[:self.max_examples]  # rang 1 de chaque passage d'abord
        return HEADER + "\n".join(
            f'- "{self.texts[i]}" -> ' + (", ".join(self.labels[i]) if self.labels[i] else "aucune clause abusive")
            for i in idx)


def from_unfair_tos(data_dir: Path, embed, **kw) -> ExampleStore | None:
    """Charge le split train (et ses embeddings en cache s'ils existent) ; None si le jeu n'est pas téléchargé."""
    path = data_dir / "unfair_tos_train.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    texts = df["text"].tolist()
    cache = data_dir / "emb" / f"unfair_train_{len(texts)}.npy"  # même cache que eval.common.embed_cached
    if cache.exists():
        vectors = np.load(cache)
    else:
        vectors = embed(texts)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
    labels = [[UNFAIR_TYPES[j] for j in lab] for lab in df["labels"]]
    return ExampleStore(texts, labels, vectors, embed, **kw)
