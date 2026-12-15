"""Point d'accès unique aux LLM (Gemini principal, Groq en secours), avec cache disque.

Les deux fournisseurs exposent une API compatible OpenAI : un seul client suffit.
"""
import hashlib
import json
import os
import re
from pathlib import Path

from openai import OpenAI

PROVIDERS = {
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_MODEL", "gemini-2.5-flash"),
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "GROQ_MODEL", "llama-3.3-70b-versatile"),
}


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, cache_dir: str | Path = "data/cache/llm", client_factory=OpenAI):
        names = [os.getenv("LLM_PROVIDER", "gemini"), os.getenv("LLM_FALLBACK", "groq")]
        self.backends = []
        for name in dict.fromkeys(names):
            if name not in PROVIDERS:
                raise LLMError(f"Fournisseur inconnu : {name}")
            key_var, base_url, model_var, default_model = PROVIDERS[name]
            if key := os.getenv(key_var):
                client = client_factory(api_key=key, base_url=base_url, max_retries=2, timeout=60)
                self.backends.append((name, os.getenv(model_var, default_model), client))
        self.cache_dir = Path(cache_dir)

    @property
    def available(self) -> bool:
        return bool(self.backends)

    def _cache_path(self, model: str, system: str, user: str, json_mode: bool) -> Path:
        key = hashlib.sha256(json.dumps([model, system, user, json_mode]).encode()).hexdigest()
        return self.cache_dir / f"{key}.json"

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        if not self.backends:
            raise LLMError("Aucune clé API : renseigner GEMINI_API_KEY ou GROQ_API_KEY dans .env")
        for _, model, _ in self.backends:
            if (p := self._cache_path(model, system, user, json_mode)).exists():
                return json.loads(p.read_text(encoding="utf-8"))["text"]
        errors = []
        for name, model, client in self.backends:
            try:
                resp = client.chat.completions.create(
                    model=model,
                    temperature=0,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    **({"response_format": {"type": "json_object"}} if json_mode else {}),
                )
                text = resp.choices[0].message.content or ""
            except Exception as e:
                errors.append(f"{name}: {e}")
                continue
            p = self._cache_path(model, system, user, json_mode)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"provider": name, "model": model, "text": text}, ensure_ascii=False), encoding="utf-8")
            return text
        raise LLMError("Tous les fournisseurs ont échoué : " + " | ".join(errors))

    def complete_json(self, system: str, user: str) -> dict:
        """Un seul appel pour plusieurs champs : le prompt demande un objet JSON regroupant toutes les réponses."""
        text = self.complete(system, user, json_mode=True)
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"Réponse non JSON : {text[:200]}") from e
        if not isinstance(data, dict):
            raise LLMError("La réponse JSON doit être un objet")
        return data
