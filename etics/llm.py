"""Point d'accès unique aux LLM (Gemini principal, Groq en secours), avec cache disque.

Les deux fournisseurs exposent une API compatible OpenAI : un seul client suffit.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

TRANSIENT = (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError)

PROVIDERS = {
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_MODEL", "gemini-2.5-flash"),
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "GROQ_MODEL", "llama-3.3-70b-versatile"),
}


class LLMError(RuntimeError):
    pass


class _Transient(Exception):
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
                client = client_factory(api_key=key, base_url=base_url, max_retries=3, timeout=120)
                self.backends.append((name, os.getenv(model_var, default_model), client))
        self.cache_dir = Path(cache_dir)
        self.min_interval = float(os.getenv("LLM_MIN_INTERVAL", "6.5"))
        self._last_call = 0.0
        self.calls = 0
        self.last: dict = {}
        self.rounds = int(os.getenv("LLM_ROUNDS", "3"))
        self.backoff = float(os.getenv("LLM_BACKOFF", "30"))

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
                hit = json.loads(p.read_text(encoding="utf-8"))
                self.last = {"cached": True, "model": hit["model"], "latency": hit.get("latency"), **hit.get("usage", {})}
                return hit["text"]
        errors = []
        for attempt in range(self.rounds):
            if attempt:
                time.sleep(self.backoff * attempt)
            try:
                return self._call_backends(system, user, json_mode, errors)
            except _Transient:
                continue
        raise LLMError("Tous les fournisseurs ont échoué : " + " | ".join(errors[-4:]))

    def _call_backends(self, system: str, user: str, json_mode: bool, errors: list[str]) -> str:
        transient = False
        for name, model, client in self.backends:
            time.sleep(max(0.0, self._last_call + self.min_interval - time.monotonic()))
            self._last_call = time.monotonic()
            self.calls += 1
            t0 = time.monotonic()
            try:
                resp = client.chat.completions.create(
                    model=model,
                    temperature=0,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    **({"response_format": {"type": "json_object"}} if json_mode else {}),
                )
                text = resp.choices[0].message.content or ""
            except RateLimitError as e:
                errors.append(f"{name}: quota API atteint ({str(e)[:160]})")
                transient = True
                continue
            except TRANSIENT as e:
                errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
                transient = True
                continue
            except Exception as e:
                errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
                continue
            u = getattr(resp, "usage", None)
            usage = {"prompt_tokens": getattr(u, "prompt_tokens", None), "completion_tokens": getattr(u, "completion_tokens", None)}
            latency = round(time.monotonic() - t0, 3)
            self.last = {"cached": False, "model": model, "latency": latency, **usage}
            p = self._cache_path(model, system, user, json_mode)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"provider": name, "model": model, "text": text, "usage": usage, "latency": latency},
                                    ensure_ascii=False), encoding="utf-8")
            return text
        if transient:
            raise _Transient()
        raise LLMError("Tous les fournisseurs ont échoué : " + " | ".join(errors[-4:]))

    def complete_json(self, system: str, user: str) -> dict:
        """Un seul appel pour plusieurs champs : le prompt demande un objet JSON regroupant toutes les réponses."""
        for retry in (False, True):
            prompt = user + ("\n\nRéponds avec un JSON strictement valide." if retry else "")
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", self.complete(system, prompt, json_mode=True).strip())
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass
            for _, model, _ in self.backends:
                self._cache_path(model, system, prompt, True).unlink(missing_ok=True)
        raise LLMError(f"Réponse non JSON après nouvel essai : {text[:200]}")
