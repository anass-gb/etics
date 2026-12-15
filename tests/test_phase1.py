from types import SimpleNamespace

import pytest
from openai import InternalServerError

from etics import db
from etics.config import load_config
from etics.llm import LLM, LLMError
from etics.schema import Axis, Evidence, Finding, Verdict
from etics.toxicity import aggregate

CFG = {"finding_threshold": 0.5, "min_coverage": 0.8, "blocking_axes": ["toxicite_ethique", "abus_juridique"]}


class FakeClient:
    """Mock du client OpenAI (tests uniquement)."""

    calls = []

    def __init__(self, api_key, base_url, **_):
        self.base_url, self.fail = base_url, api_key == "bad"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    script = []

    def create(self, model, messages, **kw):
        FakeClient.calls.append((self.base_url, model, kw))
        if self.fail:
            raise ConnectionError("quota")
        out = FakeClient.script.pop(0) if FakeClient.script else '```json\n{"a": 1}\n```'
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out))])


@pytest.fixture
def env(monkeypatch, tmp_path):
    FakeClient.calls, FakeClient.script = [], []
    monkeypatch.setenv("LLM_MIN_INTERVAL", "0")
    monkeypatch.setenv("LLM_BACKOFF", "0")
    for k in ["LLM_PROVIDER", "LLM_FALLBACK", "GEMINI_API_KEY", "GROQ_API_KEY"]:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch, tmp_path


def test_llm_without_key_raises(env):
    _, tmp = env
    llm = LLM(tmp, client_factory=FakeClient)
    assert not llm.available
    with pytest.raises(LLMError):
        llm.complete("s", "u")


def test_llm_json_and_cache(env):
    mp, tmp = env
    mp.setenv("GEMINI_API_KEY", "k")
    llm = LLM(tmp, client_factory=FakeClient)
    assert llm.complete_json("s", "u") == {"a": 1}
    assert llm.complete_json("s", "u") == {"a": 1}
    assert len(FakeClient.calls) == 1
    assert "generativelanguage" in FakeClient.calls[0][0]
    assert FakeClient.calls[0][2]["response_format"] == {"type": "json_object"}


def test_llm_falls_back_to_groq(env):
    mp, tmp = env
    mp.setenv("GEMINI_API_KEY", "bad")
    mp.setenv("GROQ_API_KEY", "k")
    assert LLM(tmp, client_factory=FakeClient).complete("s", "u").startswith("```")
    assert [c[0] for c in FakeClient.calls] == [
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "https://api.groq.com/openai/v1",
    ]


def test_llm_all_fail(env):
    mp, tmp = env
    mp.setenv("GEMINI_API_KEY", "bad")
    with pytest.raises(LLMError, match="gemini: ConnectionError: quota"):
        LLM(tmp, client_factory=FakeClient).complete("s", "u")


def f(axis, score, quote="clause X"):
    return Finding(axis=axis, category="c", score=score, evidence=Evidence(page=1, quote=quote))


def test_verdict_toxic_on_legal_abuse():
    r = aggregate([f(Axis.LEGAL_ABUSE, 0.9)], coverage=1.0, cfg=CFG)
    assert r.verdict == Verdict.TOXIC


def test_complexity_alone_is_not_toxic():
    r = aggregate([f(Axis.COMPLEXITY, 0.9)], coverage=1.0, cfg=CFG)
    assert r.verdict == Verdict.NON_TOXIC
    assert next(a for a in r.axes if a.axis == Axis.COMPLEXITY).verdict == Verdict.TOXIC


def test_insufficient_evidence_is_undetermined():
    assert aggregate([], coverage=0.5, cfg=CFG).verdict == Verdict.UNDETERMINED
    assert aggregate([f(Axis.ETHICAL, 0.9, quote=" ")], coverage=0.5, cfg=CFG).verdict == Verdict.UNDETERMINED


def test_clean_full_coverage_is_non_toxic():
    assert aggregate([f(Axis.ETHICAL, 0.2)], coverage=1.0, cfg=CFG).verdict == Verdict.NON_TOXIC


def test_db_insert_validates_and_exports(tmp_path):
    conn = db.connect(":memory:")
    doc = db.insert(conn, "document", {"file_name": "a.pdf", "sha256": "x"})
    db.insert(conn, "toxicity", {"document_id": doc, "axis": "abus_juridique", "verdict": "toxique"})
    with pytest.raises(ValueError):
        db.insert(conn, "document", {"file_name": "b", "evil; DROP TABLE document": 1})
    with pytest.raises(ValueError):
        db.insert(conn, "nope", {"a": 1})
    out = tmp_path / "t.csv"
    db.export_csv(conn, "toxicity", out)
    assert out.read_text().splitlines()[0] == "document_id,axis,score,verdict,model"


def test_config_loads():
    assert load_config()["toxicity"]["blocking_axes"] == ["toxicite_ethique", "abus_juridique"]


def server_error():
    err = InternalServerError.__new__(InternalServerError)
    Exception.__init__(err, "503 surcharge")
    return err


def test_llm_retries_transient_errors(env):
    mp, tmp = env
    mp.setenv("GEMINI_API_KEY", "k")
    FakeClient.script = [server_error(), server_error()]
    assert LLM(tmp, client_factory=FakeClient).complete_json("s", "u") == {"a": 1}
    assert len(FakeClient.calls) == 3


def test_llm_invalid_json_is_retried_not_cached(env):
    mp, tmp = env
    mp.setenv("GEMINI_API_KEY", "k")
    FakeClient.script = ['{"a": 1} {"b"', '{"ok": true}']
    llm = LLM(tmp, client_factory=FakeClient)
    assert llm.complete_json("s", "u") == {"ok": True}
    FakeClient.script = ['{"again": 1}']
    assert llm.complete_json("s", "u") == {"again": 1}
