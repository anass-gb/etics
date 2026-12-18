import numpy as np

from etics.examples import HEADER, ExampleStore
from etics.toxicity import detect
from tests.test_phase3 import CFG, FakeLLM


def fake_embed(texts):
    # Embeddings déterministes de test : présence de mots-clés.
    v = np.array([[("liable" in t) + 1e-3, ("terminate" in t) + 1e-3] for t in texts], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


STORE = ExampleStore(["We are not liable for damages.", "We may terminate your account.", "Welcome!"],
                     [["Limitation of liability"], ["Unilateral termination"], []],
                     fake_embed(["We are not liable", "We may terminate", "x"]), fake_embed, k=1)


def test_store_returns_nearest_labelled_examples_first():
    block = STORE(["the company is not liable", "it may terminate"])
    assert block.startswith(HEADER)
    lines = block[len(HEADER):].splitlines()
    assert "Limitation of liability" in lines[0] and "Unilateral termination" in lines[1] and len(lines) == 2


def test_detect_puts_examples_before_wrapped_document_only_when_given():
    chunks = [{"seq": 0, "page": 1, "text": "The company is not liable for any loss."}]
    llm = FakeLLM({"findings": []}, {"findings": []})
    detect(chunks, llm, "sys {doc_type}", "contrat", "en", CFG)
    detect(chunks, llm, "sys {doc_type}", "contrat", "en", CFG, examples=STORE)
    assert HEADER not in llm.prompts[0]
    assert llm.prompts[1].startswith(HEADER) and llm.prompts[1].endswith(llm.prompts[0])
