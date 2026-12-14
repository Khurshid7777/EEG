"""Free-text handling of the privacy layer (increment 133)."""
from neurolens.api import deid


def test_scrub_text_masks_machine_identifiers():
    t = deid.scrub_text("Иванов, тел +998 90 123-45-67, dr@clinic.uz, родился 01.02.1980, судороги")
    assert "998" not in t and "@" not in t and "1980" not in t and "[номер]" in t and "[e-mail]" in t and "[дата]" in t
    assert "судороги" in t and deid.scrub_text(None) is None and deid.scrub_text("") == ""
    assert deid.scrub_text("возраст 44 года, 3 приступа") == "возраст 44 года, 3 приступа"


def test_scrub_context_cloud_default_drops_free_text(monkeypatch):
    monkeypatch.delenv("NEUROLENS_LLM_FREE_TEXT", raising=False)
    ctx = {"clinical_question": "Иванов 998901234567 судороги", "symptoms": ["головная боль, тел 998901234567"], "sedatives": ["propofol"], "prior_eeg_id": "A-12345"}
    c = deid.scrub_context(ctx, for_cloud=True)
    assert "Иванов" not in c["clinical_question"] and c["symptoms"] == [] and c["sedatives"] == ["propofol"]
    assert c["prior_eeg_id"] != "A-12345" and len(c["prior_eeg_id"]) == 16
    assert ctx["clinical_question"].startswith("Иванов")          # the input is not modified
    monkeypatch.setenv("NEUROLENS_LLM_FREE_TEXT", "1")
    c2 = deid.scrub_context(ctx, for_cloud=True)
    assert "998901234567" not in c2["clinical_question"] and "судороги" in c2["clinical_question"] and c2["symptoms"]


def test_deidentify_result_masks_context_and_filename():
    r = {"recording": {"provenance": {"source_file": "Ivanov_Ivan_1980.edf"}, "context": {"clinical_question": "тел 998901234567", "symptoms": []}}}
    out, sid = deid.deidentify_result(r)
    assert out["recording"]["provenance"]["source_file"] is None and "998901234567" not in str(out) and sid == out["subject_id"]
    assert "998901234567" in str(r)                            # original untouched
    assert isinstance(deid.salt_is_default(), bool)


def test_anthropic_payload_has_no_free_text(monkeypatch):
    import sys
    import types

    seen = {}

    class FakeMsgs:
        def create(self, **kw):
            seen["content"] = kw["messages"][0]["content"]
            raise RuntimeError("stop after capture")

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=lambda: types.SimpleNamespace(messages=FakeMsgs())))
    monkeypatch.delenv("NEUROLENS_LLM_FREE_TEXT", raising=False)
    from neurolens.layer6_interpret.anthropic_provider import AnthropicProvider
    data = types.SimpleNamespace(mode=types.SimpleNamespace(value="A"), patient={}, context={"clinical_question": "Иванов 998901234567", "symptoms": ["x"]}, background={}, events=[],
                                 causal_nodes=[], causal_edges=[], critical_flags=[], implausible_flags=[], allowed_grounding_keys=[])
    try:
        AnthropicProvider()._generate_api(data)
    except RuntimeError:
        pass
    assert "Иванов" not in seen["content"] and "998901234567" not in seen["content"]
    monkeypatch.setenv("NEUROLENS_LLM_FREE_TEXT", "1")
    try:
        AnthropicProvider()._generate_api(data)
    except RuntimeError:
        pass
    assert "Иванов" in seen["content"] and "998901234567" not in seen["content"]      # opt-in: text goes, machine identifiers still masked
