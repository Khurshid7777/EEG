"""Increment 172: discharge candidates the rules call doubtful are places to look, not findings."""
from neurolens.layer6_interpret.deterministic_provider import impression_text

from test_case_model import case, event
from test_findings_map import map_of  # noqa: F401 - fixture


def doubtful(**kw):
    """A candidate of the threshold detector that the rules do not call pathologic: no recurrence, no high score."""
    return {**event(**kw), "metadata": {}}


def test_a_doubtful_discharge_is_a_place_to_look_not_a_finding(configs):
    c = case(configs, events=[doubtful(), event("focal_slowing", group="background", ch=("T4",))])
    assert [f["code"] for f in c["findings"]] == ["focal_slowing"] and c["minor"] == []
    assert [(f["code"], f["n"], f["side"]) for f in c["places"]] == [("spike", 1, "L")]


def test_a_discharge_the_rules_call_pathologic_stays_a_finding(configs):
    c = case(configs, events=[event(), doubtful(t=40.0)])
    assert [(f["code"], f["n"]) for f in c["findings"]] == [("spike", 1)]
    assert [(f["code"], f["n"]) for f in c["places"]] == [("spike", 1)]


def test_with_places_only_the_page_says_so_and_not_healthy(configs):
    note = case(configs, events=[doubtful()])["empty_note"]
    assert "места, которые стоит посмотреть" in note["ru"] and "не то же самое, что «здоров»" in note["ru"]
    assert "worth a look" in note["en"] and note["uz"]


def test_places_are_not_drawn_on_the_brain(map_of):
    m = map_of([doubtful(ch=("C3",)), event("focal_slowing", ch=("T4",), group="background")])
    assert [i["code"] for i in m["items"]] == ["focal_slowing"] and m["zones_by_id"]["central_L"]["findings"] == []


def test_the_conclusion_does_not_name_a_doubtful_discharge():
    def node(code, physiology="uncertain"):
        return {"kind": "event", "event_code": code, "physiology": physiology, "label_ru": "Метка " + code, "label_uz": code, "label_en": code}

    only = impression_text([node("spike")])
    assert only.ru == "Заключение: явных патологических паттернов не выделено (в пределах анализа)."
    both = impression_text([node("spike"), node("ictal_ml")])
    assert "Метка ictal_ml" in both.ru and "Метка spike" not in both.ru
    assert "Метка spike" in impression_text([node("spike", "pathologic")]).ru
