# Findings Map Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A head map with 10 zones inside `case.html`: what was marked where, what the zone does, what it may mean, how reliable.

**Architecture:** `build_case` gains per-finding zones and times; a new pure function turns case + result + regional view into a map model; `case_page.html` draws it as SVG. No detector, threshold or verdict changes.

**Tech Stack:** Python, YAML, inline SVG/JS (offline), pytest, Playwright.

**Spec:** `docs/superpowers/specs/2026-12-23-findings-map-design.md`

## Global Constraints

- Zones: `{frontal,central,temporal,parietal,occipital}_{L,R}`; electrodes from `layer3_features.regional.REGIONS`, odd number = L, even = R, `z` = midline.
- RU and UZ for every visible string; texts are unreviewed (`reviewed_by_doctor: false`).
- Zone colour = reliability of the most reliable finding there, never severity; `failed` is drawn as outline only.
- A side is never invented; generalised findings outline the whole head.
- Map only when the case is supported and not blocked (adult routine EEG).
- Caption, verbatim: «Зона — это электроды на коже головы, не точное место в мозге».
- Empty zone, verbatim: «Здесь ничего не отмечено — это не значит, что зона здорова».
- The page never says a zone's function is damaged or that the finding causes a symptom.
- Offline, no horizontal scroll at 390 px; data embedded with `<` escaped.
- Plan decision refining the spec: mains interference alone does not make a zone «судить нельзя» (detectors run after the notch filter); missing, flat, artefact and high-frequency noise do.

## Review Focus

1. A zone none of whose electrodes were recorded: says «нет электродов», not «ничего не отмечено».
2. Findings on different sides and lobes of one code (frontal left + temporal right): no cross-product zones (frontal right).
3. Midline-only electrodes (Fz, Cz, Pz): no left/right claim without saying «по средней линии».
4. No regional view (plotting failed): map still drawn, «судить нельзя» absent, no curve links.
5. Hundreds of events of one finding: time strip capped, page stays short.

---

### Task 1: Zones in the case model and zone texts

**Files:**
- Modify: `src/neurolens/outputs/case_model.py`, `src/neurolens/outputs/case_dictionary.py`
- Create: `configs/zone_functions_v1.yaml`
- Test: `tests/test_case_zones.py`

**Interfaces:**
- Produces: each item of `case["findings"]` and `case["minor"]` has `zones: list[str]` (e.g. `"central_L"`), `midline: list[str]` (region names), `whole_head: bool`, `times: list[float]` (sorted event starts, at most 200, empty when `whole_record`).
- Produces: `load_zones() -> dict` = `{"reviewed_by_doctor": False, "zones": {zone_id: {"name": {ru,uz}, "does": {ru,uz}}}}`.

- [ ] **Step 1: Failing tests** (reuse `event`, `case` from `tests/test_case_model.py`)

```python
def test_zones_follow_the_electrodes_without_cross_products(configs):
    f = case(configs, events=[event(ch=("F3",)), event(ch=("T4",))])["findings"]
    assert sorted(z for x in f for z in x["zones"]) == ["frontal_L", "temporal_R"]

def test_generalised_and_midline_get_no_side(configs):
    g = case(configs, events=[event("grda", ch=("F3", "C4"), group="periodic", lat="generalized")])["findings"][0]
    assert g["whole_head"] and g["zones"] == []
    m = case(configs, events=[event(ch=("Cz",))])["findings"][0]
    assert m["zones"] == [] and m["midline"] == ["central"] and not m["whole_head"]

def test_times_are_capped(configs):
    f = case(configs, events=[event(t=float(i)) for i in range(500)])["findings"][0]
    assert len(f["times"]) == 200 and f["n"] == 500

def test_every_zone_has_both_languages():
    z = load_zones()["zones"]
    assert len(z) == 10 and all(z[k][f][lang] for k in z for f in ("name", "does") for lang in ("ru", "uz"))
    assert "доминантн" in z["temporal_L"]["does"]["ru"]
```

- [ ] **Step 2:** `python -m pytest -q -p no:warnings tests/test_case_zones.py` → FAIL (`KeyError: 'zones'`).
- [ ] **Step 3:** Implement. Zones come from `_event_regions(event_channels(e))` over the group's events, skipped for events with `lateralization == "generalized"`. YAML texts: one or two plain sentences per zone; left/right speech functions say «у большинства людей (доминантное полушарие)».
- [ ] **Step 4:** Same command → PASS; also `tests/test_case_model.py`.
- [ ] **Step 5:** Commit `Findings map: zones per finding and zone texts`.

### Task 2: Map model

**Files:**
- Create: `src/neurolens/outputs/findings_map.py`
- Test: `tests/test_findings_map.py`

**Interfaces:**
- Consumes: Task 1 fields; `view["series"]["channels"]`, `view["qual"]` (`channels`, `codes`, `share`), `result_json["clinico_eeg"]["rows"]` (`symptom`, `expected_regions`, `expected_sides`), `result_json["recording"]["duration_s"]`.
- Produces: `build_map(case: Mapping, result_json: Mapping, view: Mapping | None, zones: Mapping) -> dict | None` with keys `zones` (10 items: `id`, `name`, `does`, `state` in `"found"|"empty"|"unjudged"|"no_electrodes"`, `level` in reliability names or None, `findings` = indexes into `items`, `expected` = symptom strings), `items` (main findings then minor, each the case finding plus `minor: bool`), `whole_head`, `unplaced` (indexes), `duration_s`. `None` when not supported or blocked.

- [ ] **Step 1: Failing tests** (helpers `event`, `case`, `result` as above; `view(channels, share)` builds the two view keys)

```python
def test_level_is_the_most_reliable_finding(map_of):
    z = map_of([event("spike", ch=("C3",)), event("focal_slowing", ch=("C3",), group="background")])["zones_by_id"]["central_L"]
    assert z["state"] == "found" and z["level"] == "not_checked"

def test_minor_findings_are_listed_but_do_not_colour(map_of):
    z = map_of([event(ch=("C3",), conf=0.1)])["zones_by_id"]["central_L"]
    assert z["level"] is None and len(z["findings"]) == 1

def test_no_electrodes_and_unjudged(map_of):
    m = map_of([], channels=["C3", "C4", "P3", "P4"], bad={"C3": {"artifact": 0.9}, "P3": {"mains": 1.0}})["zones_by_id"]
    assert m["frontal_L"]["state"] == "no_electrodes"
    assert m["central_L"]["state"] == "unjudged" and m["parietal_L"]["state"] == "empty"

def test_expected_from_symptoms_marks_both_sides_when_unknown(map_of):
    rows = [{"symptom": "x", "expected_regions": ["occipital"], "expected_sides": None}]
    m = map_of([], rows=rows)["zones_by_id"]
    assert m["occipital_L"]["expected"] == ["x"] == m["occipital_R"]["expected"]

def test_without_view_nothing_is_called_unjudged(map_of):
    m = map_of([], view=None)["zones_by_id"]
    assert {z["state"] for z in m.values()} == {"empty"}

def test_child_has_no_map(map_of):
    assert map_of([], age=9) is None
```

`map_of` is a fixture in the test file returning `build_map(...)` plus `zones_by_id`.

- [ ] **Step 2:** Run → FAIL (module missing).
- [ ] **Step 3:** Implement. Zone state order: `no_electrodes`, then `found`, then `unjudged`, else `empty`. `unjudged`: every recorded electrode of the zone has `missing+flat+artifact+hf` share > 0.5. `level` rank: checked > partial > not_checked > failed, main findings only; midline findings are attached to both halves of the region but set no `level`.
- [ ] **Step 4:** Run → PASS. **Step 5:** Commit `Findings map: map model`.

### Task 3: Draw the map on the case page

**Files:**
- Modify: `src/neurolens/outputs/case_page.py` (`write_case` sets `case["map"] = build_map(case, result_json, view, load_zones())` after curve links), `src/neurolens/outputs/case_page.html`
- Test: `tests/test_case_page.py`, `scripts/check_findings_map.js` (Playwright)

**Interfaces:**
- Consumes: `case["map"]` from Task 2.
- Produces: in the DOM, `#map` (after the verdict block), `[data-zone="<id>"]` shapes with `data-state` and `data-level`, `#zone` panel, `#times` strip.

- [ ] **Step 1: Failing tests**

```python
def test_page_carries_the_map(demo_edf, configs, tmp_path):
    html = _run(demo_edf, configs, tmp_path)["case"].read_text(encoding="utf-8")
    assert '"map": {"zones"' in html and "Зона — это электроды на коже головы" in html
    assert "это не значит, что зона здорова" in html
```

and `scripts/check_findings_map.js <case.html>`: at 390 and 1280 px asserts 10 `[data-zone]`, click on a zone fills `#zone`, RU/UZ switch keeps the selection, `scrollWidth <= viewport`, no console errors; exit code 1 on failure.

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Top-view head, nose up, patient's left on the screen's left, labelled «Л»/«П». Fill by level (checked, partial, not_checked), outline only for failed, hatch for unjudged, dashed grey for no electrodes, ○ for expected, ● for findings; whole-head findings outline the head. Panel per zone: name, «что здесь», each finding's title, plain, not_means, reliability, curve link; midline ones labelled «по средней линии»; minor ones labelled as weak. Selecting a finding highlights its zones and its dots on `#times`. All text via `textContent`.
- [ ] **Step 4:** pytest → PASS; run `check_findings_map.js` on a fresh `analyze` of the adult synthetic recording and view both screenshots.
- [ ] **Step 5:** Commit `Findings map: drawn on the case page`.

### Task 4: Review sheet, comprehension test, records

**Files:**
- Modify: `scripts/dictionary_review_sheet.py`, `docs/case_dictionary_review.docx`, `docs/case_page_test_ru.md`, `DECISIONS.md` (D195)
- Test: `tests/test_dictionary_review_sheet.py`

**Interfaces:**
- Consumes: `load_zones()`.

- [ ] **Step 1:** Extend the sheet test: every zone's `name` and `does` in RU and UZ appears in the tables. Run → FAIL.
- [ ] **Step 2:** Add a «Зоны головы» table (same columns) before the questions; regenerate the docx. Run → PASS.
- [ ] **Step 3:** Comprehension test: add question «где это?», pass = at least 80 % correct over four questions and zero «это диагноз». D195: the map, the mains decision, what is not verified.
- [ ] **Step 4:** Full suite `python -m pytest -q -p no:warnings` → exit 0.
- [ ] **Step 5:** Commit `Findings map: review sheet, comprehension question, D195`; push.
