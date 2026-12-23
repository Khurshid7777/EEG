# 3D-мозг, доказанная связь с ЭЭГ и пробы навыков — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** на «Странице случая» — вращающийся усреднённый мозг с центрами по атласу, пробы навыков и сопоставление с ЭЭГ только там, где связь центра с ЭЭГ подтвердилась на данных.

**Architecture:** сначала пре-регистрация и проверка на открытых записях, результат в `docs/center_evidence.json`. Страница читает статусы центров из `configs/cortex_centers_v1.yaml`; тест не даёт статусу разойтись с результатом. Модель на Python заранее решает, что писать при «нарушено» и «сохранено»; браузер только хранит отметки и показывает готовый вывод.

**Tech Stack:** Python, numpy, scipy, mne (скрипты), WebGL2 без библиотек, Playwright (проверка).

**Spec:** `docs/superpowers/specs/2026-12-23-cortex-exam-design.md` (редакция 2)

## Global Constraints

- Пре-регистрация коммитится и пушится **до** скачивания сигналов; критерии после результата не меняются, отклонения — датированные поправки.
- Критерий для центра: ≥70% людей и нижняя граница 95% ДИ (Уилсон) >50%; для движений дополнительно разница сторон в центральной паре больше, чем в четырёх других.
- Сопоставление только для проб центров со статусом `confirmed`.
- Подпись всегда видна: «Усреднённый мозг; это не МРТ пациента и не место источника на ЭЭГ».
- Отметки проб только в браузере, ключ — номер этой страницы; имя пациента не вводится; ничего не отправляется; сеть странице не нужна.
- «Всё сохранено» не пишется, пока есть «не проверено».
- Только взрослая рутинная ЭЭГ; RU и UZ; тексты `reviewed_by_doctor: false`.
- Весь текст через `textContent`; `configs/ml.yaml` не трогать; модельных имён в файлах нет; PR не создавать.

## Review Focus

1. Две страницы разных больных в одном браузере: отметки не смешиваются (Task 5).
2. `localStorage` недоступен: страница работает и пишет, что отметки не сохранятся (Task 5).
3. Нет WebGL или контекст потерян: видна плоская схема, пробы доступны (Task 4).
4. Левша или рука неизвестна: речевые пробы у левши есть и справа; при неизвестной руке пишется, что принята правая (Task 3).
5. Ребёнок или заблокированное заключение: ни мозга, ни проб, ни веса мозга в файле (Task 4).

---

### Task 1: Пре-регистрация и расчёт связи центра с ЭЭГ

**Files:** Create `docs/preregistration_center_evidence.md`, `scripts/center_evidence.py`; Test `tests/test_center_evidence.py` (импорт скрипта через `importlib` по пути).

**Interfaces — Produces:**
- `wilson(k: int, n: int) -> tuple[float, float]`
- `zone_means(per_channel: dict[str, float]) -> dict[str, float]` — среднее по электродам пяти областей `REGIONS`
- `motor_subject(epochs, fs, hands, channels) -> dict[str, float]` — для пар C3/C4, F3/F4, T3/T4, P3/P4, O1/O2 индекс `(L−R)` от `mean logP(правая) − mean logP(левая)`, 8–30 Гц; ожидание для C3/C4 отрицательное
- `visual_subject(open_, closed, fs, channels) -> dict[str, float]` — по зонам `logP8–13(закрыты) − logP8–13(открыты)`
- `auditory_subject(epochs, fs, t0, channels) -> dict[str, float]` — по зонам среднее `|амплитуда|` 80–120 мс, база −100…0 мс
- `assess(rows) -> dict` с ключами `movement`, `vision`, `hearing`: `{n, k, share, ci, passed, excluded}`, у движений ещё `pairs` (односторонний парный Уилкоксон, центральная против каждой из четырёх пар, поправка Холма, p<0.05)
- CLI: `python scripts/center_evidence.py run OUT.jsonl --workers 4`, `… assess OUT.jsonl docs/center_evidence.json`

- [ ] **Step 1: Тесты на синтетике.** `test_wilson`: `wilson(10,13)[0] < .5 < wilson(11,13)[0]`. `test_motor_sign`: шум, где 8–30 Гц у C3 вдвое слабее при правой руке, а у C4 при левой → `motor_subject(...)["central"] < 0`, `abs(frontal) < abs(central)`. `test_motor_null`: одинаковый шум, 200 «людей» → доля верных сторон 0.4–0.6. `test_visual_max`: альфа добавлена только на O1/O2 → максимум `occipital`. `test_auditory_vertex`: пик 100 мс на Cz → максимум не `temporal`. `test_assess_needs_both`: 70% при n=10 → `passed is False`; центральная пара не больше остальных → `movement.passed is False`.
- [ ] **Step 2:** `python -m pytest tests/test_center_evidence.py` → FAIL (нет модуля).
- [ ] **Step 3: Реализовать функции и CLI.** Общий порядок: 19 электродов 10–20, фильтр 1–40 Гц, средний референт по этим 19, эпохи с размахом >150 мкВ отброшены. Движения: R03, R07, R11, окно 0.5–3.5 с после T1 (левая) и T2 (правая). Зрение: R01, R02, окна 2 с. Звук: ds003061, первая сессия, только `standard`. Скачивание по одному человеку во временную папку, строка JSON на человека, повторный запуск продолжает.
- [ ] **Step 4:** те же тесты → PASS.
- [ ] **Step 5: Пре-регистрация.** Всё из Step 3 плюс: исключения по правилу, а не по списку (частота ≠160 Гц, нет одного из файлов, <10 чистых эпох на каждую руку, <20 с чистого сигнала, <100 звуков); при n=13 для звука нужно ≥11 человек; вывод для движений относится ко **всей центральной зоне** — под C3/C4 ближе всего постцентральная извилина, и ЭЭГ не отделяет её от прецентральной; уже известное (инкремент 41, ожидание по звуку); действие при каждом исходе.
- [ ] **Step 6:** коммит и push `Pre-register the centre-to-EEG check`. Только после этого Task 2.

### Task 2: Запуск и запись результата

**Files:** Create `docs/center_evidence.jsonl`, `docs/center_evidence.json`, `docs/center_evidence_report.md`, `configs/cortex_centers_v1.yaml`; Modify `DECISIONS.md` (D197); Test `tests/test_cortex_centers.py`.

**Interfaces — Produces:** `cortex_centers_v1.yaml`: `reviewed_by_doctor`, `centers.{movement,sensation,vision,hearing,broca,wernicke,prefrontal,spatial}` = `{name{ru,uz}, does{ru,uz}, gyri[], sides[], zones[], status, note{ru,uz}, evidence{n,k,share,ci,report}|null}`; `status ∈ confirmed|not_confirmed|anatomy_only`. `case_dictionary.load_centers() -> dict`.

- [ ] **Step 1: Тест** `test_status_follows_evidence`: для трёх проверенных центров `status == "confirmed"` ровно когда `passed` в JSON, и числа совпадают; остальные пять — `anatomy_only`, `evidence is None`.
- [ ] **Step 2:** запуск на 109 + 13 людях в фоне; число ошибок и исключений — в отчёт.
- [ ] **Step 3:** `assess`; отчёт с таблицей, всеми пятью зонами и парами, исключениями и ограничениями; отрицательные результаты в той же таблице.
- [ ] **Step 4:** YAML по результату; тест → PASS; D197; коммит, push. Сообщить пользователю результат до страницы.

### Task 3: Мозг из атласа, пробы и модель

**Files:** Create `scripts/build_brain_asset.py`, `src/neurolens/outputs/brain_mesh.json`, `src/neurolens/outputs/BRAIN_LICENSES.txt` (FreeSurfer целиком, ENIGMA BSD-3, nilearn BSD-3), `configs/bedside_tests_v1.yaml`, `src/neurolens/outputs/cortex.py`; Modify `case_dictionary.py`, `case_page.py`, `pyproject.toml` (package-data); Test `tests/test_brain_mesh.py`, `tests/test_cortex.py`.

**Interfaces:**
- Consumes: `load_centers()`, `case["map"]` из `build_map`.
- Produces: `brain_mesh.json` = `{p,f,s,z,c (base64), labels, electrodes}` — оси: левая сторона пациента `+x`, вверх `+y`, нос `+z`; `z`: `индекс области*2 + (0 левая|1 правая)`, 10 — вне зон.
- `load_bedside() -> dict`; проба = `{id, center, zones[], do{ru,uz}, normal{ru,uz}, left_handed_zones[]}`.
- `build_cortex(case_map, centers, bedside) -> dict` = `{centers, tests:[{…, zone, linked: bool, if_impaired, if_preserved}], reviewed_by_doctor}`. Ключи выводов: `match`, `unreliable`, `silent`, `kept`, `kept_silent`, `not_linked`.

- [ ] **Step 1: Тесты мозга.** 20484 точки, 40960 треугольников; все 19 электродов — большинство из 25 ближайших точек в своей области из `REGIONS`; `F7.x > 0 > F8.x`, `Fz.z > Pz.z`; Брока и Вернике только слева.
- [ ] **Step 2: Тесты модели**, по одному на строку таблицы: надёжная отметка в зоне → `match`/`kept`; только `failed` или только слабая → `unreliable`/`kept`; пусто, «судить нельзя» и нет электродов → `silent`/`kept_silent`; центр не `confirmed` → `not_linked` в обоих; отметка только по средней линии или по всей голове → `silent`, не `match`; `handedness="left"` → речевые пробы и справа; пробы центральной зоны слева называют **правую** руку, и наоборот; в каждой зоне 2–4 пробы; RU и UZ заполнены.
- [ ] **Step 3:** запустить → FAIL.
- [ ] **Step 4: Реализовать.** Основа для сборки — черновик `build_real.py`; исходники скачиваются в отдельную папку, путь — аргумент скрипта. Пробы свои, без лицензированных шкал.
- [ ] **Step 5:** тесты → PASS; коммит, push.

### Task 4: 3D-мозг на странице

**Files:** Create `src/neurolens/outputs/brain3d.js`, `scripts/check_brain3d.js`; Modify `case_page.html`, `case_page.py` (`case["cortex"]`, сетка и JS вставляются только при `case["map"]`), `pyproject.toml`; Test `tests/test_case_page.py`.

**Interfaces:**
- Consumes: `brain_mesh.json`, `C.cortex`, `C.map`.
- Produces: `drawBrain(root, {mode, selected, onSelect, lang}) -> {select(zone), setMode(m)} | null` (null без WebGL2); DOM `#brain`, `[data-view]`, `[data-mode="anatomy|eeg"]`, `#flat`; выбор зоны общий с плоской картой (`zsel`).

- [ ] **Step 1: Тест Python:** ребёнок и заблокированное заключение → в `case.html` нет ни сетки, ни `#brain`; взрослый → есть, без `http://`, `https://` и `src=`, размер <1.5 МБ.
- [ ] **Step 2: Проверка в браузере** (390 и 1280 px, параллельно, до минуты): лево/право для пяти видов по F7/F8, C3/C4, O1/O2; клик выбирает ту же зону, что плоская карта; зона с отметкой в режиме «Отметки ЭЭГ» отличается цветом, в «Анатомии» нет; `getContext → null` и `webglcontextlost` → плоская схема; `prefers-reduced-motion` → нет вращения; печать → плоская схема; нет горизонтальной прокрутки и ошибок консоли; переключение RU/UZ сохраняет выбор.
- [ ] **Step 3:** обе → FAIL.
- [ ] **Step 4: Реализовать** из черновика `real.html`. Цвета надёжности и штриховка — те же, что в плоской карте; `●`, `┆`, `○` — подписями поверх. Знак статуса у каждого центра. Подписи не накладываются: при пересечении прячется менее близкая к зрителю. Кадры рисуются только при вращении или изменении.
- [ ] **Step 5:** обе → PASS; посмотреть снимки глазами; коммит, push.

### Task 5: Отметки, сопоставление, сводка, печать

**Files:** Modify `case_page.html`, `case_page.py` (`case["page_id"] = uuid4().hex` при каждой записи); Create `scripts/check_bedside.js`; Test `tests/test_case_page.py`.

**Interfaces — Consumes:** `C.cortex.tests[*].if_impaired/if_preserved`, `C.page_id`. **Produces:** ключ `neurolens:<page_id>`; DOM `[data-test]`, `[data-mark="preserved|impaired|untested"]`, `#exam-summary`, `#exam-clear`.

- [ ] **Step 1: Тест Python:** две записи одного результата дают разные `page_id`.
- [ ] **Step 2: Проверка в браузере:** отметка переживает перезагрузку; на второй странице её нет; «Стереть отметки» спрашивает и стирает только эту страницу; `localStorage` бросает ошибку → отметки работают, видна строка «не сохранятся после закрытия»; каждый ключ вывода даёт текст из спецификации; одна «не проверено» → в сводке нет «Всё сохранено»; отдельно перечислены находки всей головы и средней линии; в печати видны сводка и отметки.
- [ ] **Step 3:** обе → FAIL. **Step 4:** реализовать. **Step 5:** обе → PASS; коммит, push.

Тексты выводов (RU): `match` «Совпадает по зоне. Диагноз это не подтверждает» + надёжность; `unreliable` «Отметка ненадёжна, совпадением не считать»; `silent` «ЭЭГ этого не показывает. Это не исключает поражения; осмотр важнее»; `kept` «Навык сохранён. Это не подтверждает и не отменяет отметку»; `kept_silent` «Навык сохранён, отметок ЭЭГ в зоне нет»; `not_linked` «Связь с ЭЭГ не доказана, сопоставление не делаем».

### Task 6: Лист проверки, документы, итог

**Files:** Modify `scripts/dictionary_review_sheet.py`, `docs/case_dictionary_review.docx`, `docs/case_page_test_ru.md`, `docs/performance_summary.md`, `DECISIONS.md` (D198); Test `tests/test_dictionary_review_sheet.py`.

- [ ] **Step 1:** тест: каждый текст центров и проб RU/UZ есть в листе → FAIL → добавить два раздела → PASS.
- [ ] **Step 2:** полный набор тестов четырьмя параллельными частями; три браузерные проверки на синтетической записи и на взрослой записи Siena.
- [ ] **Step 3:** рецензия новым рецензентом, один проход правок, D198, коммит, push; пользователю — страница, результат проверки и отложенные мелочи.
