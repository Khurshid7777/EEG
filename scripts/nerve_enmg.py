"""Nerve conduction, needle EMG, repetitive stimulation and evoked potentials in one table (increment 201): norms, texts, teaching examples.

Teaching page, not checked by a physician; no treatment advice. The limits of a clinic's own laboratory come first."""
from __future__ import annotations

NERVES = {"median": "Срединный", "ulnar": "Локтевой", "fibular": "Малоберцовый", "tibial": "Большеберцовый", "sural": "Икроножный", "radial": "Лучевой"}
# name, unit, which side of the limit is bad, allowed range
MEASURES = {
    "dml": ["Задержка до мышцы", "мс", "high", 0.5, 60], "amp": ["Ответ мышцы", "мВ", "low", 0, 60], "ampp": ["Ответ мышцы с дальней точки", "мВ", "", 0, 60],
    "cv": ["Скорость", "м/с", "low", 5, 120], "cve": ["Скорость на локте или колене", "м/с", "", 5, 120], "ampe": ["Ответ выше локтя или колена", "мВ", "", 0, 60], "f": ["F-волна", "мс", "high", 0, 120],
    "samp": ["Чувствительный ответ", "мкВ", "low", 0, 200], "scv": ["Чувствительная скорость", "м/с", "low", 5, 120], "slat": ["Чувствительная задержка", "мс", "high", 0.5, 60],
    "dur": ["Длительность ответа", "мс", "high", 1, 60], "durp": ["Длительность с дальней точки", "мс", "", 1, 80], "ring": ["Безымянный палец: разница с локтевым", "мс", "high", 0, 20], "palm": ["Ладонь: разница с локтевым", "мс", "high", 0, 20]}
MOTOR = ["dml", "amp", "ampp", "cv", "f", "dur", "durp"]
ROWS = {"median": [*MOTOR, "samp", "scv", "slat", "ring", "palm"], "ulnar": ["dml", "amp", "ampp", "cv", "cve", "ampe", "f", "dur", "durp", "samp", "scv", "slat"],
        "fibular": ["dml", "amp", "ampp", "cv", "cve", "ampe", "f", "dur", "durp", "samp", "scv"], "tibial": MOTOR, "sural": ["samp", "scv", "slat"], "radial": ["samp", "scv"]}
LATE = {"median.f": 32, "ulnar.f": 32, "fibular.f": 56, "tibial.f": 56, "median.dur": 6.6, "ulnar.dur": 6.7, "fibular.dur": 7.6, "tibial.dur": 8.8, "median.ring": 0.5, "median.palm": 0.4, "fibular.samp": 6, "fibular.scv": 40, "radial.samp": 15, "radial.scv": 50}
NORMS = {
    "preston": {"name": "Учебник Preston и Shapiro", "lim": {"median.dml": 4.4, "median.cv": 49, "median.amp": 4.0, "ulnar.dml": 3.3, "ulnar.cv": 49, "ulnar.amp": 6.0, "tibial.dml": 5.8, "tibial.cv": 41, "tibial.amp": 4.0,
                "fibular.dml": 6.5, "fibular.cv": 44, "fibular.amp": 2.0, "median.slat": 3.5, "median.scv": 50, "median.samp": 20, "ulnar.slat": 3.1, "ulnar.scv": 50, "ulnar.samp": 17, "sural.slat": 4.4, "sural.scv": 40, "sural.samp": 6.0, **LATE}},
    "dhaka": {"name": "Дакка, 2026, 258 здоровых", "lim": {"median.dml": 3.8, "median.cv": 52, "median.amp": 6.4, "ulnar.dml": 3.3, "ulnar.cv": 52, "ulnar.amp": 6.5, "tibial.dml": 4.8, "tibial.cv": 44, "tibial.amp": 6.3,
              "fibular.dml": 4.3, "fibular.cv": 44, "fibular.amp": 3.1, "median.slat": 3.2, "median.scv": 50, "median.samp": 23, "ulnar.slat": 2.7, "ulnar.scv": 50, "ulnar.samp": 23, "sural.slat": 3.2, "sural.scv": 49, "sural.samp": 8.0, **LATE}}}
MUSCLES = {"deltoid": "Дельтовидная", "biceps": "Бицепс", "triceps": "Трицепс", "wrist_ext": "Разгибатель кисти", "fing_ext": "Разгибатель пальцев", "thenar": "Возвышение большого пальца", "interossei": "Межкостные кисти", "iliopsoas": "Подвздошно-поясничная",
           "quadriceps": "Четырёхглавая бедра", "gluteus": "Средняя ягодичная", "tibialis": "Передняя большеберцовая", "tibialis_post": "Задняя большеберцовая", "calf": "Икроножная"}
NEEDLE = [["", "не смотрели"], ["ok", "норма"], ["neuro", "страдает нерв"], ["myo", "страдает мышца"], ["fresh", "разряды в покое"], ["fasc", "только подёргивания"], ["myot", "миотония"]]
BLINK = {"r1": ["R1", 12], "r2": ["R2 той же стороны", 40], "r2o": ["R2 другой стороны", 40]}
RNS = {"hand": "Кисть", "shoulder": "Плечо", "face": "Лицо"}
EP = {"vep": ["Зрительный ответ (глаз)", [["", "не смотрели"], ["ok", "норма"], ["late", "поздний или нет"]]],
      "ssep_hand": ["Ответ с руки", [["", "не смотрели"], ["ok", "норма"], ["arm", "задержка до ключицы"], ["neck", "задержка в шее"], ["brain", "задержка от шеи до коры"]]],
      "ssep_leg": ["Ответ с ноги", [["", "не смотрели"], ["ok", "норма"], ["late", "поздний или нет"]]]}

HEALTHY = {"age": 45, "temp_hand": 33, "temp_foot": 32, "dist": "yes"}
for _s in "LR":
    HEALTHY |= {f"{k}|{_s}": v for k, v in {"median.dml": 3.2, "median.amp": 10, "median.ampp": 9.5, "median.cv": 57, "median.f": 27, "median.samp": 40, "median.scv": 57, "median.slat": 2.6, "median.ring": 0.2, "median.palm": 0.1,
                "ulnar.dml": 2.5, "ulnar.amp": 9.5, "ulnar.ampp": 9.2, "ulnar.cv": 59, "ulnar.cve": 56, "ulnar.ampe": 9.0, "ulnar.f": 28, "ulnar.samp": 35, "ulnar.scv": 57, "ulnar.slat": 2.3,
                "fibular.dml": 4.1, "fibular.amp": 6, "fibular.ampp": 5.6, "fibular.cv": 49, "fibular.cve": 47, "fibular.ampe": 5.4, "fibular.f": 48, "fibular.samp": 14, "fibular.scv": 51, "tibial.dml": 4.2, "tibial.amp": 12, "tibial.ampp": 9.5, "tibial.cv": 48, "tibial.f": 49,
                "sural.samp": 16, "sural.scv": 51, "sural.slat": 3.0, "radial.samp": 32, "radial.scv": 58}.items()}


def presets() -> dict:
    two = lambda **k: {f"{a.replace('_', '.')}|{s}": v for a, v in k.items() for s in "LR"}  # noqa: E731
    return {
        "ok": {"name": "Все нервы в норме", "v": dict(HEALTHY), "is": []},
        "wrist": {"name": "Немеют пальцы ночью", "v": {**HEALTHY, "median.dml|R": 5.4, "median.scv|R": 38, "median.samp|R": 9}, "is": ["median|R"]},
        "elbow": {"name": "Немеет мизинец", "v": {**HEALTHY, "ulnar.cve|L": 36, "ulnar.ampe|L": 5.0, "ulnar.samp|L": 9}, "is": ["ulnar|L"]},
        "knee": {"name": "Свисает стопа: у колена", "v": {**HEALTHY, "fibular.cve|R": 28, "fibular.ampe|R": 1.0, "fibular.ampp|R": 5.5}, "is": ["fibular|R"]},
        "root": {"name": "Свисает стопа: корешок", "v": {**HEALTHY, "fibular.amp|R": 1.2, "fibular.ampp|R": 1.1, "fibular.ampe|R": 1.1, "needle.tibialis|R": "neuro", "needle.tibialis_post|R": "neuro", "needle.gluteus|R": "neuro",
                                                        "needle.quadriceps|R": "ok", "needle.calf|R": "ok"}, "is": ["L5|R"]},
        "poly": {"name": "Немеют обе стопы", "v": {**HEALTHY, **two(sural_samp=0, fibular_amp=.9, fibular_ampp=.8, fibular_ampe=.8, fibular_cv=39, fibular_cve=38, tibial_amp=2.1, tibial_ampp=1.9)}, "is": ["poly"]},
        "sheath": {"name": "Слабость растёт две недели", "v": {**HEALTHY, "rising": "yes", **two(median_cv=30, ulnar_cv=29, ulnar_cve=28, tibial_cv=25, fibular_cv=24, fibular_cve=23), "ulnar.ampp|L": 3.0, "ulnar.ampe|L": 2.9}, "is": ["sheath"]},
        "neuron": {"name": "Худеют мышцы, чувство цело", "v": {**HEALTHY, "median.amp|R": 1.5, "median.ampp|R": 1.4, "ulnar.amp|R": 2.0, "ulnar.ampp|R": 1.9, "ulnar.ampe|R": 1.8, "fibular.amp|L": .8, "fibular.ampp|L": .8, "fibular.ampe|L": .8,
                                                              "needle.deltoid|R": "neuro", "needle.interossei|R": "neuro", "needle.tibialis|L": "neuro", "needle.quadriceps|L": "neuro"}, "is": ["neuron"]},
        "muscle": {"name": "Не встаёт со стула", "v": {**HEALTHY, **{f"needle.{k}|{s}": "myo" for k in ("deltoid", "iliopsoas") for s in "LR"}}, "is": ["muscle"]},
        "junction": {"name": "Двоится к вечеру", "v": {**HEALTHY, "rns.hand": 14, "rns.face": 24}, "is": ["junction"]},
        "early": {"name": "Немеют пальцы ночью: самое начало", "v": {**HEALTHY, "median.ring|R": 0.9, "median.palm|R": 0.7}, "is": ["median|R"]},
        "scatter": {"name": "Ответ растянут и рассыпан", "v": {**HEALTHY, **two(median_dur=9, ulnar_dur=9.2), **two(median_durp=14, ulnar_durp=13.5, median_ampp=7.4, ulnar_ampp=7.2, ulnar_ampe=7.0)}, "is": ["sheath"]},
        "release": {"name": "Сила растёт после усилия", "v": {**HEALTHY, **two(median_amp=.9, median_ampp=.9, ulnar_amp=1.1, ulnar_ampp=1.0, ulnar_ampe=1.0), "rns.hand": 16, "effort": 180}, "is": ["release"]},
        "face": {"name": "Перекосило лицо", "v": {**HEALTHY, **{f"blink.{k}|{s}": x for k, x in (("r1", 10.5), ("r2", 32), ("r2o", 33)) for s in "LR"}, "blink.r1|R": 0, "blink.r2|R": 0, "blink.r2o|L": 0}, "is": ["facial|R"]},
        "myotonia": {"name": "Не разжимается кулак", "v": {**HEALTHY, "needle.interossei|R": "myot", "needle.tibialis|R": "myot"}, "is": ["myotonia"]},
        "sparing": {"name": "Слабость две недели, чувство в стопах цело", "v": {**HEALTHY, "rising": "yes", **two(median_samp=6, ulnar_samp=5)}, "is": ["sparing"]},
        "cold": {"name": "Холодная рука", "v": {**HEALTHY, "temp_hand": 27, "median.dml|R": 4.9, "ulnar.dml|R": 3.8, "median.scv|R": 43, "ulnar.scv|R": 44}, "is": []}}


def blank() -> list[str]:
    side = {"R": "правая", "L": "левая"}
    return (["нерв;сторона;показатель;значение", "Возраст;;;", "Температура кисти;;;", "Температура стопы;;;"]
            + [f"{n};{side[s]};{MEASURES[m][0]};" for k, n in NERVES.items() for s in "RL" for m in ROWS[k]] + [f"H-рефлекс;{side[s]};;" for s in "RL"] + [f"Частая стимуляция;;{n};" for n in RNS.values()] + ["Ответ после усилия;;прирост;"] + [f"Мигательный рефлекс;{side[s]};{x[0]};" for s in "RL" for x in BLINK.values()])


# what the rules stand on; trust: read in an article / retold in an article or a search excerpt / not confirmed, for the physician
_D, _C = "https://pmc.ncbi.nlm.nih.gov/articles/PMC12860217/", "https://pmc.ncbi.nlm.nih.gov/articles/PMC4361952/"
CRITERIA = [dict(zip(("rule", "source", "trust", "url"), x)) for x in (
    ("Скорость, задержка и сила ответа вне нормы: таблица норм", "Preston и Shapiro в работе из Дакки, 2026", "статья", _D),
    ("Рука не холоднее 32 °C, нога не холоднее 31 °C, иначе замедление не считается", "схема норм AANEM", "пересказ", ""),
    ("Оболочка: задержка до мышцы не меньше чем на 50% выше нормы", "руководство EAN/PNS, 2021", "пересказ", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8108415/"),
    ("Оболочка: скорость не меньше чем на 30% ниже нормы", "руководство EAN/PNS, 2021", "пересказ", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8108415/"),
    ("Оболочка: F-волна на 20% выше нормы; если ответ мышцы ниже 80% нормы, то на 50%", "руководство EAN/PNS, 2021", "пересказ", ""),
    ("Оболочка: с дальней точки ответ слабее на 30% и больше, кроме большеберцового", "руководство EAN/PNS, 2021", "пересказ", "https://pmc.ncbi.nlm.nih.gov/articles/PMC13486628/"),
    ("Оболочка: ответ длиннее 6,6 (срединный), 6,7 (локтевой), 7,6 (малоберцовый), 8,8 мс (большеберцовый)", "критерии EFNS/PNS, 2010", "пересказ", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8108415/"),
    ("Оболочка: с дальней точки ответ длиннее на 30%, у большеберцового вдвое", "вдвое: пересказ EAN/PNS, 2021; 30%: общепринято, источник не прочитан", "проверить", ""),
    ("Вывод об оболочке только при двух таких нервах", "руководство EAN/PNS, 2021", "пересказ", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9208411"),
    ("Запястье: разница с локтевым нервом на безымянном пальце больше 0,5 мс", "в работах от 0,4 до 0,6", "пересказ", _C),
    ("Запястье: разница с локтевым нервом на ладони больше 0,4 мс", "в работах 0,4 или 0,5", "пересказ", _C),
    ("Запястье, степень: разница, затем чувствительная скорость, затем задержка до мышцы, затем нет ответа", "шкала Padua", "пересказ", ""),
    ("Локоть: скорость ниже 50 м/с и на 10 м/с меньше, чем на предплечье", "AANEM", "пересказ", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8041427"),
    ("Локоть: выше локтя ответ слабее на 20%", "руководство штата Вашингтон; спорят, 20 или 25%", "пересказ", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7449790"),
    ("Колено: скорость на 10 м/с меньше, чем на голени, или ответ слабее на 20%", "по аналогии с локтем", "проверить", ""),
    ("F-волна: рука до 32 мс, нога до 56 мс", "учебная лекция; зависит от роста", "проверить", ""),
    ("H-рефлекс: до 34 мс, разница сторон до 1,5 мс", "учебная лекция; зависит от роста и возраста", "проверить", ""),
    ("Кожная ветвь малоберцового: ответ не ниже 6 мкВ", "в работах от 4 до 10", "пересказ", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3309246/"),
    ("Лучевой: чувствительный ответ не ниже 15 мкВ", "источник не найден", "проверить", ""),
    ("Стороны различаются вдвое и больше: только замечание", "источник не найден", "проверить", ""),
    ("Частая стимуляция: падение на 10% и больше", "работа о 94 больных", "статья", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9941475/"),
    ("После усилия ответ вырос на 60%: похоже на синдром Ламберта-Итона, на 100%: очень похоже", "работа о 156 больных", "статья", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7318278/"),
    ("Мигательный рефлекс: R1 до 12 мс, R2 до 40 мс", "руководство по параличу лица", "пересказ", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7286870/"),
    ("Руки без чувствительных ответов, икроножный нерв цел: возможно острое воспаление нервов", "общепринято, источник не прочитан", "проверить", ""),
    ("Игла: разряды в покое сами по себе не отличают нерв от воспаления мышцы", "обзор", "пересказ", "https://pmc.ncbi.nlm.nih.gov/articles/PMC13682418/"),
)]
TEXT = {
    "median": ["Срединный нерв на запястье", "Проведение через запястье замедлено, а локтевой нерв той же руки в норме."],
    "ulnar": ["Локтевой нерв у локтя", "На локте скорость резко падает или ответ слабеет, а на предплечье всё в порядке."],
    "fibular": ["Малоберцовый нерв у колена", "Под коленом скорость резко падает или ответ слабеет, а ниже нерв проводит."],
    "fibre": ["Страдают волокна одного нерва", "Ответ слабый, скорость почти сохранена. Место по одним числам не видно: помогут игольчатая ЭМГ и осмотр."],
    "poly": ["Многие нервы: страдают сами волокна", "Ответы слабые с двух сторон и раньше всего в стопах, скорость почти сохранена."],
    "sheath": ["Многие нервы: страдает оболочка", "Скорость, задержка или F-волна вышли далеко за норму, либо ответ теряется по пути. Просто от потери волокон так не бывает."],
    "motor": ["Двигательные волокна без чувствительных", "Мышцы отвечают слабо, а чувствительные ответы в норме. Искать выше: корешки, двигательные нейроны, реже сами мышцы. Нужна игольчатая ЭМГ."],
    "proximal": ["Участок у корешков", "F-волна поздняя или пропала, а ниже нервы проводят обычно."],
    "root": ["Корешок", "Игла находит повреждение в мышцах разных нервов, но одного корешка."],
    "nerve": ["Один нерв", "Игла находит повреждение только в мышцах этого нерва."],
    "neuron": ["Двигательные нейроны или многие корешки", "Игла находит повреждение и в руке, и в ноге, а чувствительные ответы в норме."],
    "muscle": ["Мышцы", "Игла видит мелкие частые потенциалы: страдает сама мышца."],
    "junction": ["Передача от нерва к мышце", "При частой стимуляции ответ падает на 10% и больше."],
    "release": ["Выход сигнала из нерва (синдром Ламберта-Итона)", "Ответ мышцы мал, но сразу после усилия вырастает. Болезнь часто связана с опухолью, поэтому её ищут."],
    "sparing": ["Руки страдают, а икроножный нерв цел", "Обычно болезнь нервов начинается со стоп. Обратная картина бывает при остром воспалении нервов (Гийен-Барре)."],
    "myotonia": ["Мышца не может расслабиться (миотония)", "Игла слышит разряды, которые то ускоряются, то замедляются."],
    "blink_in": ["Тройничный нерв: путь к мозгу", "При раздражении этой стороны поздно отвечают оба глаза, а при раздражении другой ответ обычный."],
    "blink_out": ["Лицевой нерв: путь от мозга", "Этот глаз мигает поздно, с какой бы стороны ни раздражали."],
    "pons": ["Ствол мозга или начало тройничного нерва", "Ранний ответ поздний, а поздние обычные."],
    "optic": ["Путь от глаза до коры", "Зрительный ответ поздний. Сначала проверьте, хорошо ли глаз видит таблицу."],
    "cord": ["Спинной мозг в шее", "Ответ с руки доходит до шеи с задержкой, а до ключицы вовремя."],
    "brainway": ["Путь от шеи до коры", "До шеи ответ доходит вовремя, до коры поздно."],
    "plexus": ["Плечевое сплетение или нервы руки", "Ответ запаздывает ещё до ключицы."],
    "longway": ["Длинный путь от ноги до коры", "Ответ с ноги поздний. Где задержка, одно это не говорит: нерв, корешки или спинной мозг."]}


def data() -> dict:
    return {"nerves": NERVES, "measures": MEASURES, "rows": ROWS, "norms": NORMS, "muscles": MUSCLES, "needle": NEEDLE, "rns": RNS, "ep": EP, "blink": BLINK, "criteria": CRITERIA, "text": TEXT, "h": 34, "presets": presets(), "blank": blank()}
