"""One line from the muscle to the brain: which part every investigation sees and where the abnormal ones meet (increment 226).

The line names no illness. It draws what the other sections have already read; the rules of those sections are not touched."""
from __future__ import annotations

import nerve_enmg as enmg

# from the bottom to the top, as the body stands
STATIONS = {"muscle": "Мышца", "junction": "Соединение нерва с мышцей", "nerve": "Нерв", "plexus": "Сплетение", "root": "Корешок", "cord": "Спинной мозг", "stem": "Ствол мозга", "brain": "Большой мозг"}
# increment 229: the ways of sight and hearing, also from the bottom to the top
SIGHT = {"eye": "Глаз", "optic": "Зрительный нерв", "tract": "Путь за перекрёстом", "vcortex": "Зрительная кора"}
SOUND = {"ear": "Ухо", "n8": "Слуховой нерв", "lower": "Нижняя часть моста", "upper": "Верх моста и средний мозг"}
NAMES = {**STATIONS, **SIGHT, **SOUND}
# what an investigation can see at all, when it is done on this arm or leg
STUDIES = {
    "exam": {"name": "Осмотр", "sees": [*STATIONS, *SIGHT, *SOUND], "what": "Сила, чувство, рефлексы, поля зрения, слух. Видит весь путь, но место называет приблизительно."},
    "sens": {"name": "Чувств. ответ", "sees": ["nerve", "plexus"], "what": "Чувствительный ответ нерва. Видит путь только до чувствительного узла у позвоночника: выше узла ответ остаётся целым."},
    "motor": {"name": "Двиг. ответ", "sees": ["nerve"], "what": "Ответ мышцы на ток. Медленный ответ говорит о нерве, просто слабый бывает при болезни мышцы, нерва, корешка и двигательной клетки."},
    "late": {"name": "F и H", "sees": ["nerve", "plexus", "root"], "what": "F-волна и H-рефлекс идут до спинного мозга и обратно, поэтому видят и корешок."},
    "needle": {"name": "Игла", "sees": ["muscle", "nerve", "plexus", "root", "cord"], "what": "Видит мышцу и её двигательную клетку в спинном мозге. Путь от головного мозга к этой клетке не видит."},
    "rns": {"name": "Частая стим.", "sees": ["junction"], "what": "Частая стимуляция: видит, устаёт ли передача с нерва на мышцу."},
    "ssep": {"name": "Вызв. ответ", "sees": ["nerve", "plexus", "root", "cord", "stem", "brain"], "what": "Вызванный потенциал с руки или ноги: путь вибрации и положения до коры. Путь боли и движения не видит."},
    "tms": {"name": "Магн. стим.", "sees": ["nerve", "plexus", "root", "cord", "stem", "brain"], "what": "Магнитная стимуляция: путь движения от коры до мышцы. Делают не везде и не всем: о противопоказаниях решает врач."},
    "vep": {"name": "Зрит. ответ", "sees": ["eye", "optic"], "what": "Ответ коры на шахматный узор, каждый глаз отдельно. Проверяет в основном путь до перекрёста. Место позади перекрёста пропускает."},
    "baep": {"name": "Слух. ответ", "sees": ["ear", "n8", "lower", "upper"], "what": "Ответ на щелчки: пять пиков от слухового нерва до среднего мозга. Кору не видит и слух не измеряет."},
    "eeg": {"name": "ЭЭГ", "sees": ["brain", "vcortex"], "what": "Видит только работу коры. Глубину мозга, ствол, спинной мозг и нервы не видит."},
}
TMS = [["", "не делали"], ["ok", "норма"], ["central", "задержка от коры до шеи или поясницы"], ["low", "задержка от позвоночника до мышцы"]]
SINCE = [["", "не внезапно или не знаю"], ["d3", "до 3 дней"], ["d10", "4–10 дней"], ["d21", "11–21 день"], ["late", "больше 3 недель"]]
TIME = {
    "nerves": {"early": ["d3", "d10"], "text": "Ответы нерва сделаны рано: ниже места травмы волокно отвечает ещё несколько дней. Норму перепроверяют не раньше чем через 10 дней."},
    "needle": {"early": ["d3", "d10", "d21"], "text": "Игла сделана рано: разряды в покое появляются через 1–4 недели. Норму перепроверяют не раньше чем через 3 недели."},
    "fresh": {"early": ["d3"], "text": "Разряды в покое за три дня обычно не появляются: возможно, болезнь началась раньше."},
    "acute": {"early": ["d3", "d10"], "text": "При синдроме Гийена-Барре ранние измерения бывают в норме у 10–20 % людей."},
    "eeg": {"early": ["d3"], "text": "После первого приступа ЭЭГ чаще показывает разряды в первые 16 часов. Нормальная ЭЭГ эпилепсию не исключает."},
}
PAIRS = {
    "above": "Чувство снижено, а чувствительный ответ того же нерва цел. Чаще всего причина выше чувствительного узла: корешок, спинной или головной мозг. Так же выглядят болезнь тонких волокон и первые дни после травмы.",
    "central": "Мышцы слабые, а их ответ на ток и игла в норме. Значит, нерв и мышца исправны, а команда до них не доходит: искать в спинном и головном мозге. Так же бывает в первые дни болезни, при боли и при болезни соединения нерва с мышцей.",
    "low": "Ответ мышцы слабый, а чувствительные ответы целы. Это говорит против болезни нерва и сплетения: чаще причина в корешке, двигательной клетке, мышце или соединении нерва с мышцей.",
    "deep": "ЭЭГ в норме, но мозг она не исключает: глубокие участки и маленькие очаги на ней не видны.",
    "pain": "Потеряно чувство боли, а вызванный ответ в норме. Они идут разными путями: норма вызванного ответа путь боли не проверяет.",
    "field": "Выпала половина поля зрения, а зрительный ответ в норме. Это не противоречие: ответ с каждого глаза проверяет в основном путь до перекрёста и место позади него пропускает.",
    "diffuse": "Замедление по всей голове на ЭЭГ говорит о мозге, а отклонения ЭНМГ о нерве или мышце. Это могут быть две стороны тяжёлого состояния: их оценивают отдельно.",
}
SOURCES = [["Cleveland Clinic J Med 2005;72:37", "https://www.ccjm.org/content/72/1/37.full.pdf"], ["Сроки иглы, обзор 2021", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8217100"], ["Чувствительный узел и корешок L5", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3631025"],
           ["Ранняя норма при синдроме Гийена-Барре", "https://www.koreascience.kr/article/JAKO202022560454808.pdf"], ["ЭЭГ после первого приступа", "https://pubmed.ncbi.nlm.nih.gov/32694039/"]]
ARM, LEG = ("hand", "leg")
_bad = lambda *k: {x: "bad" for x in k}  # noqa: E731
_ok = lambda *k: {x: "ok" for x in k}  # noqa: E731


def people() -> dict:
    """Two people added to those of the joined section."""
    return {
        "neck": {"name": "Неловкие руки и шаткая походка", "marks": {**_bad("s_index|R", "s_index|L", "fist|R", "fist|L", "babinski|R", "babinski|L", "closed|M", "vibration|R", "vibration|L"), "r_knee|R": "high", "r_knee|L": "high"},
                 "enmg": {**enmg.HEALTHY, "ssep_hand|R": "neck"}, "eeg": {"kind": "ok"}, "line": {"tms|hand|R": "central"}},
        "c6": {"name": "Болит шея, немеет большой палец, рука слабая", "marks": {**_bad("s_outer_arm|R", "s_web|R", "s_index|R", "elb_flex|R", "wrist_ext|R", "spurling|R"), "r_biceps|R": "low", "r_radius|R": "low", **_ok("s_little|R", "fing_abd|R", "babinski|R")},
               "enmg": {**enmg.HEALTHY, "needle.biceps|R": "neuro", "needle.wrist_ext|R": "neuro", "needle.interossei|R": "ok", "needle.deltoid|R": "ok"}},
    }


# limb, side, the stations where everything abnormal meets; [] no abnormality on this line; None: they do not meet
EXPECTED = {"wrist": ("hand", "R", ["nerve"]), "root": ("leg", "R", ["root"]), "stroke": ("hand", "R", ["brain"]), "foot": ("leg", "R", ["brain"]), "acute": ("leg", "L", ["nerve"]), "stem": ("hand", "R", ["stem"]), "two": ("hand", "R", ["nerve"]),
            "junction": ("hand", "R", ["junction"]), "epilepsy": ("hand", "R", []), "against": ("hand", "L", ["nerve"]), "feet": ("leg", "L", []), "small": ("leg", "L", ["nerve"]), "neck": ("hand", "R", ["cord"]), "c6": ("hand", "R", ["root"])}


SAY = True            # "where it meets": failed in increment 226 (20 of 24), accepted in 227 with a new rule and a new set (23 of 24)


def data() -> dict:
    return {"say": SAY, "stations": NAMES, "sets": {"hand": list(STATIONS), "leg": list(STATIONS), "eye": list(SIGHT), "ear": list(SOUND)}, "studies": STUDIES, "tms": TMS, "since": SINCE, "time": TIME, "pairs": PAIRS, "sources": SOURCES, "people": people()}
