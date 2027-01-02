"""Section "What was it?" of the teaching page: an event (shaking, fainting, freezing) instead of an illness (increment 240, adults only).

Written by the program, not checked by a physician. No treatment and no outlook."""
from __future__ import annotations

# key, question, several answers allowed, answers
QUESTIONS = [
    ("now", "Что сейчас?", False, [("over", "Всё прошло, человек как обычно"), ("still", "Трясёт или без сознания прямо сейчас, дольше 5 минут"), ("series", "Приступы идут подряд, между ними не приходит в себя"),
                                    ("dazed", "Приступ кончился, но человек до сих пор спутан, заторможен или сонлив"), ("often", "Дрожит или вздрагивает постоянно или каждый день")]),
    ("times", "Такое впервые?", False, [("first", "Впервые"), ("before", "Бывало и раньше")]),
    ("aware", "Отвечал ли человек во время события?", False, [("yes", "Да, отвечал и всё помнит"), ("part", "Смотрел, но отвечал странно или не сразу"), ("no", "Нет, был без сознания или не отвечал")]),
    ("before", "Что было прямо перед этим?", True, [("stand", "Долго стоял, было душно"), ("rose", "Только что встал"), ("pain", "Боль, вид крови, укол, испуг"), ("warm", "Потемнело в глазах, затошнило, бросило в жар или пот"),
                                                       ("strain", "Кашлял, тужился, мочился"), ("effort", "Бежал или поднимал тяжёлое"), ("chest", "Перебои сердца, боль в груди, одышка"), ("aura", "Странное чувство: «это уже было», запах, подкатило от живота"),
                                                       ("sleepless", "Не спал ночь"), ("sleep", "Спал или засыпал"), ("upset", "Сильное волнение или ссора"), ("nothing", "Ничего, сидел или лежал")]),
    ("body", "Что известно о человеке?", True, [("alcohol", "Много пил и на днях бросил"), ("drug", "Новое лекарство, наркотик или резко бросил таблетки"), ("sugar", "Диабет, инсулин или таблетки от сахара"), ("fever", "Жар"),
                                                 ("neck", "Сильная головная боль или шея не гнётся"), ("head", "Удар головой или инсульт за последнюю неделю"), ("heart", "Болезнь сердца или внезапная смерть у родных до 40 лет"), ("preg", "Беременность или недавние роды"),
                                                 ("organ", "Тяжёлая болезнь почек или печени"), ("arrest", "Недавно была остановка сердца"), ("epi", "Известная эпилепсия"), ("family", "Дрожат и родственники")]),
    ("move", "Какое было движение?", False, [("stiff", "Сначала напрягся, потом сильные ритмичные толчки"), ("twitch", "Обмяк и несколько раз дёрнулся"), ("limp", "Просто обмяк, без движений"), ("chaos", "Бился вразнобой, то сильнее, то слабее"),
                                              ("freeze", "Замер, жевал или перебирал руками"), ("jerk", "Отдельные короткие вздрагивания, как от тока"), ("rhythm", "Ровное ритмичное дрожание"), ("shiver", "Мелкая дрожь всего тела, зубы стучат"), ("beat", "Дёргалась или тряслась одна часть тела")]),
    ("where", "Где?", False, [("all", "Всё тело"), ("one", "Одна рука, нога или половина лица"), ("spread", "Началось в одном месте и разошлось"), ("hands", "Обе руки")]),
    ("dur", "Сколько длилось?", False, [("sec", "Меньше 30 секунд"), ("min", "От 30 секунд до 3 минут"), ("five", "От 3 до 5 минут"), ("long", "Дольше 5 минут"), ("always", "Почти всё время")]),
    ("signs", "Что ещё заметили?", True, [("side", "Прикушен бок языка"), ("tip", "Прикушен кончик языка"), ("wet", "Упустил мочу"), ("pale", "Сильно побледнел"), ("blue", "Посинел"), ("turn", "Голову или глаза увело в сторону"),
                                           ("shut", "Глаза были крепко закрыты"), ("hurt", "Сильно ушибся"), ("face", "Дёргалось лицо")]),
    ("after", "Каким был после?", False, [("clear", "Почти сразу ясный"), ("tired", "Ясный, но слабый и бледный"), ("fog", "Спутан или спал много минут"), ("deficit", "Ослабла рука или нога, нарушилась речь"), ("none", "Не было никакого «после»")]),
    ("when", "Если дрожит: когда сильнее?", False, [("rest", "В покое, рука лежит"), ("hold", "Когда держит руки перед собой или чашку"), ("reach", "Когда тянется к предмету, у самой цели"), ("any", "Одинаково или по-разному")]),
    ("turnoff", "Если дрожит: меняется, когда человек отвлечён или стучит другой рукой?", False, [("yes", "Да, стихает или сбивается"), ("no", "Нет")]),
]
EVENTS = {
    "big": "Большой эпилептический приступ", "focal": "Очаговый эпилептический приступ", "provoked": "Приступ от острой причины", "stuck": "Приступ, который не кончается",
    "faint": "Обморок", "heart": "Обморок из-за сердца", "func": "Функциональный приступ", "tremor": "Дрожание (тремор)", "jerks": "Миоклонус (вздрагивания)", "chills": "Озноб при жаре", "carotid": "Нехватка крови от сонной артерии",
}


def form() -> dict:
    """What the writer of the blind cases sees: questions, answers and names, no rules."""
    return {"questions": [{"key": k, "question": q, "several": m, "answers": dict(a)} for k, q, m, a in QUESTIONS], "events": EVENTS}


# how much an answer speaks for (+) or against (-) an event; the person sees the answers, not the numbers
WEIGHTS = {
    "big": {"now.still": 1, "now.series": 1, "now.dazed": 1, "now.often": -3, "aware.no": 2, "aware.yes": -4, "aware.part": -1, "before.sleepless": 1, "before.aura": 1, "before.sleep": 2, "before.warm": -1, "before.stand": -2, "before.rose": -1,
            "before.pain": -1, "before.strain": -1, "body.epi": 2, "move.stiff": 4, "move.twitch": -1, "move.limp": -2, "move.chaos": -1, "move.freeze": -2, "move.jerk": -1, "move.rhythm": -1, "move.shiver": -3, "where.all": 1, "where.one": -2,
            "dur.min": 2, "dur.five": 1, "dur.sec": -1, "dur.always": -4, "signs.side": 3, "signs.wet": 1, "signs.blue": 2, "signs.turn": 1, "signs.shut": -2, "signs.hurt": 1, "signs.pale": -1, "after.fog": 3, "after.clear": -3, "after.tired": -1, "after.deficit": 1, "after.none": -3},
    "focal": {"aware.part": 3, "aware.yes": 1, "before.aura": 3, "before.sleep": 1, "before.rose": -1, "body.epi": 2, "move.beat": 3, "move.freeze": 4, "move.twitch": -1, "move.limp": -2, "move.shiver": -3, "where.one": 2, "where.spread": 4, "where.all": -2, "where.hands": -1,
              "dur.min": 2, "dur.sec": 1, "dur.five": 1, "dur.always": -4, "signs.face": 2, "signs.turn": 2, "signs.side": 1, "signs.shut": -1, "after.fog": 1, "after.deficit": 2, "now.often": -1},
    "faint": {"aware.no": 1, "aware.yes": -4, "aware.part": -2, "before.stand": 3, "before.rose": 2, "before.pain": 3, "before.warm": 3, "before.strain": 3, "before.effort": -1, "before.chest": -1, "before.nothing": -1, "before.sleep": -2, "before.aura": -2,
              "move.twitch": 3, "move.limp": 3, "move.stiff": -2, "move.rhythm": -3, "move.freeze": -3, "move.jerk": -1, "move.chaos": -2, "move.shiver": -3, "move.beat": -3, "where.one": -3, "where.spread": -4, "dur.sec": 2, "dur.five": -2, "dur.long": -3, "dur.always": -5,
              "signs.pale": 2, "signs.tip": 1, "signs.side": -2, "signs.blue": -2, "signs.turn": -2, "signs.shut": -1, "after.clear": 2, "after.tired": 2, "after.fog": -3, "after.deficit": -3, "now.often": -3, "now.still": -3},
    "heart": {"aware.no": 1, "aware.yes": -4, "aware.part": -2, "before.effort": 4, "before.chest": 4, "before.nothing": 1, "before.warm": -1, "before.stand": -1, "before.pain": -1, "before.strain": -1, "before.aura": -2, "body.heart": 4,
              "move.limp": 2, "move.twitch": 2, "move.stiff": -2, "move.rhythm": -3, "move.freeze": -3, "move.jerk": -2, "move.chaos": -3, "move.shiver": -3, "move.beat": -3, "where.one": -3, "where.spread": -4, "dur.sec": 2, "dur.long": -3, "dur.always": -5,
              "signs.pale": 1, "signs.hurt": 1, "signs.blue": 1, "signs.turn": -2, "signs.side": -2, "after.clear": 2, "after.tired": 1, "after.fog": -2, "now.often": -3},
    "func": {"aware.part": 1, "before.upset": 2, "before.sleep": -2, "move.chaos": 4, "move.stiff": -1, "move.freeze": -1, "where.all": 1, "dur.long": 3, "dur.five": 1, "dur.sec": -2, "dur.always": -1, "signs.shut": 3, "signs.side": -2, "signs.blue": -2, "signs.hurt": -1,
             "after.clear": 2, "after.none": 1, "after.fog": -2, "times.before": 1, "turnoff.yes": 5, "turnoff.no": -2, "when.any": 2, "body.fever": -1},
    "tremor": {"now.often": 3, "now.over": -1, "aware.yes": 2, "aware.no": -5, "aware.part": -2, "move.rhythm": 4, "move.shiver": -1, "move.jerk": -2, "move.stiff": -5, "move.chaos": -2, "move.twitch": -4, "move.limp": -5, "move.freeze": -5, "move.beat": -3, "where.hands": 2, "where.one": 1, "where.spread": -2,
               "dur.always": 3, "dur.long": 1, "dur.sec": -2, "dur.min": -1, "when.rest": 2, "when.hold": 2, "when.reach": 2, "body.family": 2, "body.drug": 1, "turnoff.no": 1, "turnoff.yes": -6, "before.rose": -1, "body.fever": -2},
    "jerks": {"move.jerk": 5, "move.twitch": -1, "move.rhythm": -1, "move.stiff": -3, "move.limp": -3, "move.chaos": -3, "move.freeze": -3, "move.shiver": -3, "aware.yes": 1, "aware.no": -2, "dur.sec": 1, "dur.always": 1, "now.often": 2, "body.organ": 2, "body.arrest": 3, "body.drug": 1,
              "before.sleep": 1, "before.sleepless": 1, "where.hands": 1},
    "chills": {"body.fever": 3, "move.shiver": 5, "move.rhythm": -1, "move.stiff": -4, "move.twitch": -3, "move.limp": -3, "move.chaos": -3, "move.freeze": -3, "move.jerk": -3, "move.beat": -3, "aware.yes": 3, "aware.no": -5, "aware.part": -2, "where.all": 1, "where.one": -4, "dur.long": 1, "signs.side": -3},
    "carotid": {"before.rose": 4, "before.stand": 1, "aware.yes": 2, "aware.no": -3, "move.beat": 3, "move.rhythm": 2, "move.jerk": 1, "move.stiff": -3, "move.twitch": -3, "move.limp": -3, "move.chaos": -3, "move.freeze": -3, "move.shiver": -3, "where.one": 3, "where.all": -4, "where.spread": -3, "where.hands": -2,
                "dur.sec": 1, "dur.min": 2, "dur.always": -3, "signs.face": -3, "signs.turn": -2, "after.deficit": 2, "body.epi": -1, "now.often": -2},
}
ACUTE = ["alcohol", "drug", "sugar", "head", "preg", "organ", "arrest", "neck", "fever"]        # causes that can provoke a seizure now
TESTS = {
    "big": "Сахар из пальца сразу, ЭКГ, рассказ очевидца и видео. Первый приступ: снимок мозга срочно. Потом ЭЭГ, лучше со сном.", "focal": "ЭЭГ, лучше с видео и со сном; МРТ. Сначала исключить инсульт, если слабость осталась.",
    "provoked": "Сахар сразу; натрий, кальций, магний, почки, печень; при ударе головой, жаре или сильной головной боли срочный снимок мозга.", "stuck": "Скорая. Сахар сразу. ЭЭГ срочно: по виду не понять, кончился ли приступ.",
    "faint": "ЭКГ всем. Давление и пульс лёжа и стоя, на 1-й и 3-й минуте. ЭЭГ сразу не нужна.", "heart": "ЭКГ сразу, потом запись на сутки и дольше, УЗИ сердца.",
    "func": "ЭЭГ с видео во время самого события. Если разрядов не видно, решает специалист: глубокий очаг с поверхности виден не всегда.", "tremor": "Осмотр в покое, с вытянутыми руками и при движении к цели; щитовидная железа; список лекарств; датчик на мышце.",
    "jerks": "ЭЭГ вместе с датчиком на мышце; почки, печень, список лекарств.", "chills": "Температура, пульс, дыхание, давление, осмотр, поиск инфекции. Озноб бывает и до подъёма температуры.", "carotid": "Срочно снимок сосудов шеи и мозга. Это может быть предвестник инсульта.",
}
TELL = {
    "big": "Первым меняется мозг: вся кора разряжается сразу или после начала в одном месте. Мышцы сначала каменеют, потом бьют толчками всё реже. Сознание возвращается минутами.", "focal": "Разряд начинается в одном месте, поэтому дёргается одна часть тела или человек замирает. Сознание может и остаться, на рисунке оно меркнет.",
    "provoked": "Сам приступ такой же, но рядом есть острая причина: низкий сахар, отмена алкоголя, удар головой, инфекция.", "stuck": "Разряды не кончаются и через 5 минут, и позже; на рисунке только первая минута. Судорог может уже не быть, а мозг всё ещё в приступе.",
    "faint": "Первым падает давление, пульс замедляется, мозгу не хватает крови. Несколько подёргиваний бывают и при простом обмороке.", "heart": "Сердце остановилось на секунды или бьётся слишком быстро. Снаружи похоже на простой обморок, но часто без предупреждения.",
    "func": "Движения настоящие, человек их не изображает, но разрядов в коре нет. ЭЭГ при этом бывает закрыта помехой от мышц.", "tremor": "Ровный ритм в мышце, сознание ясное.", "jerks": "Отдельные короткие толчки. Если толчок идёт из коры, на ЭЭГ перед ним есть маленькая волна. На рисунке она увеличена, обычно её видно только после сложения многих толчков.",
    "chills": "Мышцы мелко дрожат, чтобы согреть тело. Человек отвечает.", "carotid": "Человек встал, давление упало, и половине мозга не хватило крови через суженную артерию. Лицо не дёргается. На ЭЭГ ритм слабеет над половиной, противоположной руке.",
}
LINKS = {"big": "ill", "focal": "fit", "stuck": "ill", "faint": "veg", "func": "ill", "tremor": "ill", "jerks": "ill", "carotid": "ves"}
# the row of the drawing that tells most
KEY = {"big": "eeg", "focal": "eeg", "provoked": "eeg", "stuck": "eeg", "faint": "bp", "heart": "ecg", "func": "eeg", "tremor": "emg", "jerks": "emg", "chills": "aware", "carotid": "emg"}
# examination, how it is done, what it sees, what it does not
STUDIES = [
    ("Рассказ очевидца и видео", "Спросить, что было до, во время и после. Попросить снять следующее событие на телефон.", "Начало, сознание, длительность, восстановление", "Причину"),
    ("ЭЭГ", "Датчики на голове, 20–30 минут, лучше со сном. Не больно.", "Работу коры в эту минуту", "Глубокие очаги. Между приступами часто без изменений"),
    ("ЭЭГ с видео", "Часы или дни: пишут и голову, и движения.", "Был ли разряд в момент движения", "Событие, если оно не случилось. Глубокий очаг виден не всегда"),
    ("ЭКГ и запись на сутки", "Датчики на груди. Прибор на поясе носят сутки и дольше.", "Ритм сердца и признаки его болезни", "Падение давления. Спокойная ЭКГ между событиями перебои не исключает"),
    ("УЗИ сердца", "Датчиком по груди, около получаса. Не больно.", "Клапаны и силу сердца", "Нарушение ритма"),
    ("Давление лёжа и стоя", "Измерить лёжа, потом стоя на 1-й и 3-й минуте.", "Обморок от падения давления", "Нарушение ритма"),
    ("ЭМГ с датчиком движения", "Датчики на коже над мышцей: в покое, с вытянутыми руками, в движении.", "Частоту и длину вспышек в мышце", "Откуда пришла команда"),
    ("ЭЭГ вместе с ЭМГ", "Обе записи сразу, много вздрагиваний складывают.", "Идёт ли толчок из коры", "Редкие вздрагивания"),
    ("Анализы", "Сахар из пальца сразу. Из вены натрий, кальций, магний, почки, печень, признаки воспаления; по ситуации яды и уровень лекарств.", "Причину, которую можно найти быстро", "Место в мозге"),
    ("КТ головы", "Снимок за несколько минут, делают срочно.", "Кровоизлияние, крупную опухоль, перелом", "Свежий инсульт без крови в первые часы, мелкий рубец"),
    ("МРТ", "Лежать неподвижно около получаса.", "Опухоль, рубец, инсульт", "Сам приступ"),
    ("Спинномозговая жидкость", "Тонкая игла в поясницу, решает врач, иногда после снимка.", "Менингит и энцефалит", "Приступ"),
    ("Сосуды шеи", "УЗИ датчиком по шее или снимок с контрастом.", "Сужение сонной артерии", "Приступ"),
]
SOURCES = [
    ("Потеря сознания у взрослых, NICE CG109", "https://www.nice.org.uk/guidance/cg109/chapter/Recommendations", True), ("Обморок, справочник Merck", "https://www.merckmanuals.com/professional/cardiovascular-disorders/symptoms-of-cardiovascular-disorders/syncope", True),
    ("Приступы, справочник Merck", "https://www.merckmanuals.com/professional/neurologic-disorders/seizure-disorders/seizure-disorders", True), ("Дрожание, справочник Merck", "https://www.merckmanuals.com/professional/neurologic-disorders/movement-and-cerebellar-disorders/tremor", True),
    ("Миоклонус, справочник Merck", "https://www.merckmanuals.com/professional/neurologic-disorders/movement-and-cerebellar-disorders/myoclonus", True), ("Приборы при дрожании и вздрагиваниях, 2023", "https://pmc.ncbi.nlm.nih.gov/articles/PMC10654828", True),
    ("Дрожание конечности при болезни сонной артерии", "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7294898/", False),
]


def data() -> dict:
    return {"questions": [[k, q, m, a] for k, q, m, a in QUESTIONS], "events": EVENTS, "weights": WEIGHTS, "acute": ACUTE, "tests": TESTS, "tell": TELL, "links": LINKS, "say": SAY, "studies": STUDIES, "key": KEY,
            "sources": [{"name": a, "url": b, "read": c} for a, b, c in SOURCES]}


SAY = False            # whether the page names the events: off until a physician answers; the second blind check missed one ambulance (docs/increment240_report.md)
