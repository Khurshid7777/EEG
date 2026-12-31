"""Second sheet for a neurologist (about 30 minutes): spinal cord, arteries of the brain, map of numbness, seizure on the cortex
(increments 197 and 199).

    node scripts/nerve_doctor_pictures.js docs/nerve_path.html PICTURES_DIR
    python scripts/nerve_doctor_sheet2.py OUT.docx PICTURES_DIR

The first sheet (nerve_doctor_sheet.py) stays as it is. tests/test_nerve_doctor_sheet2.py checks that the page does what is said here."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nerve_cord as cord  # noqa: E402
import nerve_vessels as ves  # noqa: E402

# the story as a doctor would write it, and what the rules of the page must give for the same damage; "pain", "vib": from, to
NO = {"L": None, "R": None}
CORD_CASES = [
    {"preset": "half", "side": "R", "level": "T6", "n": 1, "weak": "R", "signs": ["babinski|R"], "pain": {"L": ("T8", "S3"), "R": ("T6", "T6")}, "vib": {"L": None, "R": ("T6", "S3")},
     "story": "За неделю ослабла правая нога, она скована, рефлексы в ней живые, справа симптом Бабинского. Справа не чувствует вибрацию от мечевидного отростка и ниже. Слева не чувствует боль и холод от края рёбер и ниже."},
    {"preset": "middle", "level": "C5", "n": 5, "weak": "", "signs": [], "pain": {"L": ("C5", "T2"), "R": ("C5", "T2")}, "vib": NO,
     "story": "Обжигает руки и не замечает. Обе руки и плечи не чувствуют боль и холод, а прикосновение и вибрацию чувствуют. Сила в руках и ногах пока хорошая."},
    {"preset": "front", "level": "T10", "n": 1, "weak": "LR", "signs": ["bladder"], "pain": {"L": ("T10", "S3"), "R": ("T10", "S3")}, "vib": NO,
     "story": "После операции на аорте сразу отказали обе ноги, моча не отходит. От пупка и ниже не чувствует боль и холод. Вибрацию и положение пальцев стоп чувствует хорошо."},
    {"preset": "back", "level": "T10", "n": 1, "weak": "", "signs": ["closed"], "pain": NO, "vib": {"L": ("T10", "S3"), "R": ("T10", "S3")},
     "story": "Месяцами шатает, хуже в темноте и с закрытыми глазами. Обе ноги не чувствуют вибрацию и положение пальцев. Боль, холод и сила в норме."},
    {"preset": "conus", "level": "S2", "n": 2, "weak": "", "signs": ["bladder", "saddle"], "pain": {"L": ("S2", "S3"), "R": ("S2", "S3")}, "vib": {"L": ("S2", "S3"), "R": ("S2", "S3")},
     "story": "Упал со спины на копчик. Не чувствует промежность, не держит мочу и стул. Ноги почти сильные."},
]
# "gives": what the rules of the page must say for this artery
ARTERY_CASES = [
    {"artery": "mca_inf", "side": "L", "gives": {"weak": [], "speech": "understand"},
     "story": "Внезапно стал говорить бегло, но бессмысленно, на вопросы отвечает невпопад. Руки и ноги сильные, лицо ровное. Родные решили, что он спутан."},
    {"artery": "aca", "side": "R", "gives": {"weak": ["leg"], "side": "L", "speech": "", "field": ""}, "story": "Проснулся с повисшей левой стопой, вся левая нога слабая. Левая рука и лицо в порядке, речь не изменилась."},
    {"artery": "pca", "side": "L", "gives": {"weak": [], "side": "R", "field": "half", "speech": ""}, "story": "Утром дважды задел правый косяк двери, при чтении теряет конец строки. Сила и речь в норме. Закрывает любой глаз, лучше не становится."},
    {"artery": "pica", "side": "L", "gives": {"weak": [], "stem": True, "lesion": "L"},
     "story": "Внезапно закружилась голова, рвота, осип и поперхивается. Левая рука промахивается, левый зрачок узкий. Правая рука и правая нога не чувствуют боль и холод. Сила в норме."},
]
# name of the area on the page (never printed) and the view
SKIN_CASES = [("n7|L", "рука"), ("n9|R", "тело"), ("hand|R", "рука"), ("stocking0.3", "тело")]
SEIZURE = ["Приступ может начаться с подёргиваний кисти, а потом перейти на лицо и всю руку: волна идёт по коре.", "Человек при этом может быть в сознании.",
           "Если приступ занимает маленький участок коры, обычная ЭЭГ может быть нормальной, хотя рука дёргается.", "Поэтому нормальная ЭЭГ при таких жалобах приступ не исключает.",
           "Приступ дольше 5 минут, повторный без возвращения сознания или первый в жизни: вызывать скорую."]


def pictures() -> list[str]:
    return ["blank_neck", "blank_chest", "blank_end", "roots_front", "roots_back"] + [f"cord_{k}" for k in cord.PRESETS] + [f"skin_{i}" for i in range(1, len(SKIN_CASES) + 1)] + [f"ves_{k}" for k in ves.ARTERIES]


def build(out: Path, pics: Path) -> None:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    d = Document()
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Calibri", Pt(10.5)
    d.styles["Normal"].paragraph_format.space_after = Pt(4)
    s = d.sections[0]
    s.orientation, s.page_width, s.page_height = WD_ORIENT.LANDSCAPE, Cm(29.7), Cm(21)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(1.5)

    def picture(name):
        from io import BytesIO

        from PIL import Image

        im, buf = Image.open(pics / f"{name}.png").convert("RGB"), BytesIO()
        im.thumbnail((1100, 1300))
        im.quantize(96).save(buf, "PNG", optimize=True)              # the file goes by mail
        buf.seek(0)
        return buf

    def table(head, rows, widths):
        """A cell is a text or (picture, width in cm)."""
        t = d.add_table(rows=1, cols=len(head), style="Table Grid")
        t.autofit = False
        for c, w in zip(t.columns, widths):
            c.width = Cm(w)
        for r, cells in enumerate([head, *rows]):
            row = t.rows[0] if r == 0 else t.add_row()
            flag = OxmlElement("w:cantSplit" if r else "w:tblHeader")
            flag.set(qn("w:val"), "true")
            row._tr.get_or_add_trPr().append(flag)
            for c, x, w in zip(row.cells, cells, widths):
                c.width = Cm(w)
                run = c.paragraphs[0].add_run()
                if isinstance(x, tuple):
                    run.add_picture(picture(x[0]), width=Cm(x[1]))
                    c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                else:
                    run.text, run.bold = x, r == 0
        d.add_paragraph()

    d.add_heading("Лист 2. Спинной мозг, сосуды мозга, карта онемения, приступ", 1)
    d.add_paragraph("Продолжение листа «нерв или мозг»; можно заполнить и без него. Это учебная страница, в лечении она не используется. Рисунки и правила составила программа по общеизвестным сведениям, врач их ещё не видел.")
    p = d.add_paragraph()
    p.add_run("Нужно около 30 минут, можно в два приёма. ").bold = True
    p.add_run("Части 1–3 заполните первыми, не открывая страницу и не читая дальше: мы сравним ваши ответы с её ответами. Если времени мало, хватит частей 1 и 2. Имена врача и пациентов не нужны, люди придуманы.")
    d.add_heading("Часть 1. Где повреждён спинной мозг?", 2)
    d.add_paragraph("Заштрихуйте на разрезе повреждённое место и напишите, на каком уровне искать. Разрез как на МРТ: перед сверху, левая сторона пациента справа.")
    blank = {"C": "blank_neck", "T": "blank_chest", "S": "blank_end"}
    table(["№", "Что нашли", "Заштрихуйте", "Уровень", "Срочно? да / нет"], [[f"К{i}", c["story"], (blank[c["level"][0]], 4.6), "", ""] for i, c in enumerate(CORD_CASES, 1)], [1.1, 11.2, 5.4, 5.4, 3.4])
    d.add_heading("Часть 2. Какая артерия закрылась?", 2)
    d.add_paragraph("Во всех случаях началось внезапно. Напишите артерию и сторону, как вы думаете. Если картина не похожа на инсульт или артерию назвать нельзя, так и напишите.")
    table(["№", "Что случилось", "Артерия и сторона", "Что сделали бы первым", "Поможет ли здесь ЭЭГ?"], [[f"А{i}", c["story"] + "\n", "", "", ""] for i, c in enumerate(ARTERY_CASES, 1)], [1.1, 11.2, 5.4, 5.2, 3.6])
    d.add_heading("Часть 3. На что похоже такое онемение?", 2)
    d.add_paragraph("Красным закрашено место, где человек чувствует хуже. Напишите, где бы вы искали причину в первую очередь: нерв, корешок, спинной мозг, головной мозг или многие нервы сразу.")
    table(["№", "Рисунок", "Где искать (место и сторона)", "Что проверили бы, чтобы убедиться"], [[f"Н{i}", (f"skin_{i}", 7.6), "", ""] for i in range(1, len(SKIN_CASES) + 1)], [1.1, 8.4, 8.4, 8.6])
    d.add_page_break()
    d.add_heading("Часть 4. Десять повреждений спинного мозга, как их показывает страница", 2)
    d.add_paragraph("Повреждённое место заштриховано. Если верно, поставьте «+». Не уверены: «?». Если неверно, напишите коротко, как надо.")
    where = lambda p: p["level"] + (f", {p['n']} сегм." if p["n"] > 1 else "")  # noqa: E731
    table(["№", "Разрез", "Страница пишет", "Отчего бывает", "Верно? (+ / ? / как надо)"],
          [[f"М{i}", (f"cord_{k}", 3.7), f"{p['name']}. {p['clue']}" + (" Срочно." if p["urgent"] else "") + f" (Пример: {where(p)})", p["why"], ""] for i, (k, p) in enumerate(cord.PRESETS.items(), 1)], [1.2, 4.3, 8.3, 5.6, 7.1])
    d.add_page_break()
    d.add_heading("Часть 5. Десять картин при закрытой артерии, как их показывает страница", 2)
    d.add_paragraph("Красным показан участок коры, который страдает; для глубоких артерий, ствола и мозжечка коры на рисунке нет. Всюду страница пишет: сразу вызывать скорую, ЭЭГ не ждать. Отметьте «+», «?» или как надо. Здесь ошибка опаснее всего.")
    table(["№", "Рисунок", "Страница пишет", "Об ЭЭГ", "Верно? (+ / ? / как надо)"],
          [[f"Б{i}", (f"ves_{k}", 3.2), f"{a['name']}. {a['clue']}", a["eeg"], ""] for i, (k, a) in enumerate(ves.ARTERIES.items(), 1)], [1.2, 4.4, 8.6, 5.2, 7.1])
    d.add_heading("Часть 6. Карта корешков", 2)
    d.add_paragraph("Этими участками страница сравнивает онемение. Атласы расходятся, поэтому важны только грубые ошибки: обведите их прямо на рисунке и подпишите, как надо.").paragraph_format.keep_with_next = True
    p = d.add_paragraph()
    p.alignment, p.paragraph_format.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, True
    for n in ("roots_front", "roots_back"):
        p.add_run().add_picture(picture(n), height=Cm(13.2))
        p.add_run("   ")
    d.add_heading("Часть 7. Приступ на коре", 2)
    d.add_paragraph("Если вы не занимаетесь эпилепсией, пропустите эту часть.")
    table(["№", "Страница говорит", "Верно? (+ / ? / как надо)"], [[f"Э{i}", x, ""] for i, x in enumerate(SEIZURE, 1)], [1.2, 14.2, 11.1])
    d.add_heading("Два вопроса", 2)
    for q in ("Какого важного повреждения спинного мозга или какой картины инсульта здесь не хватает?", "Что на этих рисунках может ввести в заблуждение студента или врача другой специальности?"):
        d.add_paragraph(q, style="List Number").paragraph_format.keep_with_next = True
        d.add_paragraph("____________________________________________________________________________________________________")
    d.add_paragraph("Спасибо! Можно сфотографировать заполненный лист и прислать фото.")
    d.save(out)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
