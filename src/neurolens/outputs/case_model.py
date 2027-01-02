"""Case page model: a pure function of the analysis result (spec docs/superpowers/specs/2026-12-22-case-page-design.md)."""
from __future__ import annotations

from collections.abc import Mapping

from ..contracts.events import event_channels
from ..layer1_ingest.bandwidth import STRONG
from ..layer1_ingest.file_check import MIN_DURATION_MIN
from ..layer4_detect.base import LABELS, LABELS_EN
from ..layer5_reasoning.clinico_eeg import PERIODIC_CODES
from ..layer5_reasoning.physiology import doubtful_discharge
from ..pipeline.pipeline import is_routine_recording
from .regional_view import _event_regions

MIN_AGE_YEARS = 18
MINOR_CONF = 0.5                      # display grouping only, not a detection threshold
MAX_TIMES = 200
NEVER_MINOR = ("periodic", "ictal", "suppression")
def _t(ru: str, uz: str, en: str) -> dict:
    return {"ru": ru, "uz": uz, "en": en}


# increment 170 (tested under propofol only; docs/increment170_report.md)
SEDATION_NOTE = _t("Указаны седативные препараты. Они меняют ЭЭГ: замедление и вывод «отклонения» или «пограничная оценка» могут быть действием препарата, а не болезни. В проверке под пропофолом «норму» получили только 3 здоровых из 20 (без препарата 11).",
                   "Sedativ dorilar ko‘rsatilgan. Ular EEG ni o‘zgartiradi: sekinlashish hamda «og‘ish» yoki «chegaraviy» xulosasi kasallik emas, dori ta’siri bo‘lishi mumkin. Propofol bilan tekshiruvda 20 sog‘lom kishidan faqat 3 tasi «norma» oldi (dorisiz 11 tasi).",
                   "Sedative drugs are stated. They change the EEG: slowing and an “abnormal” or “borderline” conclusion may be the effect of the drug, not of disease. Under propofol only 3 of 20 healthy people were called normal (11 without the drug).")

def short_note(duration_s: float) -> dict:
    n = f"{MIN_DURATION_MIN:g}"
    t = _clock(duration_s)
    return _t(f"Заключение не выведено: запись длится {t}, а нужно не меньше {n} мин. По такой короткой записи нельзя сказать ни «норма», ни «отклонения». Отдельные отметки считайте предварительными.",
              f"Xulosa chiqarilmadi: yozuv {t} davom etadi, kamida {n} daqiqa kerak. Bunday qisqa yozuv bo‘yicha «norma» ham, «og‘ish» ham deb bo‘lmaydi. Alohida belgilarga dastlabki deb qarang.",
              f"No conclusion is given: the recording lasts {t}, at least {n} min are needed. Such a short recording cannot be called normal or abnormal. Treat separate marks as preliminary.")


PAUSE_LIST = 5


def _clock(s: float) -> str:
    s = round(s)
    h, m = s // 3600, s % 3600 // 60
    return f"{h}:{m:02d}:{s % 60:02d}" if h else f"{m}:{s % 60:02d}"


def loud_start_note(times: float, looked_again: bool) -> dict:
    """Increment 185: the seizure model takes the usual amplitude from the first 30 s; when they are loud, the rest looks quiet.
    Increment 186: up to 45 min a second look follows; what it adds is yellow."""
    t = f"{times:.1f}"
    if times >= 20:                                 # the rest of the recording is empty: a number would only confuse
        note = loud_start_note(19.9, looked_again)
        return {"ru": note["ru"].replace("в 19,9 раза", "во много раз"), "uz": note["uz"].replace("19,9 marta", "ko‘p marta"), "en": note["en"].replace("19.9 times", "many times")}
    ru, uz, en = (" Она проверила запись ещё раз с поправкой, но поправка помогает не всегда.",
                  " U yozuvni tuzatish bilan yana bir bor tekshirdi, lekin tuzatish har doim ham yordam bermaydi.",
                  " It checked the recording once more with a correction, but the correction does not always help.") if looked_again else ("", "", "")
    return _t(f"Начало записи (первые 30 с) громче остального в {t.replace('.', ',')} раза: возможно, человек двигался или закрепляли электроды. Из-за этого программа может пропустить приступ.{ru} Просмотрите запись сами или выгрузите её без шумного начала и запустите снова.",
              f"Yozuv boshi (birinchi 30 s) qolganidan {t.replace('.', ',')} marta kuchliroq: ehtimol, odam qimirlagan yoki elektrodlar mahkamlangan. Shu sababli dastur tutqanoqni o‘tkazib yuborishi mumkin.{uz} Yozuvni o‘zingiz ko‘ring yoki shovqinli boshisiz eksport qilib, qayta ishga tushiring.",
              f"The beginning of the recording (first 30 s) is {t} times louder than the rest: the person may have moved or the electrodes were being fixed. Because of this the program may miss a seizure.{en} Look through the recording yourself, or export it without the noisy beginning and run it again.")


def electrode_note(found: Mapping | None) -> dict | None:
    """Increment 220: electrodes that gave no signal (or only the mains) for at least half of the time, or a signal unusable on most of them."""
    silent, loose = (found or {}).get("silent") or [], (found or {}).get("unreliable") or 0
    if len(silent) >= 17:
        return _t("Большую часть записи сигнала нет ни на одном датчике или почти ни на одном. Отсутствие находок здесь ничего не доказывает: проверьте выгрузку и запишите заново.",
                  "Yozuvning katta qismida hech bir yoki deyarli hech bir datchikda signal yo‘q. Topilmalar yo‘qligi bu yerda hech narsani isbotlamaydi: eksportni tekshiring va qayta yozing.",
                  "For most of the recording there is no signal on any electrode or almost any. The absence of findings proves nothing here: check the export and record again.")
    if silent:
        n, one = ", ".join(silent), len(silent) == 1
        # increment 223: measured on 40 recordings with eight and with ten electrodes switched off
        ru, uz, en = (" Эти датчики в расчёт не взяты. Но и без них вывод в нашей проверке менялся в 10 случаях из 80: запись нужно повторить.",
                      " Bu datchiklar hisobga olinmagan. Lekin ularsiz ham bizning tekshiruvda xulosa 80 holatdan 10 tasida o‘zgargan: yozuvni takrorlash kerak.",
                      " These electrodes were left out of the analysis. Even so the conclusion changed in 10 of 80 cases in our check: the recording must be repeated.") if (found or {}).get("left_out") else ("", "", "")
        return _t((f"Датчик {n} не меньше половины записи молчал или ловил только сетевую помеху." if one else f"Датчики {n} не меньше половины записи молчали или ловили только сетевую помеху.")
                  + " Находки рядом с ними могут быть ложными, а отсутствие находок там ничего не доказывает. Посмотрите кривые или повторите запись." + ru,
                  (f"{n} datchigi" if one else f"{n} datchiklari") + " yozuvning kamida yarmida signal bermagan yoki faqat tarmoq shovqinini yozgan. Ular yaqinidagi topilmalar yolg‘on bo‘lishi mumkin, "
                  "topilma yo‘qligi esa u yerda hech narsani isbotlamaydi. Egri chiziqlarni ko‘ring yoki yozuvni takrorlang." + uz,
                  (f"Electrode {n} gave" if one else f"Electrodes {n} gave") + " no signal or only mains noise for at least half of the recording. Findings next to them may be false, and the absence of "
                  "findings there proves nothing. Look at the traces or repeat the recording." + en)
    if loose >= 10:
        return _t("Больше половины датчиков дают ненадёжный сигнал: движение, мышцы или плохой контакт. Находки могут быть ложными, а отсутствие находок ничего не доказывает. Посмотрите кривые.",
                  "Datchiklarning yarmidan ko‘pi ishonchsiz signal beradi: harakat, mushaklar yoki yomon kontakt. Topilmalar yolg‘on bo‘lishi mumkin, topilma yo‘qligi esa hech narsani isbotlamaydi. Egri chiziqlarni ko‘ring.",
                  "More than half of the electrodes give an unreliable signal: movement, muscles or poor contact. Findings may be false, and the absence of findings proves nothing. Look at the traces.")
    return None


def pause_note(pauses: list) -> dict | None:
    """Parts of a recording with pauses are joined: the time on the page is not the time of the device (increment 175)."""
    if not pauses:
        return None
    n, shown, rest = len(pauses), pauses[:PAUSE_LIST], len(pauses) - PAUSE_LIST
    more = _t(f" и ещё {rest}", f" va yana {rest} ta", f" and {rest} more") if rest > 0 else _t("", "", "")
    if any(p["gap_s"] is None for p in pauses):
        at = ", ".join(_clock(p["at_s"]) for p in shown)
        return _t(f"В записи есть перерывы ({n}), части склеены. Места на странице: {at}{more['ru']}. Длина перерывов в файле не указана, поэтому время здесь может не совпадать с временем на приборе: место ищите по самой кривой.",
                  f"Yozuvda tanaffuslar bor ({n}), qismlar ulangan. Sahifadagi joylari: {at}{more['uz']}. Tanaffuslar davomiyligi faylda ko‘rsatilmagan, shuning uchun bu yerdagi vaqt asbobdagi vaqtga mos kelmasligi mumkin: joyni egri chiziqning o‘zidan qidiring.",
                  f"The recording has pauses ({n}); its parts are joined. Places on this page: {at}{more['en']}. The file does not say how long the pauses were, so the time here may differ from the time on the device: look for the place by the trace itself.")
    total, steps = 0.0, []
    for p in shown:
        total += p["gap_s"]
        steps.append((_clock(p["at_s"]), _clock(total)))
    ru, uz, en = ("; ".join(f.format(a, b) for a, b in steps) for f in ("после {} прибавьте {}", "{} dan keyin {} qo‘shing", "after {} add {}"))
    return _t(f"В записи есть перерывы ({n}), части склеены, и время на странице идёт без них. Чтобы найти место на приборе, считая от начала записи: {ru}{more['ru']}.",
              f"Yozuvda tanaffuslar bor ({n}), qismlar ulangan, sahifadagi vaqt ularsiz hisoblanadi. Joyni asbobda yozuv boshidan topish uchun: {uz}{more['uz']}.",
              f"The recording has pauses ({n}); its parts are joined and the time on this page runs without them. To find a place on the device, counting from the start of the recording: {en}{more['en']}.")


TEXT = {
    # increment 169: what the device or the export has cut; each line says what was measured to change (docs/increment169_report.md)
    "band_slow_weak": _t("Самые медленные волны (медленнее 1 Гц) в этой записи ослаблены прибором или выгрузкой. Замедление может быть пропущено: отсутствие такой находки его не исключает.",
                         "Bu yozuvdagi eng sekin to‘lqinlar (1 Gs dan sekin) asbob yoki eksport tufayli susaygan. Sekinlashish o‘tkazib yuborilgan bo‘lishi mumkin: bunday topilma yo‘qligi uni inkor etmaydi.",
                         "The slowest waves (below 1 Hz) are weakened in this recording by the device or the export. Slowing may be missed: no such finding does not rule it out."),
    "band_delta_cut": _t("Прибор или выгрузка срезали волны медленнее 4 Гц. Замедление по этой записи чаще всего не видно, а отметки ритмичных и периодических волн могут быть ложными.",
                         "Asbob yoki eksport 4 Gs dan sekin to‘lqinlarni kesib tashlagan. Bu yozuvda sekinlashish ko‘pincha ko‘rinmaydi, ritmik va davriy to‘lqin belgilari esa yolg‘on bo‘lishi mumkin.",
                         "The device or the export has cut waves below 4 Hz. Slowing is mostly not visible, and marks of rhythmic and periodic waves may be false."),
    "band_fast_weak": _t("Частот выше 40 Гц в этой записи почти нет: их срезал прибор, или это действие седативных препаратов. Отметка о похожем на приступ может быть ложной: проверьте по кривым.",
                         "Bu yozuvda 40 Gs dan yuqori chastotalar deyarli yo‘q: ularni asbob kesgan yoki bu sedativ dorilar ta’siri. Xurujga o‘xshash belgi yolg‘on bo‘lishi mumkin: egri chiziqlarda tekshiring.",
                         "There are almost no frequencies above 40 Hz in this recording: the device cut them, or it is the effect of sedative drugs. A mark of a seizure-like pattern may be false: check it on the traces."),
    "sedatives": SEDATION_NOTE,
    "band_beta_cut": _t("Прибор или выгрузка срезали частоты выше 20 Гц. Отметка о замедлении может быть ложной, а похожее на приступ пропущено.",
                        "Asbob yoki eksport 20 Gs dan yuqori chastotalarni kesib tashlagan. Sekinlashish belgisi yolg‘on bo‘lishi, xurujga o‘xshash holat esa o‘tkazib yuborilishi mumkin.",
                        "The device or the export has cut frequencies above 20 Hz. A mark of slowing may be false, and a seizure-like pattern may be missed."),
    "band_withheld": _t("Заключение не выводится: прибор или выгрузка срезали часть частот, и по такой записи оно ненадёжно. Выгрузите запись заново без фильтров.",
                        "Xulosa chiqarilmaydi: asbob yoki eksport chastotalarning bir qismini kesib tashlagan, bunday yozuvda u ishonchsiz. Yozuvni filtrlarsiz qayta eksport qiling.",
                        "No conclusion is given: the device or the export has cut a part of the frequencies, and on such a recording it is unreliable. Export the recording again without filters."),
    "band_advice": _t("Если можно, выгрузите запись заново без фильтров.", "Iloji bo‘lsa, yozuvni filtrlarsiz qayta eksport qiling.",
                      "If possible, export the recording again without filters."),
    "mri": _t("МРТ", "MRT", "MRI"),
    "video": _t("видео приступов", "xurujlar videosi", "video of seizures"),
    "neuropsychology": _t("нейропсихологическое обследование", "neyropsixologik tekshiruv", "neuropsychological examination"),
    "empty": _t("Система не отметила отдельных событий. Это не то же самое, что «здоров».",
                "Tizim alohida hodisalarni belgilamadi. Bu «sog‘lom» degani emas.",
                "The system did not mark any separate events. This is not the same as “healthy”."),
    "empty_places": _t("Находок нет, есть только места, которые стоит посмотреть нейрофизиологу (ниже). Это не то же самое, что «здоров».",
                       "Topilmalar yo‘q, faqat neyrofiziolog ko‘rib chiqishi kerak bo‘lgan joylar bor (pastda). Bu «sog‘lom» degani emas.",
                       "There are no findings, only places worth a look by a neurophysiologist (below). This is not the same as “healthy”."),
    "empty_weak": _t("Основных находок нет, есть слабые отметки и варианты (ниже). Это не то же самое, что «здоров».",
                     "Asosiy topilmalar yo‘q, zaif belgilar va variantlar bor (pastda). Bu «sog‘lom» degani emas.",
                     "There are no main findings, only weak marks and variants (below). This is not the same as “healthy”."),
    "newborn": _t("новорождённые не поддерживаются", "yangi tug‘ilganlar qo‘llab-quvvatlanmaydi", "newborns are not supported"),
    "no_age": _t("возраст не указан", "yosh ko‘rsatilmagan", "age is not given"),
    "child": _t("пациент младше 18 лет", "bemor 18 yoshdan kichik", "the patient is under 18"),
    "not_routine": _t("это не рутинная ЭЭГ", "bu rutin EEG emas", "this is not a routine EEG"),
    "few_channels": _t("мало ЭЭГ-отведений", "EEG kanallari kam", "too few EEG channels"),
    "amplitude": _t("неправдоподобная амплитуда сигнала (ошибка файла или крайнее подавление)",
                    "signal amplitudasi haqiqatga to‘g‘ri kelmaydi (fayl xatosi yoki o‘ta bostirilish)",
                    "implausible signal amplitude (file error or extreme suppression)"),
    "montage": _t("Возможно, перепутаны подписи электродов (монтаж). Пока это не проверено, стороне и области находок не доверяйте.",
                  "Elektrod nomlari chalkashgan bo‘lishi mumkin (montaj). Bu tekshirilmaguncha topilmalarning tomoni va sohasiga ishonmang.",
                  "The electrode labels may be swapped (montage). Until this is checked, do not trust the side and the region of the findings."),
    "montage_sedated": _t("Под седативными препаратами предупреждение о подписях часто ложное (под пропофолом у 14 из 20 здоровых).",
                          "Sedativ dorilar ta’sirida nomlar haqidagi ogohlantirish ko‘pincha yolg‘on bo‘ladi (propofol bilan 20 sog‘lom kishidan 14 tasida).",
                          "Under sedative drugs the warning about the labels is often false (in 14 of 20 healthy people under propofol)."),
    "pops": _t("У части датчиков были щелчки контакта. Острые волны на них могут быть помехой: проверьте по кривым.",
               "Ba’zi datchiklarda kontakt shiqillashlari bo‘lgan. Ulardagi o‘tkir to‘lqinlar shovqin bo‘lishi mumkin: egri chiziqlarda tekshiring.",
               "Some electrodes had contact pops. Sharp waves on them may be an artefact: check on the traces."),
    "child_page": _t("Автоматический вывод для этого возраста в клинике не проверен, поэтому здесь его нет. В протоколе он есть как черновик: не опирайтесь на него, запись должен прочитать врач, который читает детскую ЭЭГ.",
                     "Bu yosh uchun avtomatik xulosa klinikada tekshirilmagan, shuning uchun bu yerda yo‘q. Bayonnomada u qoralama sifatida bor: unga tayanmang, yozuvni bolalar EEGsini o‘qiydigan shifokor o‘qishi kerak.",
                     "The automatic conclusion was not checked in a clinic for this age, so it is not given here. The protocol holds it as a draft: do not rely on it; the recording must be read by a physician who reads EEG of children."),
    "child_protocol": _t("Пациент младше 18 лет: вывод программы для этого возраста в клинике не проверен, страница случая его не показывает. Запись должен прочитать врач, который читает детскую ЭЭГ.",
                         "Bemor 18 yoshdan kichik: dasturning bu yosh uchun xulosasi klinikada tekshirilmagan, hodisa sahifasi uni ko‘rsatmaydi. Yozuvni bolalar EEGsini o‘qiydigan shifokor o‘qishi kerak.",
                         "The patient is under 18: the conclusion of the program was not checked in a clinic for this age, and the case page does not show it. The recording must be read by a physician who reads EEG of children."),
    "no_signal": _t("На этом участке сигнала нет совсем: чаще всего это отключённый прибор или сбой выгрузки. Проверьте датчики и файл; если человек без сознания, сначала осмотрите его.",
                    "Bu qismda signal umuman yo‘q: ko‘pincha bu o‘chirilgan asbob yoki eksport xatosi. Datchiklar va faylni tekshiring; odam behush bo‘lsa, avval uni ko‘ring.",
                    "There is no signal at all in this part: most often the device was off or the export failed. Check the electrodes and the file; if the person is unconscious, examine them first."),
    "nothing_urgent": _t("Срочных отметок программа не нашла. Это не исключает приступ.", "Dastur shoshilinch belgilar topmadi. Bu xurujni istisno qilmaydi.",
                         "The program found no urgent marks. This does not rule out a seizure."),
    "half_L": _t("Левая половина головы не оценена: её датчики молчали. Вывод ниже относится только к правой половине.",
                 "Boshning chap yarmi baholanmagan: uning datchiklari signal bermagan. Quyidagi xulosa faqat o‘ng yarmiga tegishli.",
                 "The left half of the head was not assessed: its electrodes were silent. The conclusion below concerns the right half only."),
    "half_R": _t("Правая половина головы не оценена: её датчики молчали. Вывод ниже относится только к левой половине.",
                 "Boshning o‘ng yarmi baholanmagan: uning datchiklari signal bermagan. Quyidagi xulosa faqat chap yarmiga tegishli.",
                 "The right half of the head was not assessed: its electrodes were silent. The conclusion below concerns the left half only."),
    "review_now": _t("Если сознание нарушено или есть подёргивания, покажите эти места специалисту по ЭЭГ сейчас.",
                     "Agar hushi buzilgan yoki tortishishlar bo‘lsa, bu joylarni EEG mutaxassisiga hozir ko‘rsating.",
                     "If consciousness is impaired or there is twitching, show these places to an EEG specialist now."),
    "focal": _t("ЭЭГ не исключает инсульт. Слабость, онемение, нарушение речи или зрения появились внезапно: скорая и снимок мозга, ЭЭГ не ждут.",
                "EEG insultni istisno qilmaydi. Holsizlik, uvishish, nutq yoki ko‘rish buzilishi to‘satdan paydo bo‘lgan bo‘lsa: tez yordam va miya tasviri, EEG kutilmaydi.",
                "An EEG does not rule out a stroke. If weakness, numbness, loss of speech or of vision came on suddenly: call an ambulance and image the brain, do not wait for the EEG."),
    # increment 235: what the absence of an urgent mark means when the search did not run or could not see
    "not_searched": _t("Приступы и разряды программа не искала: датчиков слишком мало. Запись должен посмотреть врач.",
                       "Dastur xuruj va razryadlarni qidirmadi: datchiklar juda kam. Yozuvni shifokor ko‘rishi kerak.",
                       "The program did not look for seizures or discharges: there are too few electrodes. A physician must look at the recording."),
    "nothing_urgent_weak": _t("Срочных отметок нет, но на такой записи это ничего не значит: приступ мог остаться незамеченным.",
                              "Shoshilinch belgilar yo‘q, lekin bunday yozuvda bu hech narsani anglatmaydi: xuruj sezilmay qolgan bo‘lishi mumkin.",
                              "There are no urgent marks, but on such a recording this means nothing: a seizure may have gone unnoticed."),
    "from_image": _t("Сигнал восстановлен из изображения: только для просмотра.", "Signal rasmdan tiklangan: faqat ko‘rish uchun.",
                     "The signal was restored from an image: for viewing only."),
    "artifacts": _t("Больше половины записи занято артефактами.", "Yozuvning yarmidan ko‘pi artefakt.",
                    "More than half of the recording is artifact."),
    "artifact_marks": _t("Отметки, похожие на артефакт: {n}.", "Artefaktga o‘xshash belgilar: {n}.", "Marks that look like artifact: {n}."),
    "heartbeat_plain": _t("Ритмичные узкие волны с частотой пульса. Скорее всего, это удары сердца, а не разряды мозга.",
                          "Puls chastotasidagi ritmik tor to‘lqinlar. Katta ehtimol bilan bu miya razryadlari emas, yurak urishi.",
                          "Rhythmic narrow waves at the pulse rate. Most likely these are heartbeats, not brain discharges."),
    "heartbeat_ask": _t("Попросите сверить эти волны с ЭКГ.", "Bu to‘lqinlarni EKG bilan solishtirishni so‘rang.",
                        "Ask to compare these waves with the ECG."),
    "brief_plain": _t("Короткие серии острых волн. Для периодических разрядов нужно не меньше 10 с подряд.",
                      "O‘tkir to‘lqinlarning qisqa seriyalari. Davriy razryadlar uchun ketma-ket kamida 10 s kerak.",
                      "Short runs of sharp waves. Periodic discharges need at least 10 s without a break."),
    "brief_ask": _t("Попросите посмотреть эти места записи.", "Yozuvning shu joylarini ko‘rib chiqishni so‘rang.",
                    "Ask to look at these places of the recording."),
    "no_ecg_plain": _t("Ровно повторяющиеся волны. Программа приняла их за пульс, но без ЭКГ это не проверить: это могут быть и разряды мозга.",
                       "Bir tekis takrorlanadigan to‘lqinlar. Dastur ularni puls deb oldi, lekin EKGsiz buni tekshirib bo‘lmaydi: bu miya "
                       "razryadlari ham bo‘lishi mumkin.",
                       "Waves repeating steadily. The program took them for the pulse, but without an ECG this cannot be checked: they may also "
                       "be brain discharges."),
    "no_ecg_ask": _t("Сравните частоту волн с пульсом пациента. Если она другая, попросите посмотреть запись.",
                     "To‘lqinlar chastotasini bemorning pulsi bilan solishtiring. Farq qilsa, yozuvni ko‘rib chiqishni so‘rang.",
                     "Compare the rate of the waves with the patient's pulse. If it differs, ask to look at the recording."),
    "unsure_plain": _t("Место, где волны похожей формы повторяются через равное время. Отметка слабая: это могут быть и помехи.",
                       "O‘xshash shakldagi to‘lqinlar teng vaqt oralig‘ida takrorlanadigan joy. Belgi zaif: bu xalaqit ham bo‘lishi mumkin.",
                       "A place where waves of a similar shape repeat at equal intervals. The mark is weak: it may also be interference."),
    "unsure_ask": _t("Попросите посмотреть это место: разряды это или помехи.", "Shu joyni ko‘rib chiqishni so‘rang: razryadlarmi yoki xalaqitmi.",
                     "Ask to look at this place: discharges or interference."),
}
# a loss that may be a stroke (ids of the symptom base); an aura or a seizure is not one of them
FOCAL_LOSS = {"motor_deficit", "sensory_deficit", "aphasia", "visual_field", "neglect"}
HALVES = {"L": {"Fp1", "F7", "F3", "T3", "C3", "T5", "P3", "O1"}, "R": {"Fp2", "F8", "F4", "T4", "C4", "T6", "P4", "O2"}}
_SIDE = {"left": "L", "right": "R", "bilateral": "both"}


def _cut_of(flags: list) -> list[str]:
    return next((f.split(":", 1)[1].split(",") for f in flags if f.startswith("band_cut:")), [])


def _band_lines(flags: list, result_json: Mapping) -> list[dict]:
    """What the cut of the band means for this page. On each side only the stronger sign is said."""
    cut = _cut_of(flags)
    lines = [TEXT["band_" + s] for s in ("delta_cut", "slow_weak") if s in cut][:1]
    codes = [str(e.get("code")) for k in ("events", "critical_findings", "review_findings") for e in result_json.get(k) or []]
    if "beta_cut" in cut:
        lines.append(TEXT["band_beta_cut"])
    elif "fast_weak" in cut and any("ictal" in c or "seizure" in c for c in codes):   # its only measured harm: a false seizure-like mark
        lines.append(TEXT["band_fast_weak"])
    return lines + [TEXT["band_advice"]] if lines else []


def no_signal_note() -> dict:
    return TEXT["no_signal"]


def child_note(where: str) -> dict:
    return TEXT["child_" + where]


def quality_notes(flags: list, codes: list[str], swapped: bool, sedated: bool) -> list[dict]:
    """Increment 221: one list for the page, the protocol and the PDF."""
    out = ([TEXT["montage"]] + ([TEXT["montage_sedated"]] if sedated else [])) if swapped else []
    if any(f.startswith("electrode_pop:") for f in flags):
        out.append(TEXT["pops"])
    return out + _band_lines(flags, {"events": [{"code": c} for c in codes]})


def _unsupported(rec: Mapping, thresholds) -> dict | None:
    p, ctx = rec.get("patient") or {}, rec.get("context") or {}
    age = p.get("age_years")
    if p.get("postmenstrual_age_weeks") is not None:
        return TEXT["newborn"]
    if age is None:
        return TEXT["no_age"]
    if age < MIN_AGE_YEARS:
        return TEXT["child"]
    if not is_routine_recording(rec.get("duration_s") or 0, thresholds, ctx.get("recording_setting")):
        return TEXT["not_routine"]
    return None


def _thin(times: list) -> list:
    """At most MAX_TIMES moments spread evenly over all of them, first and last kept."""
    if len(times) <= MAX_TIMES:
        return times
    return [times[round(i * (len(times) - 1) / (MAX_TIMES - 1))] for i in range(MAX_TIMES)]


def _places(events: list) -> dict:
    """Head-map placement of a group of events: zones by electrode side, midline regions, or the whole head."""
    zones, midline, whole = set(), set(), False
    for e in events:
        where = _event_regions(event_channels(e))
        if (e.get("localization") or {}).get("lateralization") == "generalized":
            # a pattern confined to a few regions on both sides (e.g. frontal) is drawn where its electrodes are
            if not ({"L", "R"} <= {w["side"] for w in where} and len({w["region"] for w in where}) < 4):
                whole = True
                continue
        for w in where:
            (midline if w["side"] == "mid" else zones).add(w["region"] if w["side"] == "mid" else f"{w['region']}_{w['side']}")
    return {"zones": sorted(zones), "midline": sorted(midline), "whole_head": whole}


def side_of(e: Mapping) -> str:
    lat = (e.get("localization") or {}).get("lateralization")
    if lat == "generalized":                     # electrodes of a generalised event say nothing about a side
        return "none"
    sides = {w["side"] for w in _event_regions(event_channels(e))} - {"mid"}
    if sides:
        return "both" if len(sides) > 1 else sides.pop()
    return _SIDE.get(lat, "none")


_BASIS = {"ru": (" (Разделение", " (Автоматическое разделение", " (Заключение сформировано"), "uz": (" («Norma/og‘ish»", " (Rutin EEG", " (Xulosa qoidalar"),
          "en": (" (Normal/abnormal separation", " (Automatic normal/abnormal separation", " (The conclusion was made by rules")}


def _split_verdict(imp: Mapping | None) -> tuple[dict | None, dict | None]:
    """The protocol text = conclusion + how well such conclusions were checked; both are kept."""
    if not imp:
        return None, None
    main, basis = {}, {}
    for lang, marks in _BASIS.items():
        text = imp.get(lang) or ""
        cut = min((i for i in (text.find(m) for m in marks) if i >= 0), default=len(text))
        main[lang], basis[lang] = text[:cut] or None, text[cut:].strip() or None
    return main, basis if any(basis.values()) else None


def build_case(result_json: Mapping, dictionary: Mapping, thresholds) -> dict:
    rec = result_json.get("recording") or {}
    reason = _unsupported(rec, thresholds)
    case = {"supported": reason is None, "unsupported_reason": reason, "blocked_reason": None, "verdict_basis": None, "empty_note": None, "change": None,
            "critical": list(result_json.get("critical_findings") or []), "review": list(result_json.get("review_findings") or []), "verdict": None, "warnings": [],
            "findings": [], "minor": [], "places": [], "unexplained_symptoms": [], "clinic": None, "surgeon_missing": [TEXT[k] for k in ("mri", "video", "neuropsychology")],
            "asymmetry": (result_json.get("features") or {}).get("asymmetry_by_pair"),
            "reviewed_by_doctor": bool(dictionary.get("reviewed_by_doctor")), "uz_reviewed": bool(dictionary.get("uz_reviewed")), "en_reviewed": bool(dictionary.get("en_reviewed")), "unsupported_note": None, "empty_first": None, "electrodes_first": None, "half_note": None, "focal_note": None, "review_now": None,
            "recording": {"minutes": round(float(rec.get("duration_s") or 0) / 60), "age": (rec.get("patient") or {}).get("age_years"), "started": rec.get("start_time")}}
    if any("ictal" in str(c.get("code")) or "seizure" in str(c.get("code")) for c in case["review"]):
        case["review_now"] = TEXT["review_now"]
    case["nothing_urgent"] = None if case["critical"] or case["review"] else TEXT["nothing_urgent"]
    if reason is TEXT["child"]:
        case["unsupported_note"] = TEXT["child_page"]
    if len((result_json.get("electrodes") or {}).get("silent") or []) >= 17:
        case["empty_first"], case["nothing_urgent"] = electrode_note(result_json["electrodes"]), None
    if reason:
        return case
    flags = (rec.get("quality") or {}).get("flags") or []
    if any(f.startswith("insufficient_eeg_channels:") for f in flags):
        case["blocked_reason"] = TEXT["few_channels"]
    elif any(f.startswith("amplitude_implausible:") for f in flags):
        case["blocked_reason"] = TEXT["amplitude"]
    elif set(_cut_of(flags)) & set(STRONG):
        case["blocked_reason"] = TEXT["band_withheld"]
    elif rec.get("duration_s") and rec["duration_s"] < MIN_DURATION_MIN * 60:
        case["blocked_reason"] = short_note(rec["duration_s"])
    else:
        case["verdict"], case["verdict_basis"] = _split_verdict((result_json.get("report") or {}).get("impression"))

    silent, art = (result_json.get("electrodes") or {}).get("silent") or [], (result_json.get("regional") or {}).get("artefact_window_fraction") or 0
    if case["nothing_urgent"]:
        case["nothing_urgent"] = TEXT["not_searched" if case["blocked_reason"] is TEXT["few_channels"] else "nothing_urgent_weak" if case["blocked_reason"] or len(silent) >= 4 or art > 0.5 or "digitized_from_image" in flags else "nothing_urgent"]
    if result_json.get("serial_comparison"):                      # increment 194
        from .change_block import build_change

        case["change"] = build_change(result_json, thresholds)
    clinic_rows = (result_json.get("clinico_eeg") or {}).get("rows") or []
    if not clinic_rows and (told := (rec.get("context") or {}).get("symptoms")):      # increment 236: too few electrodes for the comparison
        from ..layer5_reasoning.clinico_eeg import correlate

        clinic_rows = correlate(told, [])["rows"]
    if any(r.get("kb") in FOCAL_LOSS for r in clinic_rows):
        case["focal_note"] = TEXT["focal"]
    half = {s: sum(c in side for c in silent) for s, side in HALVES.items()}
    for s, other in (("L", "R"), ("R", "L")):
        if half[s] >= 6 and half[other] < 6 and not case["empty_first"]:
            case["half_note"] = TEXT["half_" + s]
    swapped = bool((result_json.get("montage_check") or {}).get("suspect"))
    events = result_json.get("events") or []
    if (note := electrode_note(result_json.get("electrodes"))) and not case["empty_first"]:
        if len(result_json["electrodes"]["silent"]) >= 4:         # a third of a side or more: it must be read before the conclusion
            case["electrodes_first"] = note
        else:
            case["warnings"].append(note)
    if note := pause_note(result_json.get("pauses") or []):
        case["warnings"].append(note)
    if result_json.get("loud_start"):
        case["warnings"].append(loud_start_note(result_json["loud_start"], bool(result_json.get("loud_start_second_look"))))
    if (rec.get("context") or {}).get("sedatives"):
        case["warnings"].append(TEXT["sedatives"])
    codes = [str(x.get("code")) for k in ("events", "critical_findings", "review_findings") for x in result_json.get(k) or []]
    case["warnings"] += quality_notes(flags, codes, bool((result_json.get("montage_check") or {}).get("suspect")), bool((rec.get("context") or {}).get("sedatives")))
    if "digitized_from_image" in flags:
        case["warnings"].append(TEXT["from_image"])
    if ((result_json.get("regional") or {}).get("artefact_window_fraction") or 0) > 0.5:
        case["warnings"].append(TEXT["artifacts"])
    n_art = sum(bool(e.get("is_artifact_hypothesis")) or e.get("code") == "ecg_artifact" for e in events)
    if n_art:
        case["warnings"].append({g: x.format(n=n_art) for g, x in TEXT["artifact_marks"].items()})

    groups: dict[tuple[str, str, bool], list] = {}
    for e in events:
        if not (e.get("is_artifact_hypothesis") or e.get("code") == "ecg_artifact"):
            place = e.get("code") == "spike" and doubtful_discharge(e.get("metadata") or {})          # increment 172
            groups.setdefault((e["code"], side_of(e), place), []).append(e)
    for (code, side, place), es in groups.items():
        best = max(es, key=lambda e: float(e.get("confidence") or 0))
        entry = (dictionary.get("entries") or {}).get(code)
        ru, uz = LABELS.get(code, (code, code))
        regions = sorted({w["region"] for e in es for w in _event_regions(event_channels(e))})
        f = {"code": code, "side": side, "regions": regions, "n": len(es), "t0_best": float(best.get("t_start") or 0),
             "conf_best": float(best.get("confidence") or 0), "entry": entry,
             "whole_record": float(best.get("t_end") or 0) - float(best.get("t_start") or 0) >= 0.95 * (rec.get("duration_s") or float("inf")),
             "silent": bool(es) and all((e.get("metadata") or {}).get("silent_electrodes") for e in es),
             "title": entry["title"] if entry else _t(ru, uz, LABELS_EN.get(code, code)),
             "reliability": entry["reliability"] if entry else "not_checked",
             "urgent": best.get("group") in NEVER_MINOR, **_places(es)}
        f["side_doubt"] = side in ("L", "R") and (swapped or f["silent"] or max(half.values()) >= 3)      # a side is a comparison of two sides
        f["times"] = [] if f["whole_record"] else _thin(sorted(float(e.get("t_start") or 0) for e in es))
        doubtful = all((e.get("metadata") or {}).get("periodic_doubt") for e in es)       # a heartbeat is no urgent finding (D205)
        if doubtful:
            why = best["metadata"]["periodic_doubt"]
            f["urgent"] = False
            f["entry"] = entry and {**entry, "plain": TEXT[why + "_plain"], "ask_neurologist": TEXT[why + "_ask"]}
        f["focal_evidence"] = not f["silent"] and (f["reliability"] != "failed" or f["urgent"]) and not doubtful and (f["conf_best"] >= MINOR_CONF or code in PERIODIC_CODES)
        weak = doubtful or code == "wicket" or (f["conf_best"] < MINOR_CONF and best.get("group") not in NEVER_MINOR)
        case["places" if place else "minor" if weak else "findings"].append(f)
    case["findings"].sort(key=lambda f: (f["reliability"] == "failed" and not f["urgent"], not f["urgent"], -f["conf_best"]))
    if not case["findings"]:
        case["empty_note"] = TEXT["empty_weak" if case["minor"] else "empty_places" if case["places"] else "empty"]

    clinic = result_json.get("clinico_eeg")
    if clinic:
        case["clinic"] = clinic
        case["unexplained_symptoms"] = [r["symptom"] for r in clinic.get("rows", [])
                                        if r.get("verdict") in ("unrecognised", "no_eeg_correlate")]
    return case


def lead_notes(result_json: Mapping, thresholds) -> dict[str, list[dict]]:
    """Increment 236: what the case page says before its conclusion, for the protocol and the PDF: one source, the same words.
    ``first`` before everything, ``state`` of the recording, ``review`` with the marks to look at, ``calm`` after all of them,
    ``half`` once more with the conclusion, ``side`` findings whose side is doubtful."""
    from .case_dictionary import load_dictionary, ui_texts

    case = build_case({**result_json, "serial_comparison": None}, load_dictionary(), thresholds)
    out: dict[str, list[dict]] = {k: [] for k in ("first", "state", "review", "calm", "half", "side")}
    if not case["supported"]:                                     # a child, a newborn: the page shows no such words either
        return out
    some = lambda *xs: [x for x in xs if x]  # noqa: E731
    out["first"], out["review"] = some(case["focal_note"]), some(case["review_now"])
    out["calm"], out["half"] = some(case["nothing_urgent"]), some(case["half_note"])
    out["state"] = some(case["half_note"], case["empty_first"], case["electrodes_first"], *case["warnings"])
    doubt = list({f["title"]["ru"]: f["title"] for k in ("findings", "minor", "places") for f in case[k] if f["side_doubt"]}.values())
    if doubt:
        ui = ui_texts()
        out["side"] = [{g: ui[g]["sidedoubt"].capitalize() + ": " + "; ".join(t.get(g) or t["ru"] for t in doubt) + "." for g in ("ru", "uz", "en")}]
    return out


def unsaid(notes: list[dict], reason) -> list[dict]:
    """Notes that the reason for a doctor's look does not hold yet."""
    return [n for n in notes if reason is None or n["ru"] not in reason.ru]
