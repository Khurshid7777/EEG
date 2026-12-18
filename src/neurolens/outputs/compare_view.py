"""Visit-comparison page (increment 110): two recordings of one patient, difference of log10 absolute power per lobe x hemisphere cell.

Self-contained HTML (no external libraries).  Descriptive only: no clinical threshold, drift criterion is a convention, differences in
montage / reference / state are shown as warnings.  Not source localisation, not a diagnosis.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from pathlib import Path

WARN_RU = {"monta_differs": "Наборы электродов различаются: сравнение только по общим электродам.",
           "reference_differs": "Референт различается: разность может отражать референт, а не мозг.",
           "window_differs": "Длина окна различается.",
           "short_record": "Запись короче 2 минут: оценка дрейфа ненадёжна.",
           "state_not_checked": "Страница не проверяет, что записи сделаны в одном состоянии (глаза, сон, препараты): это должен подтвердить врач."}
WARN_UZ = {"monta_differs": "Elektrodlar to‘plami farq qiladi: faqat umumiy elektrodlar bo‘yicha.",
           "reference_differs": "Referent farq qiladi: ayirma miya emas, referentni aks ettirishi mumkin.",
           "window_differs": "Oyna uzunligi farq qiladi.",
           "short_record": "Yozuv 2 daqiqadan qisqa: drift bahosi ishonchsiz.",
           "state_not_checked": "Sahifa yozuvlar bir xil holatda (ko‘z, uyqu, dori) olinganini tekshirmaydi: buni shifokor tasdiqlashi kerak."}
REG_RU = {"frontal": "лобная", "central": "центральная", "temporal": "височная", "parietal": "теменная", "occipital": "затылочная"}


def load_reference() -> dict | None:
    """Between-session variability reference (increment 113): SD_w / RCI / ICC per cell and band of healthy adults; None if the file is missing."""
    f = Path(__file__).resolve().parents[3] / "configs/norms/between_session_variability_v1.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_markers() -> dict:
    """Thresholds of the draft interpretation lines (configs/norms/interpretation_markers_v1.json); the compiled-in defaults match the file (tested)."""
    f = Path(__file__).resolve().parents[3] / "configs/norms/interpretation_markers_v1.json"
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        return {"version": d["version"], "date": d["date"], **{k: float(v["threshold"]) for k, v in d["markers"].items()}}
    except (OSError, ValueError, KeyError):
        return {"version": "defaults", "date": "", "delta_rise": 0.415, "theta_rise": 0.252, "beta_rise": 0.193}


def reference_applies(cmp: Mapping, ref: Mapping | None) -> bool:
    """The reference is valid only for the conditions it was derived and checked under (window, record length, electrodes)."""
    if not ref:
        return False
    a = ref["applies_to"]
    d = cmp.get("duration_s") or [0, 0]
    return bool(abs(float(cmp.get("win_s", 0)) - a["window_s"]) < 1e-9 and all(a["record_s_min"] <= x <= a["record_s_max"] for x in d)
                and len(cmp.get("shared_channels", [])) >= a["min_shared_channels"])


def render_compare_html(cmp: Mapping, title: str = "", show_marker: bool = False) -> str:
    """``show_marker`` brings back the exploratory ▲ (|d| > 2 x within-record drift). It is OFF by default: the check on COG-BCI (increment 111, D145)
    did not confirm it (false marks 18.8 % in same-state pairs)."""
    ref = load_reference()
    ok = reference_applies(cmp, ref)
    refjs = json.dumps({k: {"rci": v["rci"], "sd": v["sd_w"], "icc": v["icc"]} for k, v in ref["table"].items()} if ok else {}, separators=(",", ":"))
    data = json.dumps(cmp, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    t = html.escape(title or "Сравнение визитов / Tashriflarni solishtirish")
    page = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{t}</title>
<style>:root{{--bg:#fff;--fg:#1b1f24;--mut:#59636e;--line:#d0d7de}}@media(prefers-color-scheme:dark){{:root{{--bg:#0d1117;--fg:#e6edf3;--mut:#9aa4af;--line:#30363d}}}}
body{{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:0 auto;max-width:980px;padding:16px}}h1{{font-size:20px}}table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid var(--line);padding:4px 8px;text-align:center}}.note{{color:var(--mut);font-size:12px}}.w{{border-left:4px solid #d29922;padding:2px 10px;margin:6px 0}}button{{font:inherit;padding:3px 10px}}
@media print{{:root{{--bg:#fff;--fg:#000;--mut:#333;--line:#888}}@page{{margin:12mm}}button{{display:none}}table,.w,td{{-webkit-print-color-adjust:exact;print-color-adjust:exact}}table,.w{{break-inside:avoid}}body{{max-width:none;padding:0}}#pf::after{{content:"Справочный материал, не диагноз / Ma’lumot uchun, tashxis emas";display:block;margin-top:10px;font-size:11px;color:#333}}}}</style></head><body>
<h1 id="h"></h1><div><button id="lg">RU / UZ</button> <button onclick="window.print()">Печать / Bosma</button></div><div id="warn"></div><div id="tbl"></div><p class="note" id="cav"></p><p class="w" id="lim"></p><p class="w" id="dlt" style="display:none"></p><p class="w" id="prf" style="display:none"></p><p class="note" id="mkv">__MKV__</p><div id="pf"></div>
<script>
const C={data};const SM=__SM__;const REF=__REF__;const REFOK=__REFOK__;const WR={json.dumps(WARN_RU,ensure_ascii=False)},WU={json.dumps(WARN_UZ,ensure_ascii=False)};
const RR={json.dumps(REG_RU,ensure_ascii=False)};let uz=false;
const BANDS=['delta','theta','alpha','beta','sigma'];
function col(d){{const m=Math.max(-1,Math.min(1,d/0.5));const a=Math.abs(m)*0.75;return m>=0?`rgba(214,39,40,${{a}})`:`rgba(31,119,180,${{a}})`}}
function esc(s){{return String(s).replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]))}}
function draw(){{
 document.documentElement.lang=uz?'uz':'ru';
 document.getElementById('h').textContent=(uz?'Tashriflarni solishtirish: ':'Сравнение визитов: ')+esc(C.labels[0])+' → '+esc(C.labels[1]);
 document.getElementById('warn').innerHTML=C.warnings.map(w=>'<div class="w">'+esc((uz?WU:WR)[w]||w)+'</div>').join('');
 const rows={{}};C.cells.forEach(c=>{{(rows[c.region+c.side]=rows[c.region+c.side]||{{r:c.region,s:c.side}})[c.band]=c}});
 let h='<table><tr><th>'+(uz?'Hudud':'Область')+'</th>'+BANDS.map(b=>'<th>'+b+'</th>').join('')+'</tr>';
 Object.values(rows).forEach(r=>{{h+='<tr><td>'+esc(RR[r.r]||r.r)+' '+(r.s==='L'?(uz?'chap':'лев.'):(uz?'o‘ng':'прав.'))+'</td>'+BANDS.map(b=>{{const c=r[b];return c?`<td style="background:${{col(c.d_log10)}}" title="A ${{c.a}} · B ${{c.b}} · drift ${{c.drift}} · n ${{c.n_a}}/${{c.n_b}}">${{c.d_log10>0?'+':''}}${{c.d_log10.toFixed(2)}}${{SM&&c.above_drift?' ▲':''}}${{REFOK&&REF[c.region+'|'+c.side+'|'+c.band]?'<br><span class="note">±'+REF[c.region+'|'+c.side+'|'+c.band].rci.toFixed(2)+'</span>':''}}</td>`:'<td>—</td>'}}).join('')+'</tr>'}});
 document.getElementById('tbl').innerHTML=h+'</table><p class="note">'+(uz?'Qiymat: B − A, log10 mutlaq quvvat (taxminan ×10^qiymat). '+(SM?'▲ — farq yozuv ichidagi driftdan '+C.floor_factor+' marta katta (shartli, COG-BCI da tasdiqlanmadi).':'Belgi ▲ COG-BCI tekshiruvida tasdiqlanmagani uchun o‘chirilgan (111-bosqich). '+(REFOK?'Kichik qator ±: sog‘lom odamlarda seanslar orasidagi odatiy tarqoqlik (RCI), me’yor chegarasi ham, o‘zgarish belgisi ham emas.':'Seanslar orasidagi tarqoqlik ma’lumoti bu yozuvlarga mos emas.'))+' ':'Значение: B − A, log10 абсолютной мощности (мощность ×10^значение). '+(SM?'▲ — разность больше дрейфа внутри записи в '+C.floor_factor+' раза (условность, на COG-BCI не подтверждена). ':'Отметка ▲ снята: проверка на COG-BCI её не подтвердила (инкр. 111). '+(REFOK?'':'Порога нормы разницы нет: сравнивайте величины с осторожностью. ')+(REFOK?'Малая строка ±: обычный разброс между сессиями у здоровых (RCI = 1,96·√2·SD, ds004148, проверен на COG-BCI; не порог нормы, не отметка изменения, только для 4-с окон и ~60 с записей в одном состоянии). ':'Референс разброса между сессиями неприменим к этим записям (нужны окна 4 с, 45–120 с покоя, ≥ 18 общих электродов). '))+'Красный: B выше, синий: B ниже.')+'</p>';
 document.getElementById('lim').textContent=uz?'Cheklov: belgi yo‘qligi o‘zgarish yo‘qligini bildirmaydi. 60 soniyalik bitta yozuvda hatto ko‘zlarni ochish-yopish ham seanslar orasidagi tarqoqlikdan atigi ≈ 2–3 baravar katta, shu sabab yozuvlar orasidagi kichik siljishlar ajratilmaydi. ± chizig‘idan chiqish tashxis mezoni emas.':'Ограничение: отсутствие отметки не означает отсутствия изменения. На одной записи 60 с даже смена «глаза закрыты → открыты» всего в ≈ 2–3 раза больше разброса между сессиями, поэтому небольшие сдвиги между записями не различимы. Выход за полосу ± не диагностический критерий.';
 {{const D=C.cells.filter(c=>c.band==='delta');const dl=document.getElementById('dlt');
 if(REFOK&&D.length===10){{const m=D.reduce((a,c)=>a+c.d_log10,0)/10;if(m>=__TH_DELTA__){{dl.style.display='';
 dl.textContent=uz?'Delta: B yozuvda 10 hudud bo‘yicha o‘rtacha o‘sish +'+m.toFixed(2)+' (log10, taxminan ×'+Math.pow(10,m).toFixed(1)+') — tinch holatdagi takroriy yozuvlarda kuzatilmaydigan ko‘rsatkich. Mumkin sabablar: chuqurroq holat (uyqu, sedatsiya), artefakt, sekinlashuv. Tashxis mezoni emas. [Loyiha: klinik baholashni kutmoqda]':'Delta: в записи B средний рост по 10 областям +'+m.toFixed(2)+' (log10, ≈ ×'+Math.pow(10,m).toFixed(1)+') — выше, чем наблюдалось при повторах у здоровых в покое. Возможные причины: более глубокое состояние (сон, седация), артефакт, замедление. Не диагностический критерий. [Черновик: ожидает клинической оценки формулировки]'}}else{{dl.style.display='none'}}}}else{{dl.style.display='none'}}}}
 {{const pf=document.getElementById('prf');const out=[];
 [['theta',__TH_THETA__,'Theta','Teta','возможные причины: более глубокое состояние (сон, седация), замедление, артефакт','mumkin sabablar: chuqurroq holat (uyqu, sedatsiya), sekinlashuv, artefakt'],['beta',__TH_BETA__,'Beta','Beta','возможные причины: седативные препараты, мышечный артефакт (не читать как «седация»)','mumkin sabablar: sedativ preparatlar, mushak artefakti («sedatsiya» deb o‘qimang»)']].forEach(x=>{{const Q=C.cells.filter(c=>c.band===x[0]);
 if(REFOK&&Q.length===10){{const m=Q.reduce((a,c)=>a+c.d_log10,0)/10;if(m>=x[1])out.push((uz?x[3]+': o‘rtacha o‘sish +'+m.toFixed(2)+' (log10); '+x[5]:x[2]+': средний рост +'+m.toFixed(2)+' (log10); '+x[4]))}}}});
 pf.style.display=out.length?'':'none';pf.textContent=out.length?out.join(' | ')+(uz?'. Tashxis mezoni emas. [Loyiha: klinik baholashni kutmoqda]':'. Не диагностический критерий. [Черновик: ожидает клинической оценки формулировки]'):''}}
 document.getElementById('cav').textContent=uz?'Tavsif: klinik chegara yo‘q; manba lokalizatsiyasi va tashxis emas. Shifokor xulosasini almashtirmaydi.':'Описательно: клинического порога нет; не локализация источника и не диагноз; не заменяет заключение врача.'}}
document.getElementById('lg').onclick=()=>{{uz=!uz;draw()}};draw();
</script></body></html>"""
    mk = load_markers()
    page = (page.replace("__TH_DELTA__", repr(mk["delta_rise"])).replace("__TH_THETA__", repr(mk["theta_rise"])).replace("__TH_BETA__", repr(mk["beta_rise"]))
            .replace("__MKV__", html.escape(f"Пороги пометок: {mk['version']} {mk['date']}".strip())))
    return page.replace("__SM__", "true" if show_marker else "false").replace("__REF__", refjs).replace("__REFOK__", "true" if ok else "false")
