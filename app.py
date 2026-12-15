"""Smart Feedback Analyzer: Streamlit interfeysi."""
import html
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Smart Feedback Analyzer", page_icon="💬", layout="wide")

# Streamlit Cloud: açar "Secrets" bölməsindədirsə, mühit dəyişəninə köçür
try:
    for _k in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # secrets faylı yoxdur: normaldır
    pass

from src.analyzer import DEFAULT_MODEL, GeminiAnalyzer, MissingAPIKeyError  # noqa: E402
from src.baseline import BaselineAnalyzer  # noqa: E402
from src.schemas import SENTIMENT_LABELS_AZ, SENTIMENTS, TOPIC_LABELS_AZ, TOPICS  # noqa: E402
from src.stats import summarize  # noqa: E402

MAX_BULK = 300
TONE_COLORS = {"positive": "#16a34a", "neutral": "#f59e0b", "negative": "#dc2626"}
TOPIC_COLORS = {"price": "#f59e0b", "service": "#8b5cf6", "quality": "#0ea5e9", "delivery": "#ec4899"}
EXAMPLES = [
    ("Qarışıq rəy", "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir."),
    ("Sarkazm", "Əla, sifarişim cəmi 3 həftəyə gəldi!"),
    ("Diakritiksiz", "catdirilma cox gec oldu, mehsul da xarab cixdi"),
    ("English", "Great quality and fast shipping, totally worth the price."),
]
FILTERS = ["Hamısı", "Müsbət", "Neytral", "Mənfi", "Yoxlama tələb edən"]

# ------------------------------------------------------------------ DİZAYN
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', sans-serif !important; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"] { visibility: visible !important; }
.stApp { background: linear-gradient(160deg, #d9e2fa 0%, #e4e9fc 45%, #ebe4fa 100%); background-attachment: fixed; }
.block-container { padding-top: 1.4rem; max-width: 1140px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #e3e9fc 0%, #ebe6fa 100%); border-right: 1px solid #cfd9f3; }
.side-title { font-size: .74rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; color: #1d3fd0;
              padding: 4px 0 4px 12px; margin: 10px 0 14px 0; border-left: 4px solid #2f5bff; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 10px; }
[data-testid="stSidebar"] [role="radiogroup"] > label { background: #fff; border: 1.5px solid #cfd9f3; border-radius: 14px;
        padding: 12px 16px; margin: 0; width: 100%; transition: all .15s ease; box-shadow: 0 2px 8px rgba(40, 70, 160, .05); }
[data-testid="stSidebar"] [role="radiogroup"] > label:hover { border-color: #2f5bff; }
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) { border-color: #2f5bff; background: #eef3ff;
        box-shadow: 0 6px 16px rgba(47, 91, 255, .18); }
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p { color: #1d3fd0; font-weight: 800; }
[data-testid="stSidebar"] [role="radiogroup"] p { font-weight: 600; }

@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }

/* ---------- hero */
.hero { position: relative; overflow: hidden; border-radius: 24px; padding: 34px 40px; margin-bottom: 22px; color: #fff;
        background: linear-gradient(135deg, #0a1766 0%, #1c3fd8 62%, #3b7bff 100%);
        box-shadow: 0 16px 36px rgba(28, 63, 216, .28); animation: rise .5s ease both; }
.hero::before { content: ""; position: absolute; right: -90px; top: -130px; width: 360px; height: 360px;
                border-radius: 50%; border: 1.5px solid rgba(255,255,255,.16); }
.hero::after { content: ""; position: absolute; right: -30px; top: -70px; width: 240px; height: 240px;
               border-radius: 50%; border: 1.5px solid rgba(255,255,255,.11); }
.hero h1 { color: #fff; font-size: 2.3rem; font-weight: 800; margin: 0 0 4px 0; padding: 0; line-height: 1.15; }
.hero p { color: #c7d5ff; margin: 0; font-size: 1.03rem; }

.section-title { font-size: 1.12rem; font-weight: 800; color: #0f172a; margin: 26px 0 12px 0; padding-left: 12px;
                 border-left: 4px solid #2f5bff; line-height: 1.2; }

/* ---------- ağ panellər (qrafiklər üçün) */
[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border: 1px solid #d6def5 !important; border-radius: 18px !important;
                                               box-shadow: 0 4px 14px rgba(40, 70, 160, .07); }

/* ---------- tək rəy kartları */
.card { background: #fff; border: 1px solid #d6def5; border-radius: 18px; padding: 18px 20px; height: 100%;
        box-shadow: 0 4px 14px rgba(40, 70, 160, .07); animation: rise .45s ease both; }
.card.positive { border-top: 4px solid #16a34a; }
.card.neutral  { border-top: 4px solid #f59e0b; }
.card.negative { border-top: 4px solid #dc2626; }
.card .label { font-size: .72rem; font-weight: 700; letter-spacing: .1em; color: #64748b; text-transform: uppercase; margin-bottom: 12px; }
.card .sub { font-size: .88rem; color: #64748b; margin-top: 8px; }
.badge { display: inline-block; padding: 8px 22px; border-radius: 999px; font-weight: 800; font-size: 1.25rem; letter-spacing: .05em; color: #fff; }
.badge.positive { background: #16a34a; } .badge.neutral { background: #f59e0b; } .badge.negative { background: #dc2626; }
.ringrow { display: flex; align-items: center; gap: 16px; }
.ring { position: relative; width: 92px; height: 92px; border-radius: 50%; flex-shrink: 0;
        background: conic-gradient(var(--c) calc(var(--p) * 1%), #e3e9f8 0); display: flex; align-items: center; justify-content: center; }
.ring::before { content: ""; position: absolute; inset: 10px; background: #fff; border-radius: 50%; }
.ring span { position: relative; font-weight: 800; font-size: 1.3rem; color: #0f172a; }
.ringtxt { font-weight: 700; color: #334155; }

/* ---------- etiketlər (pill) */
.tag { display: inline-block; padding: 5px 13px; margin: 3px 6px 3px 0; border-radius: 999px; font-weight: 700; font-size: .85rem; }
.tag.t-price    { background: #fef3c7; color: #b45309; }
.tag.t-service  { background: #ede9fe; color: #6d28d9; }
.tag.t-quality  { background: #e0f2fe; color: #0369a1; }
.tag.t-delivery { background: #fce7f3; color: #be185d; }
.tag.none { background: #f1f5f9; color: #64748b; font-weight: 500; }
.warn { background: #fff4dc; border: 1px solid #f5cf85; color: #92400e; border-radius: 14px; padding: 12px 16px;
        margin-top: 14px; font-size: .92rem; animation: rise .45s ease both; }

/* ---------- dashboard kartları (tile) */
.tile { border-radius: 18px; padding: 18px 20px; color: #fff; min-height: 128px; animation: rise .45s ease both;
        box-shadow: 0 10px 22px rgba(30, 50, 120, .16); }
.tile .tl { font-size: .74rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; opacity: .9; }
.tile .tv { font-size: 2.35rem; font-weight: 800; line-height: 1.15; margin-top: 6px; }
.tile .tv.small { font-size: 1.55rem; padding: 7px 0 3px 0; }
.tile .ts { font-size: .86rem; opacity: .92; margin-top: 2px; }
.tile .tbar { height: 6px; border-radius: 99px; background: rgba(255,255,255,.3); margin-top: 12px; overflow: hidden; }
.tile .tbar > div { height: 100%; background: #fff; border-radius: 99px; }
.tile.blue   { background: linear-gradient(135deg, #2748d8, #5b8cff); }
.tile.green  { background: linear-gradient(135deg, #15803d, #34c06a); }
.tile.amber  { background: linear-gradient(135deg, #d97706, #fbbf24); }
.tile.red    { background: linear-gradient(135deg, #c81e1e, #f26a6a); }
.tile.purple { background: linear-gradient(135deg, #6d28d9, #a78bfa); }
.tile.teal   { background: linear-gradient(135deg, #0e7490, #38bdf8); }
.tile.pink   { background: linear-gradient(135deg, #be185d, #f472b6); }

/* ---------- nəticə cədvəli */
.tbl-wrap { max-height: 470px; overflow: auto; background: #fff; border: 1px solid #d6def5; border-radius: 18px;
            box-shadow: 0 4px 14px rgba(40, 70, 160, .07); }
.tbl { width: 100%; border-collapse: collapse; font-size: .92rem; }
.tbl thead th { position: sticky; top: 0; background: #eef2fd; color: #475569; text-align: left; font-size: .75rem;
                letter-spacing: .07em; text-transform: uppercase; padding: 12px 14px; border-bottom: 1px solid #d6def5; z-index: 1; }
.tbl td { padding: 11px 14px; border-bottom: 1px solid #edf0fa; vertical-align: middle; color: #1e293b; }
.tbl tr:hover td { background: #f6f8ff; }
.tbl td.txt { min-width: 280px; max-width: 520px; }
.tbl td.num { color: #94a3b8; width: 40px; }
.pill { display: inline-block; padding: 4px 13px; border-radius: 999px; font-weight: 800; font-size: .76rem; letter-spacing: .05em; color: #fff; }
.pill.positive { background: #16a34a; } .pill.neutral { background: #f59e0b; } .pill.negative { background: #dc2626; } .pill.err { background: #64748b; }
.cdot { display: inline-block; min-width: 46px; text-align: center; padding: 4px 8px; border-radius: 999px; font-weight: 800; font-size: .8rem; color: #fff; }
.cdot.high { background: #16a34a; } .cdot.mid { background: #d97706; } .cdot.low { background: #dc2626; }
.flag { display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: .76rem; font-weight: 700; background: #fff4dc; color: #92400e; border: 1px solid #f5cf85; }

/* ---------- düymələr, tablar, xanalar */
div.stButton > button { border-radius: 12px; font-weight: 700; padding: .55rem 1.3rem; border: 1px solid #c4d0f2; background: #fff; transition: all .15s ease; }
div.stButton > button:hover { border-color: #2f5bff; color: #2f5bff; transform: translateY(-1px); box-shadow: 0 6px 14px rgba(47, 91, 255, .15); }
div.stButton > button[kind="primary"] { background: linear-gradient(135deg, #1c3fd8, #3b7bff); border: 0; color: #fff; box-shadow: 0 8px 18px rgba(28, 63, 216, .3); }
div.stButton > button[kind="primary"]:hover { color: #fff; box-shadow: 0 10px 22px rgba(28, 63, 216, .4); }
.stTabs [data-baseweb="tab-list"] { gap: 10px; background: transparent; }
.stTabs [data-baseweb="tab-border"] { background-color: #c4d0f2; }
.stTabs [data-baseweb="tab"] { font-weight: 700; padding: 10px 22px; height: auto; background: transparent; }
.stTabs [aria-selected="true"] { color: #1d3fd0; background: transparent; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #2f5bff; height: 3px; }
textarea { border-radius: 14px !important; font-size: 1rem !important; }
textarea:focus { border-color: #2f5bff !important; box-shadow: 0 0 0 3px rgba(47, 91, 255, .18) !important; }
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------- KÖMƏKÇİLƏR
@st.cache_resource(show_spinner=False)
def get_analyzer(mode: str, model: str, sarcasm: bool):
    if mode == "baseline":
        return BaselineAnalyzer()
    return GeminiAnalyzer(model=model, sarcasm_rules=sarcasm)


def conf_level(c: float) -> tuple[str, str, str]:
    if c >= 0.8:
        return "high", "yüksək", "#16a34a"
    if c >= 0.6:
        return "mid", "orta", "#d97706"
    return "low", "aşağı", "#dc2626"


def tags(topics: list[str]) -> str:
    if not topics:
        return '<span class="tag none">Mövzu tapılmadı</span>'
    return "".join(f'<span class="tag t-{t}">{TOPIC_LABELS_AZ[t]}</span>' for t in topics)


def tile(cls: str, label: str, value: str, sub: str = "", pct=None, small: bool = False) -> str:
    bar = f'<div class="tbar"><div style="width:{pct}%"></div></div>' if pct is not None else ""
    sub_html = f'<div class="ts">{sub}</div>' if sub else ""
    size = " small" if small else ""
    return f'<div class="tile {cls}"><div class="tl">{label}</div><div class="tv{size}">{value}</div>{sub_html}{bar}</div>'


def show_single(r: dict) -> None:
    if r["status"] != "ok":
        st.error(f"Analiz alınmadı: {r['error']}")
        return
    s = r["sentiment"]
    level, level_txt, color = conf_level(r["confidence"])
    c1, c2, c3 = st.columns([1, 1.1, 1.3])
    c1.markdown(
        f'<div class="card {s}"><div class="label">Ton</div>'
        f'<span class="badge {s}">{s.upper()}</span>'
        f'<div class="sub">{SENTIMENT_LABELS_AZ[s]}</div></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        f'<div class="card"><div class="label">Etibarlılıq</div><div class="ringrow">'
        f'<div class="ring" style="--p:{int(r["confidence"] * 100)};--c:{color}"><span>{r["confidence"]:.2f}</span></div>'
        f'<div class="ringtxt">{level_txt}</div></div></div>',
        unsafe_allow_html=True,
    )
    c3.markdown(f'<div class="card"><div class="label">Mövzu</div>{tags(r["topics"])}</div>', unsafe_allow_html=True)
    if r["is_sarcastic"]:
        st.markdown(
            '<div class="warn"><b>Sarkazm ehtimalı:</b> rəy ironik görünür. '
            "Ton real mənaya görə təyin edilib, amma nəticəni əl ilə yoxlamaq məsləhətdir.</div>",
            unsafe_allow_html=True,
        )
    elif r["needs_review"]:
        st.markdown(
            '<div class="warn"><b>Etibarlılıq aşağıdır.</b> Nəticəni əl ilə yoxlamaq məsləhətdir.</div>',
            unsafe_allow_html=True,
        )
    with st.expander("JSON nəticəsi"):
        st.json({k: r[k] for k in ("text", "sentiment", "topics", "confidence", "is_sarcastic")})


def chart_layout(fig: go.Figure, title: str, height: int = 320) -> go.Figure:
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", x=0.02, font=dict(size=15, color="#0f172a")),
        height=height, margin=dict(t=52, b=14, l=14, r=18),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", color="#334155"),
    )
    return fig


def donut(labels, values, colors, title: str, total) -> go.Figure:
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.64, sort=False,
        marker=dict(colors=colors, line=dict(color="#ffffff", width=3)),
        textinfo="percent", textfont=dict(size=13, color="#ffffff"),
    ))
    fig.add_annotation(text=f"<b>{total}</b>", x=0.5, y=0.5, showarrow=False, font=dict(size=28, color="#0f172a"))
    fig.update_layout(legend=dict(orientation="h", y=-0.04, x=0.5, xanchor="center"))
    return chart_layout(fig, title)


def dashboard(stats: dict, results: list[dict]) -> None:
    sent, n = stats["sentiment"], stats["analyzed"]

    cols = st.columns(4)
    cols[0].markdown(tile("blue", "Analiz edilən rəy", str(n), f'{stats["errors"]} xəta' if stats["errors"] else "uğurla emal edildi"),
                     unsafe_allow_html=True)
    for col, (s, cls, name) in zip(cols[1:], (("positive", "green", "Positive"), ("neutral", "amber", "Neutral"), ("negative", "red", "Negative"))):
        d = sent[s]
        col.markdown(tile(cls, name, f'{d["percent"]:.0f}%', f'{d["count"]} rəy', pct=d["percent"]), unsafe_allow_html=True)

    st.write("")
    top = stats["top_topic"]
    k1, k2, k3 = st.columns(3)
    k1.markdown(tile("purple", "Orta etibarlılıq", f'{stats["avg_confidence"]:.2f}', "0 ilə 1 arası", pct=stats["avg_confidence"] * 100),
                unsafe_allow_html=True)
    k2.markdown(tile("teal", "Ən çox qeyd olunan mövzu", TOPIC_LABELS_AZ[top["topic"]] if top else "yoxdur",
                     f'{top["count"]} dəfə qeyd olunub' if top else "", small=True), unsafe_allow_html=True)
    k3.markdown(tile("pink", "Yoxlama tələb edən", str(stats["needs_review_count"]),
                     f'o cümlədən {stats["sarcastic_count"]} sarkazm' if stats["sarcastic_count"] else "sarkazm tapılmadı"),
                unsafe_allow_html=True)

    st.write("")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.plotly_chart(
            donut([s.capitalize() for s in SENTIMENTS], [sent[s]["count"] for s in SENTIMENTS],
                  [TONE_COLORS[s] for s in SENTIMENTS], "Ton bölgüsü", n),
            width="stretch")
    with right, st.container(border=True):
        counts = stats["topics"]
        if sum(counts.values()):
            st.plotly_chart(
                donut([TOPIC_LABELS_AZ[t] for t in TOPICS], [counts[t] for t in TOPICS],
                      [TOPIC_COLORS[t] for t in TOPICS], "Mövzu bölgüsü", sum(counts.values())),
                width="stretch")
        else:
            st.info("Mövzu tapılmadı.")

    left, right = st.columns(2)
    with left, st.container(border=True):
        ts = stats["topic_sentiment"]
        fig = go.Figure()
        for s in SENTIMENTS:
            fig.add_bar(name=s.capitalize(), y=[TOPIC_LABELS_AZ[t] for t in TOPICS], x=[ts[t][s] for t in TOPICS],
                        orientation="h", marker_color=TONE_COLORS[s])
        fig.update_layout(barmode="stack", yaxis=dict(autorange="reversed"),
                          xaxis=dict(showgrid=True, gridcolor="#e8edf8", zeroline=False),
                          legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"))
        st.plotly_chart(chart_layout(fig, "Mövzulara görə ton"), width="stretch")
    with right, st.container(border=True):
        confs = [r["confidence"] for r in results if r["status"] == "ok"]
        fig = go.Figure(go.Histogram(x=confs, xbins=dict(start=0, end=1, size=0.1), marker_color="#5b8cff",
                                     marker_line=dict(color="#ffffff", width=2)))
        fig.update_layout(xaxis=dict(range=[0, 1], title="Etibarlılıq"), yaxis=dict(title="Rəy sayı", gridcolor="#e8edf8"),
                          bargap=0.05)
        st.plotly_chart(chart_layout(fig, "Etibarlılıq paylanması"), width="stretch")


def results_html(results: list[dict], flt: str) -> str:
    rows = []
    for i, r in enumerate(results, start=1):
        ok = r["status"] == "ok"
        if flt == "Müsbət" and r["sentiment"] != "positive":
            continue
        if flt == "Neytral" and r["sentiment"] != "neutral":
            continue
        if flt == "Mənfi" and r["sentiment"] != "negative":
            continue
        if flt == "Yoxlama tələb edən" and not r["needs_review"]:
            continue
        if ok:
            level = conf_level(r["confidence"])[0]
            tone = f'<span class="pill {r["sentiment"]}">{r["sentiment"].upper()}</span>'
            topics = tags(r["topics"]) if r["topics"] else ""
            conf = f'<span class="cdot {level}">{r["confidence"]:.2f}</span>'
            note = '<span class="flag">Sarkazm</span>' if r["is_sarcastic"] else ('<span class="flag">Yoxla</span>' if r["needs_review"] else "")
        else:
            tone, topics, conf = '<span class="pill err">XƏTA</span>', "", ""
            note = html.escape(str(r["error"]))
        rows.append(
            f'<tr><td class="num">{i}</td><td class="txt">{html.escape(r["text"])}</td><td>{tone}</td>'
            f'<td>{topics}</td><td>{conf}</td><td>{note}</td></tr>'
        )
    if not rows:
        return '<div class="warn">Bu filtr üzrə rəy yoxdur.</div>'
    head = "<tr><th>#</th><th>Rəy</th><th>Ton</th><th>Mövzu</th><th>Etibarlılıq</th><th>Qeyd</th></tr>"
    return f'<div class="tbl-wrap"><table class="tbl"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'


def results_table(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Rəy": r["text"],
        "Ton": r["sentiment"],
        "Mövzu": ", ".join(TOPIC_LABELS_AZ[t] for t in r["topics"]),
        "Etibarlılıq": r["confidence"],
        "Sarkazm": r["is_sarcastic"],
        "Yoxla": r["needs_review"],
        "Dil": r["language"],
        "Status": r["status"] if r["status"] == "ok" else f'xəta: {r["error"]}',
    } for r in results])


# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    st.markdown('<div class="side-title">Parametrlər</div>', unsafe_allow_html=True)
    mode_label = st.radio("Analiz modeli", ["Gemini (LLM)", "Baseline (açar sözlər)"],
                          help="Baseline API açarı tələb etmir, amma daha zəifdir.")
    mode = "llm" if mode_label.startswith("Gemini") else "baseline"
    model_name = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
    sarcasm = True

try:
    analyzer = get_analyzer(mode, model_name, sarcasm)
except MissingAPIKeyError:
    st.error("Gemini API açarı tapılmadı. Soldakı menyudan Baseline rejimini seçə bilərsiniz.")
    analyzer = None
except Exception as exc:  # noqa: BLE001
    st.error(f"Model yüklənmədi: {exc}")
    analyzer = None

# --------------------------------------------------------------------- HERO
st.markdown(
    """
<div class="hero">
  <h1>Smart Feedback Analyzer</h1>
  <p>Müştəri rəylərinin tonunu və mövzusunu müəyyən edən AI aləti</p>
</div>
""",
    unsafe_allow_html=True,
)

if analyzer is None:
    st.stop()

tab1, tab2 = st.tabs(["Tək rəy", "Toplu analiz"])

# ---------------------------------------------------------------- TAB 1
with tab1:
    st.markdown('<div class="section-title">Rəyi daxil edin</div>', unsafe_allow_html=True)
    st.session_state.setdefault("review_text", "")
    st.text_area("Rəy mətni", key="review_text", height=110, label_visibility="collapsed",
                 placeholder="Məsələn: Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.")

    def _use_example(t: str) -> None:
        st.session_state["review_text"] = t

    st.caption("Nümunələr:")
    ex_cols = st.columns([1, 1, 1, 1, 2.2], gap="small")
    for i, (col, (label, text)) in enumerate(zip(ex_cols, EXAMPLES)):
        col.button(label, key=f"ex{i}", on_click=_use_example, args=(text,), width="stretch")

    if st.button("Analiz et", type="primary"):
        text = st.session_state["review_text"]
        if not text.strip():
            st.warning("Zəhmət olmasa, rəy daxil edin.")
        else:
            with st.spinner("Analiz edilir..."):
                st.session_state["single_result"] = analyzer.analyze(text)

    if "single_result" in st.session_state:
        st.markdown('<div class="section-title">Nəticə</div>', unsafe_allow_html=True)
        show_single(st.session_state["single_result"])

# ---------------------------------------------------------------- TAB 2
with tab2:
    st.markdown('<div class="section-title">Rəy mənbəyi</div>', unsafe_allow_html=True)
    source = st.radio("Mənbə", ["CSV yüklə", "Siyahı yapışdır", "Demo data"], horizontal=True,
                      label_visibility="collapsed")
    texts: list[str] = []

    if source == "CSV yüklə":
        up = st.file_uploader("CSV faylı", type=["csv"])
        if up is not None:
            try:
                df = pd.read_csv(up)
            except UnicodeDecodeError:
                up.seek(0)
                df = pd.read_csv(up, encoding="latin-1")
            except Exception as exc:  # noqa: BLE001
                df = None
                st.error(f"CSV oxunmadı: {exc}")
            if df is not None and not df.empty:
                guess = next((c for c in df.columns if str(c).lower() in ("text", "review", "rəy", "comment", "summary_az", "review_az")), df.columns[0])
                col = st.selectbox("Rəylərin sütunu", df.columns, index=list(df.columns).index(guess))
                texts = df[col].dropna().astype(str).tolist()
                st.caption(f"{len(texts)} rəy tapıldı.")
    elif source == "Siyahı yapışdır":
        raw = st.text_area("Hər sətirdə bir rəy", height=160, key="bulk_paste",
                           placeholder="Məhsul əladır\nÇatdırılma gec oldu\nQiymət bahadır")
        texts = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    else:
        demo = Path("data/sample_reviews.csv")
        if demo.exists():
            texts = pd.read_csv(demo)["text"].dropna().astype(str).tolist()
        else:
            st.warning("data/sample_reviews.csv tapılmadı.")

    if len(texts) > MAX_BULK:
        st.warning(f"Maksimum {MAX_BULK} rəy analiz edilir (yüklənən: {len(texts)}). İlk {MAX_BULK} götürüldü.")
        texts = texts[:MAX_BULK]

    if st.button("Toplu analizə başla", type="primary", disabled=not texts):
        bar = st.progress(0.0, text="Analiz gedir...")
        results = analyzer.analyze_bulk(texts, progress=lambda d, t: bar.progress(d / t, text=f"{d}/{t} rəy"))
        bar.empty()
        st.session_state["bulk_results"] = results

    results = st.session_state.get("bulk_results")
    if results:
        stats = summarize(results)
        st.markdown('<div class="section-title">Dashboard</div>', unsafe_allow_html=True)
        if stats["analyzed"] == 0:
            st.error("Heç bir rəy analiz edilə bilmədi. Cədvəldəki xətalara baxın.")
        else:
            dashboard(stats, results)

        st.markdown('<div class="section-title">Ətraflı nəticələr</div>', unsafe_allow_html=True)
        flt = st.radio("Filtr", FILTERS, horizontal=True, label_visibility="collapsed")
        st.markdown(results_html(results, flt), unsafe_allow_html=True)

        st.write("")
        table = results_table(results)
        d1, d2, d3, _ = st.columns([1, 1, 1, 2])
        d1.download_button("CSV yüklə", table.to_csv(index=False).encode("utf-8-sig"),
                           "analysis_results.csv", "text/csv")
        d2.download_button("JSON (rəylər)", json.dumps(results, ensure_ascii=False, indent=2),
                           "analysis_results.json", "application/json")
        d3.download_button("JSON (statistika)", json.dumps(stats, ensure_ascii=False, indent=2),
                           "statistics.json", "application/json")
