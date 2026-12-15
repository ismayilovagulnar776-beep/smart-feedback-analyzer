"""Smart Feedback Analyzer: Streamlit interfeysi."""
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
from src.schemas import SENTIMENT_LABELS_AZ, TOPIC_LABELS_AZ  # noqa: E402
from src.stats import summarize  # noqa: E402

MAX_BULK = 300
COLORS = {"positive": "#16a34a", "neutral": "#ca8a04", "negative": "#dc2626"}
EMOJI = {"positive": "😊", "neutral": "😐", "negative": "😞"}
TOPIC_ICONS = {"price": "💰", "service": "🤝", "quality": "⭐", "delivery": "🚚"}
EXAMPLES = [
    ("🔀 Qarışıq rəy", "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir."),
    ("🎭 Sarkazm", "Əla, sifarişim cəmi 3 həftəyə gəldi!"),
    ("🔤 Diakritiksiz", "catdirilma cox gec oldu, mehsul da xarab cixdi"),
    ("🇬🇧 English", "Great quality and fast shipping, totally worth the price."),
]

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
.stApp { background: radial-gradient(900px 420px at 88% -8%, #dbe6ff 0%, rgba(219,230,255,0) 70%), #f4f6fc; }
.block-container { padding-top: 1.4rem; max-width: 1120px; }

@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }

/* ---------- hero */
.hero { position: relative; overflow: hidden; display: flex; align-items: center; gap: 22px;
        background: linear-gradient(135deg, #0a1766 0%, #1c3fd8 62%, #3b7bff 100%);
        border-radius: 24px; padding: 32px 38px; margin-bottom: 22px; color: #fff;
        box-shadow: 0 16px 36px rgba(28, 63, 216, .26); animation: rise .5s ease both; }
.hero::before { content: ""; position: absolute; right: -90px; top: -130px; width: 360px; height: 360px;
                border-radius: 50%; border: 1.5px solid rgba(255,255,255,.15); }
.hero::after { content: ""; position: absolute; right: -30px; top: -70px; width: 240px; height: 240px;
               border-radius: 50%; border: 1.5px solid rgba(255,255,255,.10); }
.hero-icon { width: 64px; height: 64px; flex-shrink: 0; border-radius: 19px; font-size: 1.9rem;
             display: flex; align-items: center; justify-content: center;
             background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28); }
.hero h1 { color: #fff; font-size: 2.2rem; font-weight: 800; margin: 0 0 4px 0; padding: 0; line-height: 1.15; }
.hero p { color: #c7d5ff; margin: 0; font-size: 1.02rem; }

/* ---------- kartlar */
.card { background: #fff; border: 1px solid #e3e8f5; border-radius: 18px; padding: 18px 20px; height: 100%;
        box-shadow: 0 2px 10px rgba(15, 23, 42, .04); animation: rise .45s ease both;
        transition: transform .18s ease, box-shadow .18s ease; }
.card:hover { transform: translateY(-3px); box-shadow: 0 12px 26px rgba(28, 63, 216, .10); }
.card.positive { border-top: 4px solid #16a34a; }
.card.neutral  { border-top: 4px solid #eab308; }
.card.negative { border-top: 4px solid #dc2626; }
.card .label { font-size: .72rem; font-weight: 700; letter-spacing: .1em; color: #64748b; text-transform: uppercase; margin-bottom: 10px; }
.card .value { font-size: 1.7rem; font-weight: 800; color: #0f172a; line-height: 1.2; }
.card .sub { font-size: .85rem; color: #64748b; margin-top: 4px; }
.tone { display: flex; align-items: center; gap: 12px; }
.tone .emoji { font-size: 2.1rem; line-height: 1; }

.badge { display: inline-block; padding: 6px 16px; border-radius: 999px; font-weight: 800; font-size: 1.05rem; letter-spacing: .04em; }
.badge.positive { background: #e3f6ea; color: #15803d; }
.badge.neutral  { background: #fdf3c8; color: #a16207; }
.badge.negative { background: #fde4e4; color: #b91c1c; }

.chip { display: inline-block; padding: 6px 14px; margin: 3px 6px 3px 0; border-radius: 999px; background: #e6edff; color: #1d3fd0; font-weight: 700; font-size: .9rem; }
.chip.none { background: #f1f5f9; color: #64748b; font-weight: 500; }

.meter { height: 10px; border-radius: 99px; background: #e8edf8; overflow: hidden; margin-top: 12px; }
.meter > div { height: 100%; border-radius: 99px; transition: width .6s ease; }
.meter.high > div { background: linear-gradient(90deg, #34d399, #16a34a); }
.meter.mid  > div { background: linear-gradient(90deg, #fcd34d, #ca8a04); }
.meter.low  > div { background: linear-gradient(90deg, #fca5a5, #dc2626); }

.stat { border-radius: 18px; padding: 20px 14px; text-align: center; animation: rise .45s ease both;
        transition: transform .18s ease; }
.stat:hover { transform: translateY(-3px); }
.stat .ico { font-size: 1.5rem; }
.stat .num { font-size: 2.4rem; font-weight: 800; line-height: 1.1; }
.stat .lbl { font-weight: 700; color: #334155; margin-top: 2px; }
.stat .cnt { font-size: .8rem; color: #64748b; }
.stat.positive { background: #e3f6ea; } .stat.positive .num { color: #15803d; }
.stat.neutral  { background: #fdf3c8; } .stat.neutral  .num { color: #a16207; }
.stat.negative { background: #fde4e4; } .stat.negative .num { color: #b91c1c; }

.warn { background: #fff7e6; border: 1px solid #fcd9a0; color: #92400e; border-radius: 14px; padding: 12px 16px;
        margin-top: 14px; font-size: .92rem; animation: rise .45s ease both; }
.section-title { font-size: 1.12rem; font-weight: 800; color: #0f172a; margin: 26px 0 12px 0; padding-left: 12px;
                 border-left: 4px solid #2f5bff; line-height: 1.2; }

/* ---------- düymələr, tablar, xanalar */
div.stButton > button { border-radius: 12px; font-weight: 700; padding: .55rem 1.2rem; border: 1px solid #cdd8f5;
                        background: #fff; transition: all .15s ease; }
div.stButton > button:hover { border-color: #2f5bff; color: #2f5bff; transform: translateY(-1px);
                              box-shadow: 0 6px 14px rgba(47, 91, 255, .14); }
div.stButton > button[kind="primary"] { background: linear-gradient(135deg, #1c3fd8, #3b7bff); border: 0; color: #fff;
                                        box-shadow: 0 8px 18px rgba(28, 63, 216, .28); }
div.stButton > button[kind="primary"]:hover { color: #fff; box-shadow: 0 10px 22px rgba(28, 63, 216, .38); }
.stTabs [data-baseweb="tab-list"] { gap: 4px; background: #e8edfa; padding: 5px; border-radius: 14px; width: fit-content; }
.stTabs [data-baseweb="tab"] { border-radius: 10px; font-weight: 700; padding: 8px 20px; height: auto; }
.stTabs [aria-selected="true"] { background: #fff; color: #1d3fd0; box-shadow: 0 2px 8px rgba(15, 23, 42, .08); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
textarea { border-radius: 14px !important; font-size: 1rem !important; }
textarea:focus { border-color: #2f5bff !important; box-shadow: 0 0 0 3px rgba(47, 91, 255, .15) !important; }
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e3e8f5; }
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


def chips(topics: list[str]) -> str:
    if not topics:
        return '<span class="chip none">Mövzu tapılmadı</span>'
    return "".join(f'<span class="chip">{TOPIC_ICONS[t]} {TOPIC_LABELS_AZ[t]}</span>' for t in topics)


def conf_level(c: float) -> tuple[str, str]:
    if c >= 0.8:
        return "high", "yüksək"
    if c >= 0.6:
        return "mid", "orta"
    return "low", "aşağı"


def card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>{sub_html}</div>'


def show_single(r: dict) -> None:
    if r["status"] != "ok":
        st.error(f"Analiz alınmadı: {r['error']}")
        return
    s = r["sentiment"]
    level, level_txt = conf_level(r["confidence"])
    c1, c2, c3 = st.columns([1, 1, 1.4])
    c1.markdown(
        f'<div class="card {s}"><div class="label">Ton</div>'
        f'<div class="tone"><span class="emoji">{EMOJI[s]}</span><span class="badge {s}">{s.upper()}</span></div>'
        f'<div class="sub">{SENTIMENT_LABELS_AZ[s]}</div></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        f'<div class="card"><div class="label">Etibarlılıq</div><div class="value">{r["confidence"]:.2f}</div>'
        f'<div class="meter {level}"><div style="width:{int(r["confidence"] * 100)}%"></div></div>'
        f'<div class="sub">{level_txt}</div></div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        f'<div class="card"><div class="label">Mövzu</div>{chips(r["topics"])}</div>',
        unsafe_allow_html=True,
    )
    if r["is_sarcastic"]:
        st.markdown(
            '<div class="warn">🎭 <b>Sarkazm ehtimalı:</b> rəy ironik görünür. '
            "Ton real mənaya görə təyin edilib, amma nəticəni əl ilə yoxlamaq məsləhətdir.</div>",
            unsafe_allow_html=True,
        )
    elif r["needs_review"]:
        st.markdown(
            '<div class="warn">⚠️ <b>Etibarlılıq aşağıdır.</b> Nəticəni əl ilə yoxlamaq məsləhətdir.</div>',
            unsafe_allow_html=True,
        )
    with st.expander("JSON nəticəsi"):
        st.json({k: r[k] for k in ("text", "sentiment", "topics", "confidence", "is_sarcastic")})


def stat_cards(stats: dict) -> None:
    cols = st.columns(3)
    for col, s in zip(cols, ("positive", "neutral", "negative")):
        d = stats["sentiment"][s]
        col.markdown(
            f'<div class="stat {s}"><div class="ico">{EMOJI[s]}</div><div class="num">{d["percent"]:.0f}%</div>'
            f'<div class="lbl">{s.capitalize()}</div><div class="cnt">{d["count"]} rəy</div></div>',
            unsafe_allow_html=True,
        )
    top = stats["top_topic"]
    top_txt = f'{TOPIC_ICONS[top["topic"]]} {TOPIC_LABELS_AZ[top["topic"]]}' if top else "yoxdur"
    top_sub = f'{top["count"]} dəfə qeyd olunub' if top else ""
    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(card("Analiz edilən rəy", str(stats["analyzed"]),
                     f'{stats["errors"]} xəta' if stats["errors"] else ""), unsafe_allow_html=True)
    k2.markdown(card("Ən çox qeyd olunan mövzu", top_txt, top_sub), unsafe_allow_html=True)
    k3.markdown(card("Orta etibarlılıq", f'{stats["avg_confidence"]:.2f}'), unsafe_allow_html=True)
    k4.markdown(card("Yoxlama tələb edən", str(stats["needs_review_count"]),
                     f'{stats["sarcastic_count"]} sarkazm' if stats["sarcastic_count"] else ""),
                unsafe_allow_html=True)


def charts(stats: dict) -> None:
    left, right = st.columns(2)
    sent = stats["sentiment"]
    donut = go.Figure(go.Pie(
        labels=[s.capitalize() for s in sent],
        values=[sent[s]["count"] for s in sent],
        hole=0.64, sort=False,
        marker=dict(colors=[COLORS[s] for s in sent], line=dict(color="#ffffff", width=3)),
        textinfo="percent", textfont=dict(size=14, color="#ffffff"),
    ))
    donut.add_annotation(text=f'<b>{stats["analyzed"]}</b><br><span style="font-size:12px;color:#64748b">rəy</span>',
                         x=0.5, y=0.5, showarrow=False, font=dict(size=26, color="#0f172a"))
    donut.update_layout(title="Ton bölgüsü", height=340, margin=dict(t=50, b=10, l=10, r=10),
                        paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter"),
                        legend=dict(orientation="h", y=-0.05))
    left.plotly_chart(donut, width="stretch")

    topics = stats["topics"]
    bar = go.Figure(go.Bar(
        x=list(topics.values()), y=[f"{TOPIC_ICONS[t]} {TOPIC_LABELS_AZ[t]}" for t in topics],
        orientation="h", marker=dict(color="#2f5bff", cornerradius=8),
        text=list(topics.values()), textposition="outside",
    ))
    bar.update_layout(title="Mövzular üzrə say", height=340, margin=dict(t=50, b=10, l=10, r=30),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter"), yaxis=dict(autorange="reversed"),
                      xaxis=dict(showgrid=True, gridcolor="#e8edf8", zeroline=False))
    right.plotly_chart(bar, width="stretch")


TONE_STYLE = {
    "positive": "background-color:#e3f6ea;color:#15803d;font-weight:700",
    "neutral": "background-color:#fdf3c8;color:#a16207;font-weight:700",
    "negative": "background-color:#fde4e4;color:#b91c1c;font-weight:700",
}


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


def show_table(table: pd.DataFrame) -> None:
    styler = table.style
    color = getattr(styler, "map", None) or styler.applymap  # pandas 2.1+ / köhnə
    styled = color(lambda v: TONE_STYLE.get(v, ""), subset=["Ton"])
    st.dataframe(
        styled, width="stretch", height=400, hide_index=True,
        column_config={
            "Rəy": st.column_config.TextColumn("Rəy", width="large"),
            "Etibarlılıq": st.column_config.ProgressColumn("Etibarlılıq", min_value=0.0, max_value=1.0, format="%.2f"),
            "Sarkazm": st.column_config.CheckboxColumn("Sarkazm"),
            "Yoxla": st.column_config.CheckboxColumn("Yoxla"),
        },
    )


# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    st.markdown("### ⚙️ Parametrlər")
    mode_label = st.radio("Analiz modeli", ["Gemini (LLM)", "Baseline (açar sözlər)"],
                          help="Baseline API açarı tələb etmir, amma daha zəifdir.")
    mode = "llm" if mode_label.startswith("Gemini") else "baseline"
    model_name = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
    sarcasm = True

try:
    analyzer = get_analyzer(mode, model_name, sarcasm)
except MissingAPIKeyError:
    st.error("🔑 Gemini API açarı tapılmadı. Soldakı menyudan Baseline rejimini seçə bilərsiniz.")
    analyzer = None
except Exception as exc:  # noqa: BLE001
    st.error(f"Model yüklənmədi: {exc}")
    analyzer = None

# --------------------------------------------------------------------- HERO
st.markdown(
    """
<div class="hero">
  <div class="hero-icon">💬</div>
  <div>
    <h1>Smart Feedback Analyzer</h1>
    <p>Müştəri rəylərinin tonunu və mövzusunu müəyyən edən AI aləti</p>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

if analyzer is None:
    st.stop()

tab1, tab2 = st.tabs(["💬 Tək rəy", "📊 Toplu analiz"])

# ---------------------------------------------------------------- TAB 1
with tab1:
    st.markdown('<div class="section-title">Rəyi daxil edin</div>', unsafe_allow_html=True)
    st.session_state.setdefault("review_text", "")
    st.text_area("Rəy mətni", key="review_text", height=110, label_visibility="collapsed",
                 placeholder="Məsələn: Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.")

    def _use_example(t: str) -> None:
        st.session_state["review_text"] = t

    st.caption("Nümunələr:")
    ex_cols = st.columns(len(EXAMPLES))
    for i, (col, (label, text)) in enumerate(zip(ex_cols, EXAMPLES)):
        col.button(label, key=f"ex{i}", on_click=_use_example, args=(text,))

    if st.button("🔍 Analiz et", type="primary"):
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

    if st.button("🚀 Toplu analizə başla", type="primary", disabled=not texts):
        bar = st.progress(0.0, text="Analiz gedir...")
        results = analyzer.analyze_bulk(texts, progress=lambda d, t: bar.progress(d / t, text=f"{d}/{t} rəy"))
        bar.empty()
        st.session_state["bulk_results"] = results

    results = st.session_state.get("bulk_results")
    if results:
        stats = summarize(results)
        st.markdown('<div class="section-title">Ümumi mənzərə</div>', unsafe_allow_html=True)
        if stats["analyzed"] == 0:
            st.error("Heç bir rəy analiz edilə bilmədi. Cədvəldəki xətalara baxın.")
        else:
            stat_cards(stats)
            charts(stats)

        st.markdown('<div class="section-title">Ətraflı nəticələr</div>', unsafe_allow_html=True)
        table = results_table(results)
        show_table(table)

        d1, d2, d3, _ = st.columns([1, 1, 1, 2])
        d1.download_button("⬇️ CSV", table.to_csv(index=False).encode("utf-8-sig"),
                           "analysis_results.csv", "text/csv")
        d2.download_button("⬇️ JSON (rəylər)", json.dumps(results, ensure_ascii=False, indent=2),
                           "analysis_results.json", "application/json")
        d3.download_button("⬇️ JSON (statistika)", json.dumps(stats, ensure_ascii=False, indent=2),
                           "statistics.json", "application/json")
