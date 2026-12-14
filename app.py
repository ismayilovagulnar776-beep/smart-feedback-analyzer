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
EXAMPLES = [
    "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
    "Əla, sifarişim cəmi 3 həftəyə gəldi!",
    "catdirilma cox gec oldu, mehsul da xarab cixdi",
    "Great quality and fast shipping, totally worth the price.",
]

# ------------------------------------------------------------------ DİZAYN
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', sans-serif !important; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.4rem; max-width: 1120px; }

.hero { background: linear-gradient(135deg, #0a1766 0%, #1c3fd8 62%, #3b7bff 100%);
        border-radius: 22px; padding: 34px 38px; margin-bottom: 22px; color: #fff;
        box-shadow: 0 14px 34px rgba(28, 63, 216, .25); }
.hero .eyebrow { letter-spacing: .18em; font-size: .72rem; font-weight: 600; color: #9db6ff; text-transform: uppercase; }
.hero h1 { color: #fff; font-size: 2.3rem; font-weight: 800; margin: 6px 0 4px 0; padding: 0; line-height: 1.15; }
.hero p { color: #c7d5ff; margin: 0 0 14px 0; font-size: 1.02rem; }
.pill { display: inline-block; padding: 5px 13px; margin-right: 8px; border-radius: 999px; font-size: .78rem; font-weight: 600;
        background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28); color: #fff; }

.card { background: #fff; border: 1px solid #e3e8f5; border-radius: 16px; padding: 18px 20px; height: 100%;
        box-shadow: 0 2px 10px rgba(15, 23, 42, .04); }
.card .label { font-size: .72rem; font-weight: 700; letter-spacing: .1em; color: #64748b; text-transform: uppercase; margin-bottom: 8px; }
.card .value { font-size: 1.6rem; font-weight: 800; color: #0f172a; line-height: 1.2; }
.card .sub { font-size: .85rem; color: #64748b; margin-top: 2px; }

.badge { display: inline-block; padding: 6px 16px; border-radius: 999px; font-weight: 800; font-size: 1.05rem; letter-spacing: .04em; }
.badge.positive { background: #e3f6ea; color: #15803d; }
.badge.neutral  { background: #fdf3c8; color: #a16207; }
.badge.negative { background: #fde4e4; color: #b91c1c; }

.chip { display: inline-block; padding: 5px 14px; margin: 3px 6px 3px 0; border-radius: 999px; background: #e6edff; color: #1d3fd0; font-weight: 700; font-size: .9rem; }
.chip.none { background: #f1f5f9; color: #64748b; font-weight: 500; }

.meter { height: 9px; border-radius: 99px; background: #e8edf8; overflow: hidden; margin-top: 10px; }
.meter > div { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #3b7bff, #1c3fd8); }

.stat { border-radius: 16px; padding: 20px 14px; text-align: center; }
.stat .num { font-size: 2.3rem; font-weight: 800; line-height: 1.1; }
.stat .lbl { font-weight: 600; color: #334155; margin-top: 2px; }
.stat .cnt { font-size: .8rem; color: #64748b; }
.stat.positive { background: #e3f6ea; } .stat.positive .num { color: #15803d; }
.stat.neutral  { background: #fdf3c8; } .stat.neutral  .num { color: #a16207; }
.stat.negative { background: #fde4e4; } .stat.negative .num { color: #b91c1c; }

.warn { background: #fff7e6; border: 1px solid #fcd9a0; color: #92400e; border-radius: 12px; padding: 11px 15px; margin-top: 14px; font-size: .92rem; }
.caption { color: #64748b; font-size: .92rem; margin: 12px 2px 4px 2px; }
.section-title { font-size: 1.12rem; font-weight: 800; color: #0f172a; margin: 26px 0 10px 0; }

div.stButton > button { border-radius: 12px; font-weight: 700; padding: .55rem 1.3rem; border: 1px solid #cdd8f5; }
div.stButton > button[kind="primary"] { background: linear-gradient(135deg, #1c3fd8, #3b7bff); border: 0; color: #fff; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; font-weight: 700; padding: 10px 18px; }
textarea { border-radius: 12px !important; }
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
    return "".join(f'<span class="chip">{TOPIC_LABELS_AZ[t]}</span>' for t in topics)


def card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>{sub_html}</div>'


def show_single(r: dict) -> None:
    if r["status"] != "ok":
        st.error(f"Analiz alınmadı: {r['error']}")
        return
    s = r["sentiment"]
    c1, c2, c3 = st.columns([1, 1, 1.4])
    c1.markdown(
        f'<div class="card"><div class="label">Ton</div>'
        f'<span class="badge {s}">{s.upper()}</span>'
        f'<div class="sub" style="margin-top:8px">{SENTIMENT_LABELS_AZ[s]}</div></div>',
        unsafe_allow_html=True,
    )
    pct = int(r["confidence"] * 100)
    c2.markdown(
        f'<div class="card"><div class="label">Etibarlılıq</div><div class="value">{r["confidence"]:.2f}</div>'
        f'<div class="meter"><div style="width:{pct}%"></div></div></div>',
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
            f'<div class="stat {s}"><div class="num">{d["percent"]:.0f}%</div>'
            f'<div class="lbl">{s.capitalize()}</div><div class="cnt">{d["count"]} rəy</div></div>',
            unsafe_allow_html=True,
        )
    top = stats["top_topic"]
    top_txt = f'{TOPIC_LABELS_AZ[top["topic"]]} ({top["count"]})' if top else "yoxdur"
    st.markdown(
        f'<div class="caption">Analiz edilən rəy sayı: <b>{stats["analyzed"]}</b> · '
        f'Ən çox qeyd olunan mövzu: <b>{top_txt}</b> · '
        f'Orta etibarlılıq: <b>{stats["avg_confidence"]:.2f}</b> · '
        f'Yoxlama tələb edən: <b>{stats["needs_review_count"]}</b>'
        + (f' · <span style="color:#b91c1c">Xəta: {stats["errors"]}</span>' if stats["errors"] else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def charts(stats: dict) -> None:
    left, right = st.columns(2)
    sent = stats["sentiment"]
    donut = go.Figure(go.Pie(
        labels=[s.capitalize() for s in sent],
        values=[sent[s]["count"] for s in sent],
        hole=0.62, sort=False,
        marker=dict(colors=[COLORS[s] for s in sent]),
        textinfo="percent", textfont=dict(size=14),
    ))
    donut.update_layout(title="Ton bölgüsü", height=330, margin=dict(t=50, b=10, l=10, r=10),
                        paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter"),
                        legend=dict(orientation="h", y=-0.05))
    left.plotly_chart(donut, width="stretch")

    topics = stats["topics"]
    bar = go.Figure(go.Bar(
        x=list(topics.values()), y=[TOPIC_LABELS_AZ[t] for t in topics],
        orientation="h", marker_color="#2f5bff", text=list(topics.values()), textposition="outside",
    ))
    bar.update_layout(title="Mövzular üzrə say", height=330, margin=dict(t=50, b=10, l=10, r=30),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter"), yaxis=dict(autorange="reversed"),
                      xaxis=dict(showgrid=True, gridcolor="#e8edf8"))
    right.plotly_chart(bar, width="stretch")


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
    st.markdown("### ⚙️ Parametrlər")
    mode_label = st.radio("Analiz modeli", ["Gemini (LLM)", "Baseline (açar sözlər)"],
                          help="Baseline API açarı tələb etmir, amma daha zəifdir.")
    mode = "llm" if mode_label.startswith("Gemini") else "baseline"
    model_name = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
    sarcasm = True
    if mode == "llm":
        sarcasm = st.toggle("Sarkazm qaydaları", value=True,
                            help="Söndürsəniz prompt-dan sarkazm göstərişi çıxarılır (ablation üçün).")
        st.caption(f"Model: `{model_name}`")
    st.divider()
    st.caption("Mövzular: Qiymət · Xidmət · Keyfiyyət · Çatdırılma")
    st.caption("Dillər: Azərbaycanca (diakritiksiz də), English, Русский")

try:
    analyzer = get_analyzer(mode, model_name, sarcasm)
except MissingAPIKeyError as exc:
    st.error(f"🔑 {exc}\n\nAçarı `.env` faylına əlavə edin, yaxud soldakı menyudan **Baseline** rejimini seçin.")
    analyzer = None
except Exception as exc:  # noqa: BLE001
    st.error(f"Model yüklənmədi: {exc}")
    analyzer = None

# --------------------------------------------------------------------- HERO
st.markdown(
    f"""
<div class="hero">
  <div class="eyebrow">AI Engineering · NV ProjectLab</div>
  <h1>Smart Feedback Analyzer</h1>
  <p>Müştəri rəylərinin tonunu və mövzusunu müəyyən edən AI aləti</p>
  <span class="pill">{mode_label}</span><span class="pill">Azərbaycan dili</span><span class="pill">JSON · CSV export</span>
</div>
""",
    unsafe_allow_html=True,
)

if analyzer is None:
    st.stop()

tab1, tab2, tab3 = st.tabs(["💬 Tək rəy", "📊 Toplu analiz", "✅ Qiymətləndirmə"])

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
    for i, (col, ex) in enumerate(zip(ex_cols, EXAMPLES)):
        col.button(ex if len(ex) < 34 else ex[:32] + "…", key=f"ex{i}", on_click=_use_example, args=(ex,))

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
            st.caption(f"Demo: {len(texts)} Azərbaycanca rəy (`data/sample_reviews.csv`).")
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
        st.dataframe(table, width="stretch", height=380, hide_index=True)

        d1, d2, d3, _ = st.columns([1, 1, 1, 2])
        d1.download_button("⬇️ CSV", table.to_csv(index=False).encode("utf-8-sig"),
                           "analysis_results.csv", "text/csv")
        d2.download_button("⬇️ JSON (rəylər)", json.dumps(results, ensure_ascii=False, indent=2),
                           "analysis_results.json", "application/json")
        d3.download_button("⬇️ JSON (statistika)", json.dumps(stats, ensure_ascii=False, indent=2),
                           "statistics.json", "application/json")

# ---------------------------------------------------------------- TAB 3
with tab3:
    st.markdown('<div class="section-title">Test setində dəqiqlik</div>', unsafe_allow_html=True)
    mpath = Path("results/metrics.json")
    if not mpath.exists():
        st.info("Hələ nəticə yoxdur. Terminalda işə salın: `python evaluate.py`")
    else:
        metrics = json.loads(mpath.read_text(encoding="utf-8"))
        names = {"baseline": "Baseline", "llm": "Gemini", "llm_no_sarcasm": "Gemini (sarkazm qaydasız)"}
        cols = st.columns(len(metrics))
        for col, (key, m) in zip(cols, metrics.items()):
            col.markdown(card(names.get(key, key), f'{m["sentiment_accuracy"]:.0%}',
                              f'Macro F1 {m["sentiment_macro_f1"]:.2f} · {m["n"]} nümunə'),
                         unsafe_allow_html=True)

        st.markdown('<div class="section-title">Kateqoriya üzrə dəqiqlik</div>', unsafe_allow_html=True)
        cat = pd.DataFrame({names.get(k, k): {c: v["accuracy"] for c, v in m["by_category"].items()}
                            for k, m in metrics.items()})
        st.dataframe(cat.style.format("{:.0%}"), width="stretch")

        pick = st.selectbox("Confusion matrix", list(metrics), format_func=lambda k: names.get(k, k))
        st.dataframe(pd.DataFrame(metrics[pick]["confusion"]).T.rename_axis("əsl \\ proqnoz"), width="stretch")

        pred_file = Path(f"results/predictions_{pick}.csv")
        if pred_file.exists():
            pred = pd.read_csv(pred_file)
            wrong = pred[~pred["correct"]]
            st.markdown(f'<div class="section-title">Səhv edilənlər ({len(wrong)})</div>', unsafe_allow_html=True)
            st.dataframe(wrong[["category", "text", "sentiment", "pred_sentiment", "confidence"]],
                         width="stretch", hide_index=True)
