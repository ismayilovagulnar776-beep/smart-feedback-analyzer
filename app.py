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

try:
    for key in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

from src.analyzer import DEFAULT_MODEL, GeminiAnalyzer, MissingAPIKeyError
from src.baseline import BaselineAnalyzer
from src.schemas import SENTIMENT_LABELS_AZ, TOPIC_LABELS_AZ
from src.stats import summarize

MAX_BULK = 300
COLORS = {"positive": "#16a34a", "neutral": "#ca8a04", "negative": "#dc2626"}
EXAMPLES = [
    "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
    "Əla, sifarişim cəmi 3 həftəyə gəldi!",
    "catdirilma cox gec oldu, mehsul da xarab cixdi",
    "Great quality and fast shipping, totally worth the price.",
]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', sans-serif !important; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.4rem; max-width: 1120px; }
.hero { background: linear-gradient(135deg,#0a1766 0%,#1c3fd8 62%,#3b7bff 100%); border-radius:22px; padding:34px 38px; margin-bottom:22px; color:#fff; }
.hero h1 { color:#fff; font-size:2.3rem; font-weight:800; margin:6px 0 4px; }
.hero p { color:#c7d5ff; margin:0; }
.card { background:#fff; border:1px solid #e3e8f5; border-radius:16px; padding:18px 20px; height:100%; }
.card .label { font-size:.72rem; font-weight:700; color:#64748b; margin-bottom:8px; }
.card .value { font-size:1.6rem; font-weight:800; color:#0f172a; }
.card .sub { font-size:.85rem; color:#64748b; margin-top:4px; }
.badge { display:inline-block; padding:6px 16px; border-radius:999px; font-weight:800; }
.badge.positive { background:#e3f6ea; color:#15803d; }
.badge.neutral { background:#fdf3c8; color:#a16207; }
.badge.negative { background:#fde4e4; color:#b91c1c; }
.chip { display:inline-block; padding:5px 14px; margin:3px 6px 3px 0; border-radius:999px; background:#e6edff; color:#1d3fd0; font-weight:700; }
.chip.none { background:#f1f5f9; color:#64748b; }
.meter { height:9px; border-radius:99px; background:#e8edf8; overflow:hidden; margin-top:10px; }
.meter>div { height:100%; border-radius:99px; background:linear-gradient(90deg,#3b7bff,#1c3fd8); }
.stat { border-radius:16px; padding:20px 14px; text-align:center; }
.stat .num { font-size:2.3rem; font-weight:800; }
.stat .lbl { font-weight:600; color:#334155; }
.stat .cnt { font-size:.8rem; color:#64748b; }
.stat.positive { background:#e3f6ea; color:#15803d; }
.stat.neutral { background:#fdf3c8; color:#a16207; }
.stat.negative { background:#fde4e4; color:#b91c1c; }
.warn { background:#fff7e6; border:1px solid #fcd9a0; color:#92400e; border-radius:12px; padding:11px 15px; margin-top:14px; }
.caption { color:#64748b; font-size:.92rem; margin:12px 2px 4px; }
.section-title { font-size:1.12rem; font-weight:800; color:#0f172a; margin:26px 0 10px; }
div.stButton>button { border-radius:12px; font-weight:700; }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid #e3e8f5; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_analyzer(mode: str, model: str, sarcasm: bool):
    if mode == "baseline":
        return BaselineAnalyzer()
    return GeminiAnalyzer(model=model, sarcasm_rules=sarcasm)


def chips(topics: list[str]) -> str:
    if not topics:
        return '<span class="chip none">Mövzu tapılmadı</span>'
    return "".join(
        f'<span class="chip">{TOPIC_LABELS_AZ[t]}</span>'
        for t in topics if t in TOPIC_LABELS_AZ
    )


def card(label: str, value: str, sub: str = "") -> str:
    extra = f'<div class="sub">{sub}</div>' if sub else ""
    return (
        f'<div class="card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div>{extra}</div>'
    )


def show_single(result: dict, sarcasm_enabled: bool = True) -> None:
    if result["status"] != "ok":
        st.error(f"Analiz alınmadı: {result['error']}")
        return

    sentiment = result["sentiment"]
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        f'<div class="card"><div class="label">Ton</div><span class="badge {sentiment}">'
        f'{sentiment.upper()}</span><div class="sub">{SENTIMENT_LABELS_AZ[sentiment]}</div></div>',
        unsafe_allow_html=True,
    )
    percent = int(result["confidence"] * 100)
    c2.markdown(
        f'<div class="card"><div class="label">Etibarlılıq</div><div class="value">'
        f'{result["confidence"]:.2f}</div><div class="meter"><div style="width:{percent}%"></div></div></div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        f'<div class="card"><div class="label">Mövzu</div>{chips(result["topics"])}</div>',
        unsafe_allow_html=True,
    )

    # UI-da da OFF rejimi üçün sarkazm flag-i nəzərə alınmır.
    is_sarcastic = (
        sarcasm_enabled
        and result.get("sarcasm_enabled", True)
        and result.get("is_sarcastic", False)
    )

    if is_sarcastic:
        st.markdown(
            '<div class="warn">🎭 <b>Sarkazm ehtimalı:</b> rəy ironik görünür. '
            'Nəticəni əl ilə yoxlamaq məsləhətdir.</div>',
            unsafe_allow_html=True,
        )
    elif result["needs_review"]:
        st.markdown(
            '<div class="warn">⚠️ <b>Etibarlılıq aşağıdır.</b> Nəticəni əl ilə yoxlayın.</div>',
            unsafe_allow_html=True,
        )

    with st.expander("JSON nəticəsi"):
        st.json({
            key: result[key]
            for key in ("text", "sentiment", "topics", "confidence", "is_sarcastic")
        })


def stat_cards(stats: dict) -> None:
    cols = st.columns(3)
    for col, sentiment in zip(cols, ("positive", "neutral", "negative")):
        data = stats["sentiment"][sentiment]
        col.markdown(
            f'<div class="stat {sentiment}"><div class="num">{data["percent"]:.0f}%</div>'
            f'<div class="lbl">{sentiment.capitalize()}</div>'
            f'<div class="cnt">{data["count"]} rəy</div></div>',
            unsafe_allow_html=True,
        )
    top = stats["top_topic"]
    top_text = f'{TOPIC_LABELS_AZ[top["topic"]]} ({top["count"]})' if top else "yoxdur"
    st.markdown(
        f'<div class="caption">Analiz edilən: <b>{stats["analyzed"]}</b> · '
        f'Ən çox qeyd olunan mövzu: <b>{top_text}</b> · '
        f'Orta etibarlılıq: <b>{stats["avg_confidence"]:.2f}</b> · '
        f'Yoxlama tələb edən: <b>{stats["needs_review_count"]}</b></div>',
        unsafe_allow_html=True,
    )


def charts(stats: dict) -> None:
    left, right = st.columns(2)
    sentiment = stats["sentiment"]
    donut = go.Figure(go.Pie(
        labels=[key.capitalize() for key in sentiment],
        values=[sentiment[key]["count"] for key in sentiment],
        hole=0.62,
        sort=False,
        marker=dict(colors=[COLORS[key] for key in sentiment]),
        textinfo="percent",
    ))
    donut.update_layout(
        title="Ton bölgüsü", height=330,
        margin=dict(t=50, b=10, l=10, r=10),
    )
    left.plotly_chart(donut, use_container_width=True)

    topics = stats["topics"]
    bar = go.Figure(go.Bar(
        x=list(topics.values()),
        y=[TOPIC_LABELS_AZ[key] for key in topics],
        orientation="h",
        text=list(topics.values()),
        textposition="outside",
    ))
    bar.update_layout(
        title="Mövzular üzrə say", height=330,
        margin=dict(t=50, b=10, l=10, r=30),
    )
    right.plotly_chart(bar, use_container_width=True)


def results_table(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Rəy": item["text"],
        "Ton": item["sentiment"],
        "Mövzu": ", ".join(
            TOPIC_LABELS_AZ[t] for t in item["topics"] if t in TOPIC_LABELS_AZ
        ),
        "Etibarlılıq": item["confidence"],
        "Sarkazm": item["is_sarcastic"],
        "Yoxla": item["needs_review"],
        "Dil": item["language"],
        "Status": item["status"] if item["status"] == "ok" else f'xəta: {item["error"]}',
    } for item in results])


# SIDEBAR
with st.sidebar:
    st.markdown("### ⚙️ Parametrlər")
    mode_label = st.radio(
        "Analiz modeli",
        ["Gemini (LLM)", "Baseline (açar sözlər)"],
        help="Baseline API açarı tələb etmir.",
    )
    mode = "llm" if mode_label.startswith("Gemini") else "baseline"
    model_name = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
    sarcasm = True
    if mode == "llm":
        sarcasm = st.toggle(
            "Sarkazm qaydaları",
            value=True,
            help="ON: xüsusi sarkazm qaydaları aktivdir. OFF: sarkazm aşkarlanması deaktivdir.",
        )

try:
    analyzer = get_analyzer(mode, model_name, sarcasm)
except MissingAPIKeyError:
    st.error("🔑 Gemini API açarı tapılmadı. Baseline rejimini seçə bilərsiniz.")
    analyzer = None
except Exception as exc:
    st.error(f"Model yüklənmədi: {exc}")
    analyzer = None

st.markdown(
    '<div class="hero"><h1>Smart Feedback Analyzer</h1>'
    '<p>Müştəri rəylərinin tonunu və mövzusunu müəyyən edən AI aləti</p></div>',
    unsafe_allow_html=True,
)
if analyzer is None:
    st.stop()

# Rejim dəyişəndə əvvəlki rejimin nəticələri silinir.
current_config = (mode, model_name, sarcasm)
if st.session_state.get("active_config") != current_config:
    st.session_state["active_config"] = current_config
    for key in (
        "single_result", "single_result_config",
        "bulk_results", "bulk_results_config",
    ):
        st.session_state.pop(key, None)

metrics_path = Path("results/metrics.json")
if metrics_path.exists():
    tab1, tab2, tab3 = st.tabs(["💬 Tək rəy", "📊 Toplu analiz", "✅ Qiymətləndirmə"])
else:
    tab1, tab2 = st.tabs(["💬 Tək rəy", "📊 Toplu analiz"])
    tab3 = None

with tab1:
    st.markdown('<div class="section-title">Rəyi daxil edin</div>', unsafe_allow_html=True)
    st.session_state.setdefault("review_text", "")
    st.text_area(
        "Rəy mətni",
        key="review_text",
        height=110,
        label_visibility="collapsed",
        placeholder="Məsələn: Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
    )

    def use_example(value: str) -> None:
        st.session_state["review_text"] = value

    st.caption("Nümunələr:")
    example_cols = st.columns(len(EXAMPLES))
    for index, (col, example) in enumerate(zip(example_cols, EXAMPLES)):
        col.button(
            example if len(example) < 34 else example[:32] + "…",
            key=f"example_{index}",
            on_click=use_example,
            args=(example,),
        )

    if st.button("🔍 Analiz et", type="primary"):
        review = st.session_state["review_text"]
        if not review.strip():
            st.warning("Zəhmət olmasa, rəy daxil edin.")
        else:
            with st.spinner("Analiz edilir..."):
                st.session_state["single_result"] = analyzer.analyze(review)
                st.session_state["single_result_config"] = current_config

    if (
        "single_result" in st.session_state
        and st.session_state.get("single_result_config") == current_config
    ):
        st.markdown('<div class="section-title">Nəticə</div>', unsafe_allow_html=True)
        show_single(
            st.session_state["single_result"],
            sarcasm_enabled=(mode == "llm" and sarcasm),
        )

with tab2:
    st.markdown('<div class="section-title">Rəy mənbəyi</div>', unsafe_allow_html=True)
    source = st.radio(
        "Mənbə",
        ["CSV yüklə", "Siyahı yapışdır", "Demo data"],
        horizontal=True,
        label_visibility="collapsed",
    )
    texts: list[str] = []

    if source == "CSV yüklə":
        uploaded = st.file_uploader("CSV faylı", type=["csv"])
        if uploaded is not None:
            try:
                data_frame = pd.read_csv(uploaded)
            except UnicodeDecodeError:
                uploaded.seek(0)
                data_frame = pd.read_csv(uploaded, encoding="latin-1")
            except Exception as exc:
                data_frame = None
                st.error(f"CSV oxunmadı: {exc}")

            if data_frame is not None and not data_frame.empty:
                guess = next(
                    (
                        col for col in data_frame.columns
                        if str(col).lower() in (
                            "text", "review", "rəy", "comment", "summary_az", "review_az"
                        )
                    ),
                    data_frame.columns[0],
                )
                selected_col = st.selectbox(
                    "Rəylərin sütunu",
                    data_frame.columns,
                    index=list(data_frame.columns).index(guess),
                )
                texts = data_frame[selected_col].dropna().astype(str).tolist()
                st.caption(f"{len(texts)} rəy tapıldı.")

    elif source == "Siyahı yapışdır":
        raw_text = st.text_area("Hər sətirdə bir rəy", height=160, key="bulk_paste")
        texts = [line.strip() for line in raw_text.splitlines() if line.strip()]

    else:
        demo_path = Path("data/sample_reviews.csv")
        if demo_path.exists():
            texts = pd.read_csv(demo_path)["text"].dropna().astype(str).tolist()
        else:
            st.warning("data/sample_reviews.csv tapılmadı.")

    if len(texts) > MAX_BULK:
        st.warning(f"Maksimum {MAX_BULK} rəy analiz edilir. İlk {MAX_BULK} götürüldü.")
        texts = texts[:MAX_BULK]

    if st.button("🚀 Toplu analizə başla", type="primary", disabled=not texts):
        progress_bar = st.progress(0.0, text="Analiz gedir...")
        bulk_results = analyzer.analyze_bulk(
            texts,
            progress=lambda done, total: progress_bar.progress(
                done / total, text=f"{done}/{total} rəy"
            ),
        )
        progress_bar.empty()
        st.session_state["bulk_results"] = bulk_results
        st.session_state["bulk_results_config"] = current_config

    results = (
        st.session_state.get("bulk_results")
        if st.session_state.get("bulk_results_config") == current_config
        else None
    )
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
        st.dataframe(table, use_container_width=True, height=380, hide_index=True)
        d1, d2, d3, _ = st.columns([1, 1, 1, 2])
        d1.download_button(
            "⬇️ CSV",
            table.to_csv(index=False).encode("utf-8-sig"),
            "analysis_results.csv",
            "text/csv",
        )
        d2.download_button(
            "⬇️ JSON (rəylər)",
            json.dumps(results, ensure_ascii=False, indent=2),
            "analysis_results.json",
            "application/json",
        )
        d3.download_button(
            "⬇️ JSON (statistika)",
            json.dumps(stats, ensure_ascii=False, indent=2),
            "statistics.json",
            "application/json",
        )

if tab3 is not None:
    with tab3:
        st.markdown('<div class="section-title">Test setində dəqiqlik</div>', unsafe_allow_html=True)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        names = {
            "baseline": "Baseline",
            "llm": "Gemini (sarkazm qaydaları ilə)",
            "llm_no_sarcasm": "Gemini (sarkazm qaydaları olmadan)",
        }
        if not metrics:
            st.info("Nəticə yoxdur. Terminalda python evaluate.py işlədin.")
        else:
            metric_cols = st.columns(len(metrics))
            for col, (key, value) in zip(metric_cols, metrics.items()):
                col.markdown(
                    card(
                        names.get(key, key),
                        f'{value["sentiment_accuracy"]:.0%}',
                        f'Macro F1 {value["sentiment_macro_f1"]:.2f} · {value["n"]} nümunə',
                    ),
                    unsafe_allow_html=True,
                )

            category_frame = pd.DataFrame({
                names.get(key, key): {
                    cat: item["accuracy"] for cat, item in value["by_category"].items()
                }
                for key, value in metrics.items()
            })
            st.markdown('<div class="section-title">Kateqoriya üzrə dəqiqlik</div>', unsafe_allow_html=True)
            st.dataframe(category_frame.style.format("{:.0%}"), use_container_width=True)

            selected_metric = st.selectbox(
                "Confusion matrix",
                list(metrics),
                format_func=lambda key: names.get(key, key),
            )
            st.dataframe(
                pd.DataFrame(metrics[selected_metric]["confusion"]).T.rename_axis("əsl \\ proqnoz"),
                use_container_width=True,
            )
            prediction_path = Path(f"results/predictions_{selected_metric}.csv")
            if prediction_path.exists():
                prediction_frame = pd.read_csv(prediction_path)
                wrong = prediction_frame[~prediction_frame["correct"]]
                st.markdown(
                    f'<div class="section-title">Səhv edilənlər ({len(wrong)})</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    wrong[["category", "text", "sentiment", "pred_sentiment", "confidence"]],
                    use_container_width=True,
                    hide_index=True,
                )
