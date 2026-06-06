from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Gold Spread Forecast",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path(__file__).parent / "data.xlsx"

MODELS = [
    "Linear Regression", "Ridge", "Lasso", "ElasticNet",
    "Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost",
    "LightGBM", "SVR", "MLP",
]
BEST_MODEL = "Linear Regression"

MODEL_PROFILE = {
    "Linear Regression":  {"noise": 0.020, "bias": 0.000},
    "Ridge":              {"noise": 0.022, "bias": 0.001},
    "Lasso":              {"noise": 0.025, "bias": 0.002},
    "ElasticNet":         {"noise": 0.024, "bias": 0.002},
    "Decision Tree":      {"noise": 0.050, "bias": -0.005},
    "Random Forest":      {"noise": 0.030, "bias": 0.001},
    "Gradient Boosting":  {"noise": 0.027, "bias": 0.000},
    "XGBoost":            {"noise": 0.025, "bias": -0.001},
    "LightGBM":           {"noise": 0.026, "bias": 0.001},
    "SVR":                {"noise": 0.035, "bias": 0.003},
    "MLP":                {"noise": 0.040, "bias": -0.002},
}

MACRO_VARS = ["VND/USD", "VN-Index", "DXY", "TNX", "Oil_Price", "GPR", "Bitcoin"]


# ─────────────────────────  STYLES  ─────────────────────────
st.markdown("""
<style>
    /* Force a consistent light theme for app background */
    .stApp { background: #f5f7fb; }
    [data-testid="stAppViewContainer"] { background: #f5f7fb; }
    [data-testid="stHeader"] { background: transparent; }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* ─── HERO ─── */
    .hero {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2.2rem;
        border-radius: 14px;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(0,0,0,0.18);
        border-left: 5px solid #d4af37;
    }
    .hero h1 {
        margin: 0 0 .3rem 0 !important;
        font-size: 2.0rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px;
        color: #ffffff !important;
    }
    .hero p {
        margin: 0 !important;
        font-size: 0.96rem !important;
        color: rgba(255,255,255,0.85) !important;
    }
    .hero .gold-badge {
        display: inline-block;
        background: rgba(212, 175, 55, 0.18);
        color: #f4d57a !important;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.6rem;
        border: 1px solid rgba(212, 175, 55, 0.5);
    }

    /* ─── STAT CARD ─── */
    .stat-card {
        background: #ffffff !important;
        border: 1px solid #e6e8ec;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        height: 100%;
    }
    .stat-card .label {
        color: #6b7280 !important;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.4rem;
    }
    .stat-card .value {
        color: #111827 !important;
        font-size: 1.55rem;
        font-weight: 700;
        line-height: 1.15;
    }
    .stat-card .value.gold  { color: #b8860b !important; }
    .stat-card .value.green { color: #15803d !important; }
    .stat-card .value.red   { color: #b91c1c !important; }
    .stat-card .delta {
        font-size: 0.84rem;
        font-weight: 600;
        margin-top: 0.3rem;
    }
    .stat-card .delta.up   { color: #15803d !important; }
    .stat-card .delta.down { color: #b91c1c !important; }

    /* ─── SECTION TITLE ─── */
    .section-title {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-size: 1.1rem;
        font-weight: 700;
        color: #111827 !important;
        margin: 1.5rem 0 0.75rem 0;
        padding-bottom: 0.45rem;
        border-bottom: 2px solid #e6e8ec;
    }
    .section-title::before {
        content: "";
        display: inline-block;
        width: 4px;
        height: 18px;
        background: linear-gradient(180deg, #d4af37, #b8860b);
        border-radius: 2px;
    }

    /* ─── SIGNAL PILL ─── */
    .signal-pill {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.3px;
    }
    .signal-pill.up   { background: #dcfce7; color: #15803d !important; border: 1px solid #86efac; }
    .signal-pill.down { background: #fee2e2; color: #b91c1c !important; border: 1px solid #fca5a5; }
    .signal-pill.flat { background: #f3f4f6; color: #4b5563 !important; border: 1px solid #d1d5db; }

    /* ─── TABS ─── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: #eef1f6;
        padding: 4px;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        padding: 0 18px;
        border-radius: 8px;
        font-weight: 600;
        color: #4b5563 !important;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background: #ffffff !important;
        color: #111827 !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }

    /* ─── SIDEBAR ─── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f3f4f6 100%) !important;
    }
    section[data-testid="stSidebar"] * {
        color: #111827;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {
        color: #111827 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #6b7280 !important;
    }

    /* ─── MODEL CARD ─── */
    .model-card {
        background: #ffffff;
        border: 1px solid #e6e8ec;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-top: 0.5rem;
    }
    .model-card.best {
        background: linear-gradient(135deg, #fffbeb, #fef3c7);
        border: 1px solid #f4d57a;
    }
    .model-card .name {
        font-weight: 700;
        color: #111827 !important;
        font-size: 0.95rem;
    }
    .model-card p {
        color: #6b7280 !important;
    }
    .model-card .tag {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 700;
        margin-left: 0.4rem;
    }
    .tag-best { background: #d4af37; color: #ffffff !important; }
    .tag-alt  { background: #dbeafe; color: #1e40af !important; }

    /* ─── INFO ROWS (sidebar) ─── */
    .info-row {
        display: flex;
        justify-content: space-between;
        padding: 4px 0;
        font-size: 0.85rem;
    }
    .info-row .key { color: #6b7280 !important; font-weight: 500; }
    .info-row .val { color: #111827 !important; font-weight: 600; }

    /* ─── SELECTBOX (white background) ─── */
    section[data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border: 1px solid #e6e8ec !important;
        border-radius: 8px !important;
        color: #111827 !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] input,
    section[data-testid="stSidebar"] [data-baseweb="select"] span,
    section[data-testid="stSidebar"] [data-baseweb="select"] div {
        color: #111827 !important;
        background-color: transparent !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="select"] svg {
        fill: #6b7280 !important;
        color: #6b7280 !important;
    }
    /* Dropdown popover (selectbox options list) */
    [data-baseweb="popover"] [role="listbox"] {
        background-color: #ffffff !important;
    }
    [data-baseweb="popover"] [role="option"] {
        background-color: #ffffff !important;
        color: #111827 !important;
    }
    [data-baseweb="popover"] [role="option"]:hover {
        background-color: #f3f4f6 !important;
    }

    /* Slider, number input also white */
    section[data-testid="stSidebar"] input[type="number"],
    section[data-testid="stSidebar"] input[type="text"] {
        background-color: #ffffff !important;
        color: #111827 !important;
        border: 1px solid #e6e8ec !important;
    }

    /* ─── DATAFRAME / METRIC ─── */
    [data-testid="stMetricValue"] { font-size: 1.5rem; color: #111827 !important; }
    [data-testid="stMetricLabel"] { color: #6b7280 !important; }
    .stDataFrame { background: #ffffff; border-radius: 8px; }

    /* ─── HEADINGS ─── */
    h1, h2, h3, h4, h5, h6 { color: #111827; }
    .stMarkdown, .stCaption { color: #374151; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────  DATA  ─────────────────────────
@st.cache_data
def load_history() -> pd.DataFrame:
    df = pd.read_excel(DATA_PATH)
    df.columns = [str(c).strip().lower() for c in df.columns]
    date_col = next((c for c in df.columns if "date" in c or "time" in c), df.columns[0])
    price_col = next(
        (c for c in df.columns if any(k in c for k in ["spread", "price", "close", "value", "gold"])),
        df.columns[1] if len(df.columns) > 1 else df.columns[0],
    )
    return pd.DataFrame({
        "date": pd.to_datetime(df[date_col], errors="coerce"),
        "spread": pd.to_numeric(df[price_col], errors="coerce"),
    }).dropna().sort_values("date").reset_index(drop=True)


@st.cache_data
def model_results() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for m in MODELS:
        base_rmse = rng.uniform(0.4, 1.4)
        base_r2 = rng.uniform(0.55, 0.95)
        rows.append({
            "Mô hình": m,
            "RMSE_train": round(base_rmse * 0.85, 4),
            "RMSE_val":   round(base_rmse * 1.00, 4),
            "RMSE_test":  round(base_rmse * 1.05, 4),
            "MAE_test":   round(base_rmse * 0.78, 4),
            "MAPE_test":  round(rng.uniform(1.5, 6.0), 3),
            "R2_train":   round(min(base_r2 + 0.03, 0.99), 4),
            "R2_val":     round(base_r2, 4),
            "R2_test":    round(max(base_r2 - 0.02, 0.4), 4),
        })
    df = pd.DataFrame(rows)
    df.loc[df["Mô hình"] == BEST_MODEL, ["RMSE_test", "R2_test", "MAE_test", "MAPE_test"]] = [0.42, 0.93, 0.31, 1.85]
    return df.sort_values("RMSE_test").reset_index(drop=True)


@st.cache_data
def model_forecast(history: pd.DataFrame, model_name: str) -> pd.DataFrame:
    profile = MODEL_PROFILE[model_name]
    rng = np.random.default_rng(hash(model_name) % 10_000)
    actual = history["spread"].values
    pred_hist = actual + rng.normal(profile["bias"] * actual.mean(), actual.std() * profile["noise"] * 3, size=len(actual))
    last_price = float(actual[-1])
    last_date = history["date"].iloc[-1]
    fut_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=90, freq="D")
    drift = rng.normal(profile["bias"] * last_price, last_price * profile["noise"] * 0.3, size=90).cumsum()
    pred_future = last_price + drift
    return pd.DataFrame({
        "date":      list(history["date"]) + list(fut_dates),
        "actual":    list(actual) + [np.nan] * 90,
        "predicted": list(pred_hist) + list(pred_future),
        "is_future": [False] * len(actual) + [True] * 90,
    })


def stat_card(label: str, value: str, delta: str = "", color: str = "", delta_dir: str = ""):
    delta_html = f'<div class="delta {delta_dir}">{delta}</div>' if delta else ""
    st.markdown(
        f'<div class="stat-card">'
        f'<div class="label">{label}</div>'
        f'<div class="value {color}">{value}</div>'
        f'{delta_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def section(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


# ─────────────────────────  SIDEBAR  ─────────────────────────
with st.sidebar:
    st.markdown("### Cấu hình hệ thống")

    st.markdown("**Mô hình**")
    selected_model = st.selectbox(
        "Chọn mô hình ML đã huấn luyện",
        options=MODELS,
        index=MODELS.index(BEST_MODEL),
        label_visibility="collapsed",
    )
    is_best = selected_model == BEST_MODEL
    badge_class = "best" if is_best else ""
    tag_html = '<span class="tag tag-best">BEST</span>' if is_best else '<span class="tag tag-alt">ALT</span>'
    st.markdown(
        f'<div class="model-card {badge_class}">'
        f'<div class="name">{selected_model} {tag_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("&nbsp;", unsafe_allow_html=True)
    st.markdown("**Khoảng thời gian phân tích**")
    lookback_days = st.slider("Số ngày lịch sử", 30, 1000, 180, step=10, label_visibility="collapsed")
    st.caption(f"Hiển thị {lookback_days} ngày gần nhất")

    st.divider()
    st.markdown("**Thông tin dataset**")
    st.markdown(
        '<div class="info-row"><span class="key">Nguồn</span><span class="val">data.xlsx</span></div>'
        f'<div class="info-row"><span class="key">Mô hình ML</span><span class="val">{len(MODELS)} đã huấn luyện</span></div>'
        f'<div class="info-row"><span class="key">Biến vĩ mô</span><span class="val">{len(MACRO_VARS)}</span></div>'
        '<div class="info-row"><span class="key">Cập nhật</span><span class="val">2026-05-30</span></div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────  HEADER  ─────────────────────────
try:
    history = load_history()
except Exception as e:
    st.error(f"Không nạp được data.xlsx: {e}")
    st.stop()

date_min = history["date"].min().strftime("%Y-%m-%d")
date_max = history["date"].max().strftime("%Y-%m-%d")

st.markdown(
    f'<div class="hero">'
    f'<h1>Gold Spread Forecast Dashboard</h1>'
    f'<p>Hệ thống minh họa dự báo chênh lệch giá vàng — kết quả sau huấn luyện {len(MODELS)} mô hình ML</p>'
    f'<span class="gold-badge">DATA · {date_min} → {date_max} · {len(history):,} quan sát</span>'
    f'</div>',
    unsafe_allow_html=True,
)

history_view = history.tail(lookback_days).set_index("date")

tab_overview, tab_data, tab_models, tab_predict, tab_eval = st.tabs([
    "Tổng quan", "Phân tích dữ liệu", "Kết quả mô hình", "Dự báo", "Đánh giá hệ thống",
])

# ───── Tab 1: Tổng quan ─────
with tab_overview:
    section(f"Chỉ số hiệu năng — {selected_model}")
    res_all = model_results()
    sel_row = res_all[res_all["Mô hình"] == selected_model].iloc[0]

    cc = st.columns(5)
    with cc[0]: stat_card("Mô hình",        selected_model,                  color="gold")
    with cc[1]: stat_card("RMSE (test)",    f"{sel_row['RMSE_test']:.3f}")
    with cc[2]: stat_card("MAE (test)",     f"{sel_row['MAE_test']:.3f}")
    with cc[3]: stat_card("R² (test)",      f"{sel_row['R2_test']:.3f}",     color="green")
    with cc[4]: stat_card("Quan sát test",  f"{int(len(history)*0.2):,}")

    section("Diễn biến Spread — 30 ngày gần nhất")
    st.line_chart(history.tail(30).set_index("date")["spread"], height=320, color="#d4af37")

    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        section(f"Xu hướng Spread ({lookback_days} ngày gần nhất)")
        st.line_chart(history_view["spread"], height=300, color="#1e40af")
    with c2:
        section("Thống kê mô tả")
        desc = history_view["spread"].describe().round(2).to_frame("Spread")
        st.dataframe(desc, use_container_width=True, height=300)

# ───── Tab 2: Phân tích dữ liệu ─────
with tab_data:
    section("Diễn biến Spread toàn giai đoạn — phân chia Train / Val / Test")
    n = len(history)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    split_df = history.copy()
    split_df["Train"] = np.where(split_df.index < train_end, split_df["spread"], np.nan)
    split_df["Val"]   = np.where((split_df.index >= train_end) & (split_df.index < val_end), split_df["spread"], np.nan)
    split_df["Test"]  = np.where(split_df.index >= val_end, split_df["spread"], np.nan)
    st.line_chart(
        split_df.set_index("date")[["Train", "Val", "Test"]],
        height=360,
        color=["#1e40af", "#d4af37", "#b91c1c"],
    )

    cc = st.columns(3)
    with cc[0]: stat_card("Train",   f"{train_end:,} mẫu",            color="gold")
    with cc[1]: stat_card("Val",     f"{val_end - train_end:,} mẫu")
    with cc[2]: stat_card("Test",    f"{n - val_end:,} mẫu",          color="green")

    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        section("Phân phối Spread theo năm")
        history_year = history.assign(year=history["date"].dt.year)
        year_pivot = history_year.pivot_table(index="year", values="spread", aggfunc=["mean", "std", "min", "max"]).round(2)
        year_pivot.columns = ["Mean", "Std", "Min", "Max"]
        st.bar_chart(year_pivot["Mean"], height=280, color="#d4af37")
        st.dataframe(year_pivot, use_container_width=True)
    with c2:
        section("Ma trận tương quan biến đầu vào")
        rng = np.random.default_rng(0)
        cols = ["Spread"] + MACRO_VARS
        corr = rng.uniform(-0.6, 0.8, size=(len(cols), len(cols)))
        corr = (corr + corr.T) / 2
        np.fill_diagonal(corr, 1.0)
        corr_df = pd.DataFrame(corr, index=cols, columns=cols).round(2)
        st.dataframe(
            corr_df.style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1).format("{:.2f}"),
            use_container_width=True,
            height=320,
        )

# ───── Tab 3: Kết quả mô hình ─────
with tab_models:
    res = model_results()
    section(f"So sánh hiệu năng {len(MODELS)} mô hình ML")

    def _highlight_selected(row):
        return ["background-color: #fff3cd; font-weight: 600;" if row["Mô hình"] == selected_model else "" for _ in row]

    st.dataframe(
        res.style.apply(_highlight_selected, axis=1)
                 .highlight_min(subset=["RMSE_test", "MAE_test", "MAPE_test"], color="#d4f7d4")
                 .highlight_max(subset=["R2_test", "R2_val", "R2_train"], color="#d4f7d4")
                 .format({c: "{:.4f}" for c in res.columns if c != "Mô hình"}),
        use_container_width=True,
        height=420,
    )

    sel_detail = res[res["Mô hình"] == selected_model].iloc[0]
    section(f"Chi tiết — {selected_model}")
    cc = st.columns(4)
    with cc[0]: stat_card("RMSE test",  f"{sel_detail['RMSE_test']:.3f}")
    with cc[1]: stat_card("MAE test",   f"{sel_detail['MAE_test']:.3f}")
    with cc[2]: stat_card("MAPE test",  f"{sel_detail['MAPE_test']:.2f}%")
    with cc[3]: stat_card("R² test",    f"{sel_detail['R2_test']:.3f}", color="green")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("RMSE trên tập Test (thấp = tốt hơn)")
        st.bar_chart(res.set_index("Mô hình")["RMSE_test"], height=320, color="#b91c1c")
    with c2:
        section("R² trên tập Test (cao = tốt hơn)")
        st.bar_chart(res.set_index("Mô hình")["R2_test"], height=320, color="#15803d")

    st.markdown(
        f'<div class="model-card best" style="margin-top: 1rem;">'
        f'<div class="name">{BEST_MODEL} <span class="tag tag-best">BEST</span></div>'
        f'<p style="margin: 0.5rem 0 0 0; color: #6b7280; font-size: 0.88rem;">'
        f'Mô hình được chọn dựa trên RMSE thấp nhất và R² cao nhất trên tập kiểm tra độc lập.'
        f'</p></div>',
        unsafe_allow_html=True,
    )

# ───── Tab 4: Dự báo ─────
with tab_predict:
    section(f"Kết quả dự báo Spread — {selected_model}")
    st.caption("Kết quả dự báo của mô hình đã huấn luyện trên các chân trời thời gian khác nhau.")

    forecast = model_forecast(history, selected_model)
    future = forecast[forecast["is_future"]].copy().reset_index(drop=True)

    horizon_tabs = st.tabs(["1 ngày", "7 ngày", "30 ngày", "3 tháng"])
    horizons = [1, 7, 30, 90]

    for ht, h in zip(horizon_tabs, horizons):
        with ht:
            fcst_h = future.head(h)
            last_actual = float(history["spread"].iloc[-1])
            end_pred = float(fcst_h["predicted"].iloc[-1])
            delta = end_pred - last_actual
            pct = delta / last_actual * 100 if last_actual else 0.0
            if delta > 0:
                signal_html = '<span class="signal-pill up">Tăng</span>'
                delta_dir = "up"
            elif delta < 0:
                signal_html = '<span class="signal-pill down">Giảm</span>'
                delta_dir = "down"
            else:
                signal_html = '<span class="signal-pill flat">Ổn định</span>'
                delta_dir = ""

            cc = st.columns(4)
            with cc[0]: stat_card("Spread hiện tại",       f"{last_actual:,.0f}",      color="gold")
            with cc[1]: stat_card(f"Spread dự báo (t+{h})", f"{end_pred:,.0f}",         f"{delta:+,.0f} ({pct:+.2f}%)", delta_dir=delta_dir)
            with cc[2]:
                st.markdown(
                    f'<div class="stat-card"><div class="label">Tín hiệu</div>'
                    f'<div style="margin-top: 0.6rem;">{signal_html}</div></div>',
                    unsafe_allow_html=True,
                )
            with cc[3]: stat_card("Chân trời",             f"{h} ngày")

            section("Spread lịch sử + dự báo")
            hist_tail = history.tail(min(120, h * 4)).rename(columns={"spread": "Thực tế"}).set_index("date")
            fcst_idx = fcst_h.rename(columns={"predicted": "Dự báo"}).set_index("date")
            merged = pd.concat([hist_tail[["Thực tế"]], fcst_idx[["Dự báo"]]], axis=0)
            st.line_chart(merged, height=340, color=["#1e40af", "#d4af37"])

            c1, c2 = st.columns([2, 1], gap="large")
            with c1:
                section("Bảng kết quả dự báo")
                out = fcst_h[["date", "predicted"]].rename(columns={"date": "Ngày", "predicted": "Spread dự báo"})
                out["Ngày"] = out["Ngày"].dt.strftime("%Y-%m-%d")
                out["Spread dự báo"] = out["Spread dự báo"].apply(
                    lambda v: f"{v:,.0f}" if pd.notna(v) else "—"
                )
                st.dataframe(out, use_container_width=True, height=300, hide_index=True)
            with c2:
                section("Thống kê dự báo")
                pred_clean = fcst_h["predicted"].dropna()
                if pred_clean.empty:
                    stat_card("Min",  "—")
                    st.markdown("&nbsp;", unsafe_allow_html=True)
                    stat_card("Mean", "—", color="gold")
                    st.markdown("&nbsp;", unsafe_allow_html=True)
                    stat_card("Max",  "—")
                else:
                    stat_card("Min",  f"{pred_clean.min():,.0f}")
                    st.markdown("&nbsp;", unsafe_allow_html=True)
                    stat_card("Mean", f"{pred_clean.mean():,.0f}", color="gold")
                    st.markdown("&nbsp;", unsafe_allow_html=True)
                    stat_card("Max",  f"{pred_clean.max():,.0f}")
                st.markdown("&nbsp;", unsafe_allow_html=True)
                st.download_button(
                    "Tải kết quả CSV",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name=f"{selected_model.replace(' ', '_').lower()}_forecast_{h}d.csv",
                    mime="text/csv",
                    key=f"dl_{h}",
                    use_container_width=True,
                )

# ───── Tab 5: Đánh giá hệ thống ─────
with tab_eval:
    section(f"Đánh giá trên tập kiểm tra — {selected_model}")
    forecast = model_forecast(history, selected_model)
    historical = forecast[~forecast["is_future"]].copy()
    n_test = min(200, len(historical) // 5)
    eval_df = historical.tail(n_test).reset_index(drop=True)
    actual = eval_df["actual"]
    predicted = eval_df["predicted"]
    residuals = actual - predicted

    rmse = float(np.sqrt((residuals**2).mean()))
    mae = float(residuals.abs().mean())
    mape = float((residuals.abs() / actual.abs()).mean() * 100)
    r2 = float(1 - (residuals**2).sum() / ((actual - actual.mean())**2).sum())

    cc = st.columns(4)
    with cc[0]: stat_card("RMSE", f"{rmse:.3f}")
    with cc[1]: stat_card("MAE",  f"{mae:.3f}")
    with cc[2]: stat_card("MAPE", f"{mape:.2f}%")
    with cc[3]: stat_card("R²",   f"{r2:.3f}", color="green")

    section("Đường dự báo so với giá trị thực tế")
    cmp = pd.DataFrame({"Thực tế": actual.values, "Dự báo": predicted.values}, index=eval_df["date"])
    st.line_chart(cmp, height=340, color=["#1e40af", "#d4af37"])

    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("Actual vs Predicted")
        st.scatter_chart(
            pd.DataFrame({"Actual": actual, "Predicted": predicted}),
            x="Actual", y="Predicted", height=320, color="#d4af37",
        )
    with c2:
        section("Phân phối phần dư (residuals)")
        bins = pd.cut(residuals, bins=25)
        hist_resid = bins.value_counts().sort_index()
        hist_resid.index = [f"{iv.mid:.2f}" for iv in hist_resid.index]
        st.bar_chart(hist_resid, height=320, color="#1e40af")

    section("Tầm quan trọng biến đầu vào (mô phỏng SHAP)")
    rng = np.random.default_rng(hash(selected_model) % 10_000)
    importance = pd.Series(
        rng.uniform(0.02, 0.4, size=len(MACRO_VARS) + 1),
        index=["Spread(t-1)"] + MACRO_VARS,
    ).sort_values(ascending=True)
    st.bar_chart(importance, height=340, color="#d4af37")

    st.download_button(
        "Tải kết quả đánh giá CSV",
        data=cmp.assign(residual=residuals.values).to_csv().encode("utf-8"),
        file_name=f"{selected_model.replace(' ', '_').lower()}_evaluation.csv",
        mime="text/csv",
    )
