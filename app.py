from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.forecasting import (
    MODEL_LABELS,
    infer_datetime_candidates,
    infer_target_column,
    list_data_files,
    prepare_series,
    read_table,
    run_forecast_pipeline,
)


ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "outputs"


st.set_page_config(page_title="AIDC 电力预测工作台", page_icon="AIDC", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {border: 1px solid #d8dee8; border-radius: 8px; padding: 0.8rem 0.9rem; background: #fbfcfe;}
    div[data-testid="stDataFrame"] {border: 1px solid #d8dee8; border-radius: 8px;}
    .small-note {color: #526070; font-size: 0.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_local_file(path: str) -> pd.DataFrame:
    return read_table(Path(path))


@st.cache_data(show_spinner=False)
def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    return read_table(uploaded_file)


@st.cache_data(show_spinner="正在训练模型并回测...")
def cached_pipeline(
    csv_signature: str,
    df: pd.DataFrame,
    target_column: str,
    datetime_column: str | None,
    horizon: int,
    validation_size: int,
    selected_models: list[str],
    mlp_epochs: int,
):
    prepared = prepare_series(df, target_column=target_column, datetime_column=datetime_column)
    result = run_forecast_pipeline(
        prepared.series,
        prepared.freq,
        horizon=horizon,
        validation_size=validation_size,
        selected_models=selected_models,
        mlp_epochs=mlp_epochs,
    )
    return prepared, result


def plot_history_forecast(series: pd.Series, forecast: pd.DataFrame, target_name: str) -> go.Figure:
    hist = series.tail(min(len(series), 24 * 45))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="历史", mode="lines", line=dict(color="#1f6f8b", width=1.8)))
    fig.add_trace(go.Scatter(x=forecast["时间"], y=forecast["预测值"], name="预测", mode="lines", line=dict(color="#d05a2a", width=2.2)))
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast["时间"], forecast["时间"][::-1]]),
            y=pd.concat([forecast["上界P90"], forecast["下界P10"][::-1]]),
            fill="toself",
            fillcolor="rgba(208,90,42,0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="P10-P90",
        )
    )
    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis_title=target_name,
        xaxis_title="时间",
    )
    return fig


def plot_validation(validation: pd.DataFrame, target_name: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=validation["时间"], y=validation["实际值"], name="实际值", mode="lines", line=dict(color="#20242a", width=2)))
    for col in validation.columns:
        if col not in {"时间", "实际值"}:
            width = 2.4 if col == "验证集加权集成" else 1.25
            fig.add_trace(go.Scatter(x=validation["时间"], y=validation[col], name=col, mode="lines", line=dict(width=width)))
    fig.update_layout(
        height=390,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis_title=target_name,
        xaxis_title="验证集时间",
    )
    return fig


def plot_hourly_error(validation: pd.DataFrame) -> go.Figure:
    work = validation[["时间", "实际值", "验证集加权集成"]].copy()
    work["hour"] = pd.to_datetime(work["时间"]).dt.hour
    work["abs_error"] = (work["验证集加权集成"] - work["实际值"]).abs()
    grouped = work.groupby("hour", as_index=False)["abs_error"].mean()
    fig = go.Figure(go.Bar(x=grouped["hour"], y=grouped["abs_error"], marker_color="#577590", name="平均绝对误差"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="小时", yaxis_title="MAE")
    return fig


def data_signature(df: pd.DataFrame) -> str:
    return f"{df.shape}-{tuple(df.columns)}-{pd.util.hash_pandas_object(df.head(500), index=True).sum()}"


def render_business_explainer() -> None:
    st.subheader("AIDC 对储能行业的核心改变")
    st.markdown(
        """
        AIDC 可以理解为 AI 数据中心，它把电力系统里的数据中心负荷从“相对平稳的 IT 用电”变成了“高功率、高可靠性、快速波动、集中接入”的新型大负荷。对储能行业来说，变化不是单一的“多卖电池”，而是从备用电源、削峰填谷、并网友好、绿电消纳到交易优化的一整套价值重构。

        第一层是芯片/服务器侧的毫秒级缓冲，作用是吸收 GPU 训练和推理带来的瞬时功率跳变，降低对机架供电和 UPS 的冲击。

        第二层是机架或服务器级储能，作用是把局部波动先在机房内部消化，避免所有波动直接传到配电柜和变压器。

        第三层是数据中心级 UPS 和电池系统，传统作用是断电备份；AIDC 场景下会进一步变成可调节资产，用于电压穿越、短时频率响应、需量控制和峰值容量管理。

        第四层是园区级或电网侧 BESS，作用是把数据中心从“纯负荷”变成“可协同负荷”：低价时充电、高价时放电，配合光伏/风电提升绿电占比，也能参与辅助服务。

        第五层是预测和调度软件，正是你做智能体和 AI 应用最容易切入的部分：负荷预测、电价预测、储能 SOC 优化、需求响应策略、容量报价、异常告警、运维问答和自动报表，都可以做成智能体工具链。
        """
    )


def render_method_notes(feature_names: list[str]) -> None:
    st.subheader("模型方法")
    st.markdown(
        """
        当前实现优先保证本地可运行，所以没有强依赖深度学习框架。模型组合包括：

        - 季节基线：用昨日/上周同小时作为最低可解释基准。
        - 岭回归：把小时、星期、月份、滞后项和滚动统计组合成可解释的机器学习模型。
        - KNN 相似日：寻找历史上形态相近的小时，适合捕捉节律型负荷和电价。
        - MLP 神经网络：用 NumPy 实现两层前馈神经网络，模拟轻量深度学习非线性拟合。
        - 验证集加权集成：按各模型在验证集 MAE 的倒数自动分配权重，减少单模型失误。

        对电价预测尤其重要的是回测、集成和区间预测。电价有尖峰、负价和制度突变，不能只看一条点预测线；本应用用验证集残差生成 P10-P90 经验区间。
        """
    )
    with st.expander("当前特征"):
        st.write(", ".join(feature_names))
    with st.expander("参考资料"):
        st.markdown(
            """
            - IEA, Energy and AI: https://www.iea.org/reports/energy-and-ai/executive-summary
            - Grid Integration of AI Data Centers, arXiv 2603.00415: https://arxiv.org/abs/2603.00415
            - Deep Learning for Electricity Price Forecasting, arXiv 2602.10071: https://arxiv.org/abs/2602.10071
            - Temporal Fusion Transformer, arXiv 1912.09363: https://arxiv.org/abs/1912.09363
            - PatchTST, arXiv 2211.14730: https://arxiv.org/abs/2211.14730
            - Distributional Neural Networks for EPF, arXiv 2207.02832: https://arxiv.org/abs/2207.02832
            """
        )


st.title("AIDC 电力负荷 / 电价预测工作台")

with st.sidebar:
    st.header("数据")
    data_files = list_data_files(ROOT)
    uploaded = st.file_uploader("上传 CSV/XLSX", type=["csv", "xlsx", "xls"])
    if uploaded is not None:
        df = load_uploaded_file(uploaded)
        source_label = uploaded.name
    else:
        if not data_files:
            st.stop()
        file_options = {file.name: file for file in data_files}
        selected_file = st.selectbox("本地数据文件", options=list(file_options), index=0)
        df = load_local_file(str(file_options[selected_file]))
        source_label = selected_file

    numeric_columns = [str(col) for col in df.columns if pd.to_numeric(df[col], errors="coerce").notna().sum() > 0]
    default_target = infer_target_column(df)
    target_column = st.selectbox("预测目标列", numeric_columns, index=numeric_columns.index(default_target))

    dt_candidates = ["自动识别"] + infer_datetime_candidates(df)
    datetime_choice = st.selectbox("时间列", dt_candidates, index=0)
    datetime_column = None if datetime_choice == "自动识别" else datetime_choice

    st.header("预测")
    horizon = st.slider("预测步数", min_value=24, max_value=24 * 14, value=24 * 7, step=24)
    validation_days = st.slider("回测窗口（天）", min_value=7, max_value=120, value=30, step=1)
    selected_labels = st.multiselect(
        "模型",
        options=list(MODEL_LABELS.values()),
        default=list(MODEL_LABELS.values()),
    )
    inverse_labels = {v: k for k, v in MODEL_LABELS.items()}
    selected_models = [inverse_labels[label] for label in selected_labels]
    mlp_epochs = st.slider("MLP 训练轮数", min_value=10, max_value=120, value=30, step=10)
    run_button = st.button("运行预测", type="primary", use_container_width=True)

if not selected_models:
    st.warning("请至少选择一个模型。")
    st.stop()

prepared = None
result = None

if run_button or "last_result" not in st.session_state:
    try:
        prepared, result = cached_pipeline(
            data_signature(df),
            df,
            target_column,
            datetime_column,
            horizon,
            validation_days * 24,
            selected_models,
            mlp_epochs,
        )
        st.session_state["last_result"] = (prepared, result, source_label)
    except Exception as exc:
        st.error(f"预测失败：{exc}")
        st.stop()
else:
    prepared, result, source_label = st.session_state["last_result"]

assert prepared is not None and result is not None

series = prepared.series
forecast = result["forecast"]
validation = result["validation"]
metrics = result["metrics"]
weights = result["weights"]

OUTPUT_DIR.mkdir(exist_ok=True)
forecast_path = OUTPUT_DIR / "forecast_latest.csv"
forecast.to_csv(forecast_path, index=False, encoding="utf-8-sig")

tab_forecast, tab_profile, tab_business, tab_method = st.tabs(["预测工作台", "数据画像", "AIDC 储能逻辑", "方法说明"])

with tab_forecast:
    c1, c2, c3, c4 = st.columns(4)
    best = metrics.iloc[0]
    c1.metric("最佳回测 MAE", f"{best['MAE']:.3f}")
    c2.metric("最佳回测 RMSE", f"{best['RMSE']:.3f}")
    c3.metric("最佳回测 sMAPE", f"{best['sMAPE%']:.2f}%")
    c4.metric("数据频率", str(prepared.freq))

    st.plotly_chart(plot_history_forecast(series, forecast, prepared.target_column), use_container_width=True)
    st.dataframe(forecast, use_container_width=True, hide_index=True)
    st.download_button(
        "下载预测结果 CSV",
        forecast.to_csv(index=False, encoding="utf-8-sig"),
        file_name="forecast_latest.csv",
        mime="text/csv",
    )

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("验证集对比")
        st.plotly_chart(plot_validation(validation, prepared.target_column), use_container_width=True)
    with right:
        st.subheader("模型排名")
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        st.subheader("集成权重")
        st.dataframe(weights, use_container_width=True, hide_index=True)

with tab_profile:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("原始行数", f"{prepared.raw_rows:,}")
    c2.metric("清洗后点数", f"{prepared.clean_rows:,}")
    c3.metric("补齐缺口", f"{prepared.missing_rows_added:,}")
    c4.metric("重复时间戳", f"{prepared.duplicated_timestamps:,}")
    st.markdown(f"<p class='small-note'>数据源：{source_label}；时间识别：{prepared.datetime_source}；目标列：{prepared.target_column}</p>", unsafe_allow_html=True)
    st.line_chart(series.tail(min(len(series), 24 * 30)))
    st.plotly_chart(plot_hourly_error(validation), use_container_width=True)
    st.dataframe(df.head(200), use_container_width=True, hide_index=True)

with tab_business:
    render_business_explainer()

with tab_method:
    render_method_notes(result["feature_names"])
