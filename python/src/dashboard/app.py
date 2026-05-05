"""
Streamlit 监控仪表板 — 广告投放效果实时可视化。

启动方式: streamlit run python/src/dashboard/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.clickhouse_client import ClickHouseClient
from src.data.mock_data import generate_full_mock_dataset
from src.models.schemas import CampaignMetrics, EventType
from src.orchestrator.supervisor import AdOptimizerSupervisor

load_dotenv()

# ──────────── 页面配置 ────────────

st.set_page_config(
    page_title="Ad Optimizer Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 12px; padding: 20px; color: white; text-align: center;
}
.metric-value { font-size: 2em; font-weight: bold; }
.metric-label { font-size: 0.9em; opacity: 0.8; }
</style>
""", unsafe_allow_html=True)


# ──────────── 数据加载（缓存） ────────────

@st.cache_data(ttl=30)
def load_data(run_mode: str):
    if run_mode == "live":
        client = ClickHouseClient()
        metric_rows = client.get_campaign_metrics()
        if metric_rows:
            metrics = [CampaignMetrics(**row) for row in metric_rows]
            events = client.query("""
                SELECT
                    event_id,
                    campaign_id,
                    creative_id,
                    event_type,
                    cost,
                    revenue,
                    platform,
                    device,
                    country,
                    age_group,
                    gender,
                    event_time
                FROM ad_events
                WHERE event_time >= now() - INTERVAL 7 DAY
                ORDER BY event_time
            """)
            return {
                "campaigns": metrics,
                "creatives": [],
                "events": events,
                "metrics": metrics,
                "source": "live",
            }

    return generate_full_mock_dataset()


@st.cache_data(ttl=30)
def run_optimizer(run_mode: str):
    db_client = ClickHouseClient() if run_mode == "live" else None
    supervisor = AdOptimizerSupervisor(db_client=db_client)
    result = supervisor.run(max_iterations=2)
    summary = supervisor.get_summary(result)
    return result, summary


def build_events_df(events: list) -> pd.DataFrame:
    rows = [e.model_dump() if hasattr(e, "model_dump") else e for e in events]
    return pd.DataFrame(rows)


def simulate_applied_metrics(metrics: list[CampaignMetrics], result: dict) -> list[CampaignMetrics]:
    """Apply optimizer output as a reversible what-if projection.

    This does not write back to ClickHouse. It estimates the next-period effect
    of budget moves, bid changes, creative refreshes, and paused low performers.
    """
    allocations = {
        item["campaign_id"]: item
        for item in result.get("budget_allocations", [])
    }
    actions_by_campaign: dict[str, list[dict]] = {}
    for action in result.get("optimization_actions", []):
        actions_by_campaign.setdefault(action.get("campaign_id", ""), []).append(action)

    projected: list[CampaignMetrics] = []
    for metric in metrics:
        allocation = allocations.get(metric.campaign_id)
        actions = actions_by_campaign.get(metric.campaign_id, [])

        spend_ratio = 1.0
        if allocation and allocation.get("current_budget", 0) > 0:
            spend_ratio = allocation["recommended_budget"] / allocation["current_budget"]
            spend_ratio = max(0.2, min(spend_ratio, 1.8))

        ctr_lift = 1.0
        cvr_lift = 1.0
        cost_factor = 1.0
        revenue_lift = 1.0

        for action in actions:
            action_type = action.get("action_type")
            if action_type == "pause_creative":
                cost_factor *= 0.9
                ctr_lift *= 1.05
                cvr_lift *= 1.03
            elif action_type == "adjust_budget":
                revenue_lift *= 1.05 if spend_ratio > 1 else 1.02
            elif action_type == "start_ab_test":
                ctr_lift *= 1.08
                cvr_lift *= 1.05
            elif action_type in {"refresh_creative", "reduce_bid", "pause_campaign"}:
                ctr_lift *= 1.06
                cost_factor *= 0.95

        projected_clicks = max(
            1 if metric.clicks > 0 else 0,
            round(metric.clicks * spend_ratio * ctr_lift),
        )
        projected_conversions = max(
            1 if metric.conversions > 0 else 0,
            round(metric.conversions * spend_ratio * cvr_lift),
        )

        projected.append(CampaignMetrics(
            campaign_id=metric.campaign_id,
            campaign_name=metric.campaign_name,
            impressions=max(0, round(metric.impressions * spend_ratio)),
            clicks=projected_clicks,
            conversions=projected_conversions,
            total_cost=round(metric.total_cost * spend_ratio * cost_factor, 2),
            total_revenue=round(metric.total_revenue * spend_ratio * revenue_lift, 2),
        ))

    return projected


def build_before_after_df(before: list[CampaignMetrics], after: list[CampaignMetrics]) -> pd.DataFrame:
    after_by_id = {metric.campaign_id: metric for metric in after}
    rows = []
    for old in before:
        new = after_by_id.get(old.campaign_id)
        if new is None:
            continue
        rows.append({
            "Campaign": old.campaign_id,
            "CTR 前": f"{old.ctr:.2%}",
            "CTR 后": f"{new.ctr:.2%}",
            "CVR 前": f"{old.cvr:.2%}",
            "CVR 后": f"{new.cvr:.2%}",
            "CPA 前": f"¥{old.cpa:.1f}" if old.cpa < float("inf") else "N/A",
            "CPA 后": f"¥{new.cpa:.1f}" if new.cpa < float("inf") else "N/A",
            "ROAS 前": f"{old.roas:.2f}",
            "ROAS 后": f"{new.roas:.2f}",
            "花费变化": f"{new.total_cost - old.total_cost:+.0f}",
            "收入变化": f"{new.total_revenue - old.total_revenue:+.0f}",
        })
    return pd.DataFrame(rows)


# ──────────── 主页面 ────────────

def main():
    st.title("🎯 多Agent智能广告投放优化系统")
    st.caption("实时监控 · 智能优化 · 数据驱动")

    run_mode = os.getenv("RUN_MODE", "mock")
    data = load_data(run_mode)
    campaigns = data["campaigns"]
    creatives = data["creatives"]
    events = data["events"]
    metrics: list[CampaignMetrics] = data["metrics"]
    data_source = data.get("source", "mock")

    # ── 侧边栏 ──
    with st.sidebar:
        st.header("⚙️ 控制面板")
        selected_campaigns = st.multiselect(
            "选择Campaign", [c.campaign_id for c in campaigns],
            default=[c.campaign_id for c in campaigns],
        )
        st.divider()
        if st.button("🚀 运行优化Agent", type="primary", use_container_width=True):
            with st.spinner("Agent优化中..."):
                result, summary = run_optimizer(run_mode)
                st.session_state["opt_result"] = result
                st.session_state["opt_summary"] = summary
                st.session_state.pop("simulated_metrics", None)
        st.divider()
        if "opt_result" in st.session_state:
            if st.button("应用建议模拟效果", use_container_width=True):
                st.session_state["simulated_metrics"] = simulate_applied_metrics(
                    metrics,
                    st.session_state["opt_result"],
                )
            if st.button("恢复原始数据", use_container_width=True):
                st.session_state.pop("simulated_metrics", None)
        st.divider()
        if data_source == "live":
            st.success("当前为 live 模式：Dashboard 正在读取 ClickHouse 数据。")
        else:
            st.info("当前为 mock 模式：Dashboard 使用模拟数据演示。")

    display_metrics = st.session_state.get("simulated_metrics", metrics)
    if "simulated_metrics" in st.session_state:
        st.warning("当前展示的是优化建议应用后的模拟效果，未写入 ClickHouse。点击侧边栏“恢复原始数据”可回到原始数据。")

    filtered_metrics = [m for m in display_metrics if m.campaign_id in selected_campaigns]

    # ── 核心指标卡片 ──
    total_imp = sum(m.impressions for m in filtered_metrics)
    total_clk = sum(m.clicks for m in filtered_metrics)
    total_conv = sum(m.conversions for m in filtered_metrics)
    total_cost = sum(m.total_cost for m in filtered_metrics)
    total_rev = sum(m.total_revenue for m in filtered_metrics)
    overall_ctr = total_clk / total_imp if total_imp > 0 else 0
    overall_roas = total_rev / total_cost if total_cost > 0 else 0

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("曝光量", f"{total_imp:,}")
    col2.metric("点击量", f"{total_clk:,}")
    col3.metric("转化量", f"{total_conv:,}")
    col4.metric("CTR", f"{overall_ctr:.2%}")
    col5.metric("花费", f"¥{total_cost:,.0f}")
    col6.metric("ROAS", f"{overall_roas:.2f}")

    st.divider()

    # ── 双栏布局 ──
    left, right = st.columns(2)

    with left:
        st.subheader("📈 Campaign 指标对比")
        df_metrics = pd.DataFrame([
            {
                "Campaign": m.campaign_id,
                "名称": m.campaign_name,
                "曝光": m.impressions,
                "点击": m.clicks,
                "转化": m.conversions,
                "CTR": f"{m.ctr:.2%}",
                "CVR": f"{m.cvr:.2%}",
                "CPA": f"¥{m.cpa:.1f}" if m.cpa < 1e6 else "N/A",
                "ROAS": f"{m.roas:.2f}",
                "花费": f"¥{m.total_cost:.0f}",
            }
            for m in filtered_metrics
        ])
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)

    with right:
        st.subheader("🍩 花费分布")
        fig_pie = px.pie(
            values=[m.total_cost for m in filtered_metrics],
            names=[m.campaign_id for m in filtered_metrics],
            hole=0.4,
        )
        fig_pie.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=350)
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── 趋势图 ──
    st.subheader("📊 7天投放趋势")
    events_df = build_events_df(events)
    if events_df.empty:
        st.info("暂无事件明细数据。")
    else:
        events_df["date"] = pd.to_datetime(events_df["event_time"]).dt.date

        daily = events_df.groupby(["date", "event_type"]).size().reset_index(name="count")
        fig_trend = px.line(daily, x="date", y="count", color="event_type",
                            labels={"count": "事件数", "date": "日期", "event_type": "类型"})
        fig_trend.update_layout(height=350)
        st.plotly_chart(fig_trend, use_container_width=True)

    # ── ROAS 柱状图 ──
    left2, right2 = st.columns(2)
    with left2:
        st.subheader("💰 ROAS 排行")
        roas_data = sorted(filtered_metrics, key=lambda x: x.roas, reverse=True)
        fig_roas = px.bar(
            x=[m.campaign_id for m in roas_data],
            y=[m.roas for m in roas_data],
            labels={"x": "Campaign", "y": "ROAS"},
            color=[m.roas for m in roas_data],
            color_continuous_scale="RdYlGn",
        )
        fig_roas.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_roas, use_container_width=True)

    with right2:
        st.subheader("🎯 CTR vs CVR 散点图")
        fig_scatter = px.scatter(
            x=[m.ctr for m in filtered_metrics],
            y=[m.cvr for m in filtered_metrics],
            size=[m.total_cost for m in filtered_metrics],
            text=[m.campaign_id for m in filtered_metrics],
            labels={"x": "CTR", "y": "CVR"},
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_layout(height=300)
        st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Agent 优化结果 ──
    if "opt_result" in st.session_state:
        st.divider()
        st.subheader("🤖 Agent 优化结果")

        result = st.session_state["opt_result"]
        summary = st.session_state["opt_summary"]
        if result.get("trace_report_path"):
            st.caption(f"Agent审计报告已保存：{result['trace_report_path']}")

        tab1, tab2, tab3, tab4, tab5 = st.tabs(["执行摘要", "预算分配", "优化操作", "Agent日志", "效果模拟"])

        with tab1:
            st.code(summary)

        with tab2:
            budgets = result.get("budget_allocations", [])
            if budgets:
                df_budget = pd.DataFrame(budgets)
                st.dataframe(df_budget, use_container_width=True, hide_index=True)

                fig_budget = go.Figure()
                fig_budget.add_trace(go.Bar(
                    name="当前预算", x=[b["campaign_id"] for b in budgets],
                    y=[b["current_budget"] for b in budgets],
                ))
                fig_budget.add_trace(go.Bar(
                    name="推荐预算", x=[b["campaign_id"] for b in budgets],
                    y=[b["recommended_budget"] for b in budgets],
                ))
                fig_budget.update_layout(barmode="group", height=350)
                st.plotly_chart(fig_budget, use_container_width=True)

        with tab3:
            actions = result.get("optimization_actions", [])
            if actions:
                st.dataframe(pd.DataFrame(actions), use_container_width=True, hide_index=True)

        with tab4:
            for msg in result.get("agent_messages", []):
                agent = msg.get("agent", "?")
                content = msg.get("content", "")
                st.chat_message("assistant", avatar="🤖").write(f"**[{agent}]** {content}")

        with tab5:
            simulated_metrics = simulate_applied_metrics(metrics, result)
            df_compare = build_before_after_df(metrics, simulated_metrics)
            st.dataframe(df_compare, use_container_width=True, hide_index=True)

            before_roas = {m.campaign_id: m.roas for m in metrics}
            after_roas = {m.campaign_id: m.roas for m in simulated_metrics}
            fig_compare = go.Figure()
            fig_compare.add_trace(go.Bar(
                name="优化前 ROAS",
                x=list(before_roas.keys()),
                y=list(before_roas.values()),
            ))
            fig_compare.add_trace(go.Bar(
                name="模拟后 ROAS",
                x=list(after_roas.keys()),
                y=list(after_roas.values()),
            ))
            fig_compare.update_layout(barmode="group", height=350)
            st.plotly_chart(fig_compare, use_container_width=True)


if __name__ == "__main__":
    main()
