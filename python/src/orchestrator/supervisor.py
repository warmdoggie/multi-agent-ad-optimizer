"""
LangGraph Supervisor — 广告优化闭环的核心编排层。

架构：Supervisor Pattern（动态路由 + 条件分支 + 循环优化）

流程：
  1. Monitor Agent → 采集指标、检测异常
  2. Audience Agent → 受众分析（可与Monitor并行）
  3. Creative Agent → 生成新素材变体
  4. Bidding Agent  → 优化竞价策略
  5. Optimize Agent → 整合所有输出，生成优化方案
  6. 若仍有未解决告警且未达最大迭代数 → 回到步骤1
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import structlog

from ..agents.audience_agent import AudienceAgent
from ..agents.bidding_agent import BiddingAgent
from ..agents.creative_agent import CreativeAgent
from ..agents.monitor_agent import MonitorAgent
from ..agents.optimize_agent import OptimizeAgent
from ..data.mock_data import compute_mock_metrics, generate_full_mock_dataset
from ..models.schemas import CampaignMetrics
from ..rag import LocalRagRetriever

logger = structlog.get_logger()

# LangGraph 是可选依赖
try:
    from langgraph.graph import END, StateGraph
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


# ────────── State Schema ──────────

STATE_SCHEMA = {
    "task": str,
    "campaign_ids": list,
    "metrics": list,
    "new_creatives": list,
    "audience_insights": dict,
    "bidding_decisions": list,
    "optimization_actions": list,
    "budget_allocations": list,
    "alerts": list,
    "agent_messages": list,
    "current_agent": str,
    "iteration": int,
    "max_iterations": int,
    "is_complete": bool,
}


def _merge_lists(old: list, new: list) -> list:
    """状态合并策略：列表追加而非覆盖."""
    if new is None:
        return old
    return new


def _merge_dicts(old: dict, new: dict) -> dict:
    if new is None:
        return old
    merged = dict(old) if old else {}
    merged.update(new)
    return merged


# ────────── Supervisor 构建 ──────────

class AdOptimizerSupervisor:
    """广告优化 Supervisor：编排5个Agent的闭环工作流."""

    def __init__(self, llm: Any = None, db_client: Any = None, ads_client: Any = None) -> None:
        self.db = db_client
        self._trace: list[dict[str, Any]] = []
        self.rag = LocalRagRetriever()
        self.creative = CreativeAgent(llm=llm, rag=self.rag)
        self.audience = AudienceAgent(llm=llm, db_client=db_client)
        self.bidding = BiddingAgent(llm=llm, rag=self.rag)
        self.monitor = MonitorAgent(llm=llm, db_client=db_client)
        self.optimize = OptimizeAgent(llm=llm, ads_client=ads_client)
        self.graph = self._build_graph() if HAS_LANGGRAPH else None

    def _build_graph(self) -> Any:
        """构建 LangGraph 状态图."""
        graph = StateGraph(dict)

        graph.add_node("monitor", lambda state: self._run_agent_node("Monitor Agent", self.monitor.run, state))
        graph.add_node("audience", lambda state: self._run_agent_node("Audience Agent", self.audience.run, state))
        graph.add_node("creative", lambda state: self._run_agent_node("Creative Agent", self.creative.run, state))
        graph.add_node("bidding", lambda state: self._run_agent_node("Bidding Agent", self.bidding.run, state))
        graph.add_node("optimize", lambda state: self._run_agent_node("Optimize Agent", self.optimize.run, state))

        graph.set_entry_point("monitor")
        graph.add_edge("monitor", "audience")
        graph.add_edge("audience", "creative")
        graph.add_edge("creative", "bidding")
        graph.add_edge("bidding", "optimize")

        graph.add_conditional_edges(
            "optimize",
            self._should_continue,
            {"continue": "monitor", "end": END},
        )

        return graph.compile()

    @staticmethod
    def _should_continue(state: dict) -> str:
        """条件分支：是否继续迭代优化."""
        if state.get("is_complete", False):
            return "end"
        iteration = state.get("iteration", 0)
        max_iter = state.get("max_iterations", 3)
        if iteration >= max_iter:
            return "end"
        if state.get("alerts"):
            return "continue"
        return "end"

    def run(self, campaign_ids: list[str] | None = None, max_iterations: int = 3) -> dict:
        """运行完整的优化闭环."""
        self._trace = []
        metrics = self._load_metrics(campaign_ids)

        if campaign_ids and os.getenv("RUN_MODE", "mock") != "live":
            metrics = [m for m in metrics if m.campaign_id in campaign_ids]
        else:
            campaign_ids = [m.campaign_id for m in metrics]

        initial_state = {
            "task": "optimize_campaigns",
            "campaign_ids": campaign_ids,
            "metrics": [m.model_dump() for m in metrics],
            "new_creatives": [],
            "audience_insights": {},
            "bidding_decisions": [],
            "optimization_actions": [],
            "budget_allocations": [],
            "alerts": [],
            "agent_messages": [],
            "current_agent": "",
            "iteration": 0,
            "max_iterations": max_iterations,
            "is_complete": False,
        }

        if self.graph is not None:
            logger.info("supervisor_start_langgraph", campaigns=len(campaign_ids))
            result = self.graph.invoke(initial_state)
        else:
            logger.info("supervisor_start_sequential", campaigns=len(campaign_ids))
            result = self._run_sequential(initial_state)

        report_path = self.write_trace_report(result)
        result["trace_report_path"] = str(report_path)
        return result

    def _run_agent_node(self, agent_name: str, runner: Any, state: dict) -> dict:
        """Run one agent and keep an audit snapshot of its input and output."""
        input_snapshot = self._summarize_state(state)
        output = runner(state)
        merged_state = {**state, **output}
        self._trace.append({
            "agent": agent_name,
            "iteration": state.get("iteration", 0) + 1,
            "input": input_snapshot,
            "output": self._summarize_output(output),
        })
        return merged_state

    def _summarize_state(self, state: dict) -> dict:
        metrics = [
            self._summarize_metric(CampaignMetrics(**m) if isinstance(m, dict) else m)
            for m in state.get("metrics", [])
        ]
        return {
            "task": state.get("task", ""),
            "iteration": state.get("iteration", 0),
            "campaign_ids": state.get("campaign_ids", []),
            "metrics": metrics,
            "alerts": state.get("alerts", []),
            "audience_insights": state.get("audience_insights", {}),
            "new_creatives_count": len(state.get("new_creatives", [])),
            "bidding_decisions_count": len(state.get("bidding_decisions", [])),
            "optimization_actions_count": len(state.get("optimization_actions", [])),
            "budget_allocations_count": len(state.get("budget_allocations", [])),
        }

    @staticmethod
    def _summarize_metric(metric: CampaignMetrics) -> dict:
        return {
            "campaign_id": metric.campaign_id,
            "campaign_name": metric.campaign_name,
            "impressions": metric.impressions,
            "clicks": metric.clicks,
            "conversions": metric.conversions,
            "total_cost": round(metric.total_cost, 2),
            "total_revenue": round(metric.total_revenue, 2),
            "ctr": round(metric.ctr, 4),
            "cvr": round(metric.cvr, 4),
            "cpa": round(metric.cpa, 2) if metric.cpa < float("inf") else None,
            "roas": round(metric.roas, 2),
        }

    def _summarize_output(self, output: dict) -> dict:
        return {
            "alerts": output.get("alerts"),
            "audience_insights": output.get("audience_insights"),
            "new_creatives": output.get("new_creatives"),
            "bidding_decisions": output.get("bidding_decisions"),
            "optimization_actions": output.get("optimization_actions"),
            "budget_allocations": output.get("budget_allocations"),
            "agent_messages_added": output.get("agent_messages", [])[-3:],
            "iteration": output.get("iteration"),
            "is_complete": output.get("is_complete"),
        }

    def write_trace_report(self, result: dict, output_dir: str | Path = "docs/runs") -> Path:
        """Write a Markdown audit report for the latest multi-agent run."""
        report_dir = Path(output_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f"agent_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"

        campaign_ids = result.get("campaign_ids", [])
        original_creatives = self._load_original_creatives(campaign_ids)
        lines = self._build_trace_report_lines(result, original_creatives)
        report_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("agent_trace_report_written", path=str(report_path))
        return report_path

    def _load_original_creatives(self, campaign_ids: list[str]) -> dict[str, list[dict]]:
        if self.db is None or not hasattr(self.db, "get_campaign_creatives"):
            return {}
        rows = self.db.get_campaign_creatives(campaign_ids)
        grouped: dict[str, list[dict]] = {}
        for row in rows:
            grouped.setdefault(row.get("campaign_id", ""), []).append(row)
        return grouped

    def _build_trace_report_lines(
        self,
        result: dict,
        original_creatives: dict[str, list[dict]],
    ) -> list[str]:
        lines = [
            "# 多 Agent 运行审计报告",
            "",
            f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
            f"- 运行模式：{os.getenv('RUN_MODE', 'mock')}",
            f"- 总迭代轮次：{result.get('iteration', 0)}",
            f"- 优化操作数：{len(result.get('optimization_actions', []))}",
            f"- 预算分配数：{len(result.get('budget_allocations', []))}",
            "",
            "## 循环停止逻辑",
            "",
            "当前工作流在没有告警时默认只运行一轮。"
            "只有当 `alerts` 非空且 `iteration < max_iterations` 时，流程才会从 Optimize Agent 回到 Monitor Agent 继续下一轮。"
            "当前项目并不会证明数学意义上的全局最优；它的停止条件是规则判断系统健康，或者达到配置的最大迭代次数。",
            "",
            "## Agent 执行步骤",
        ]

        for index, item in enumerate(self._trace, start=1):
            lines.extend([
                "",
                f"### {index}. {item['agent']} (iteration {item['iteration']})",
                "",
                "#### 接收到的输入",
                "",
                self._format_markdown_json(item["input"]),
                "",
                "#### 输出结果",
                "",
                self._format_markdown_json(item["output"]),
            ])

            if item["agent"] == "Creative Agent":
                lines.extend(self._format_creative_comparison(item, original_creatives))

        lines.extend([
            "",
            "## 最终执行摘要",
            "",
            "```text",
            self.get_summary(result),
            "```",
            "",
        ])
        return lines

    def _format_creative_comparison(
        self,
        trace_item: dict,
        original_creatives: dict[str, list[dict]],
    ) -> list[str]:
        new_creatives = trace_item.get("output", {}).get("new_creatives") or []
        metrics = trace_item.get("input", {}).get("metrics", [])
        campaign_order = [m.get("campaign_id") for m in metrics]
        lines = ["", "#### 创意文案变化", ""]

        if not new_creatives:
            return lines + ["没有生成新的创意文案变体。"]

        for idx, creative in enumerate(new_creatives):
            campaign_id = creative.get("campaign_id") or (campaign_order[idx // 3] if campaign_order else "unknown")
            originals = original_creatives.get(campaign_id, [])
            original = originals[idx % len(originals)] if originals else {}
            original_text = self._creative_text(original)
            new_text = self._creative_text(creative)
            similarity = SequenceMatcher(None, original_text, new_text).ratio() if original_text else 0.0
            change_pct = (1 - similarity) * 100 if original_text else 100.0

            lines.extend([
                f"- Campaign `{campaign_id}` 变体 `{creative.get('ab_group', '?')}`",
                f"  - 原文案：{original_text or '未加载到原始文案'}",
                f"  - 新文案：{new_text}",
                f"  - 预估文本改动比例：{change_pct:.1f}%",
            ])
        return lines

    @staticmethod
    def _creative_text(creative: dict) -> str:
        parts = [
            str(creative.get("headline", "")),
            str(creative.get("description", "")),
            str(creative.get("cta_text", "")),
        ]
        return " | ".join(part for part in parts if part)

    @staticmethod
    def _format_markdown_json(data: Any) -> str:
        return "```json\n" + json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n```"

    def _load_metrics(self, campaign_ids: list[str] | None = None) -> list[CampaignMetrics]:
        """Load campaign metrics from ClickHouse in live mode, otherwise use mock data."""
        if (
            os.getenv("RUN_MODE", "mock") == "live"
            and self.db is not None
            and hasattr(self.db, "get_campaign_metrics")
        ):
            rows = self.db.get_campaign_metrics(campaign_ids)
            if rows:
                logger.info("supervisor_loaded_live_metrics", campaigns=len(rows))
                return [CampaignMetrics(**row) for row in rows]
            logger.warning("supervisor_live_metrics_empty_fallback_mock")

        mock_data = generate_full_mock_dataset()
        return mock_data["metrics"]

    def _run_sequential(self, state: dict) -> dict:
        """无 LangGraph 时的顺序执行回退方案."""
        for iteration in range(state.get("max_iterations", 3)):
            logger.info("sequential_iteration", iteration=iteration + 1)

            state = self._run_agent_node("Monitor Agent", self.monitor.run, state)
            state = self._run_agent_node("Audience Agent", self.audience.run, state)
            state = self._run_agent_node("Creative Agent", self.creative.run, state)
            state = self._run_agent_node("Bidding Agent", self.bidding.run, state)
            state = self._run_agent_node("Optimize Agent", self.optimize.run, state)

            if state.get("is_complete", False):
                break
            if not state.get("alerts"):
                break

        return state

    def get_summary(self, result: dict) -> str:
        """生成人类可读的优化摘要."""
        messages = result.get("agent_messages", [])
        actions = result.get("optimization_actions", [])
        budgets = result.get("budget_allocations", [])
        iterations = result.get("iteration", 0)

        lines = [
            "=" * 60,
            "  多Agent广告优化系统 — 执行报告",
            "=" * 60,
            f"\n总迭代轮次: {iterations}",
            f"优化操作数: {len(actions)}",
            f"预算调整数: {len(budgets)}",
            "\n--- Agent 执行日志 ---",
        ]

        for msg in messages:
            lines.append(f"[{msg.get('agent', '?')}] {msg.get('content', '')}")

        if budgets:
            lines.append("\n--- 预算分配建议 ---")
            for b_data in budgets:
                b = b_data if isinstance(b_data, dict) else b_data
                lines.append(
                    f"  {b.get('campaign_id', '?')}: "
                    f"¥{b.get('current_budget', 0):.0f} → ¥{b.get('recommended_budget', 0):.0f} "
                    f"({b.get('change_pct', 0):+.1f}%) — {b.get('reason', '')}"
                )

        if actions:
            lines.append("\n--- 优化操作列表 ---")
            for a_data in actions:
                a = a_data if isinstance(a_data, dict) else a_data
                lines.append(
                    f"  [{a.get('action_type', '?')}] Campaign {a.get('campaign_id', '?')}: "
                    f"{a.get('reason', '')}"
                )

        lines.append("\n" + "=" * 60)
        return "\n".join(lines)


# ────────── CLI 入口 ──────────

def main() -> None:
    """命令行运行入口."""
    from dotenv import load_dotenv
    load_dotenv()

    llm = None
    api_key = os.getenv("OPENAI_API_KEY", "")
    if api_key and not api_key.startswith("sk-your"):
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.7)
            logger.info("llm_initialized", model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        except ImportError:
            logger.warning("langchain_openai not installed, using mock mode")

    db_client = None
    if os.getenv("RUN_MODE", "mock") == "live":
        from ..data.clickhouse_client import ClickHouseClient
        db_client = ClickHouseClient()

    supervisor = AdOptimizerSupervisor(llm=llm, db_client=db_client)
    result = supervisor.run(max_iterations=2)
    print(supervisor.get_summary(result))


if __name__ == "__main__":
    main()
