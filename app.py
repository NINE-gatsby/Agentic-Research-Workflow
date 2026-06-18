from __future__ import annotations

import asyncio
from typing import Any

import pandas as pd
import streamlit as st

from eval.metrics import compute_rule_metrics
from main import run_pipeline


def run_async(coro):
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def dag_to_dot(tasks: list[dict[str, Any]]) -> str:
    lines = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fillcolor="#eef5ff"];']
    for task in tasks:
        label = f"{task['id']}\\n{task['title']}\\n{task['status']}"
        lines.append(f'"{task["id"]}" [label="{label}"];')
        for dep in task.get("depends_on", []):
            lines.append(f'"{dep}" -> "{task["id"]}";')
    lines.append("}")
    return "\n".join(lines)


def flatten_issues(red_reviews: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for index, review in enumerate(red_reviews, start=1):
        for issue in review.get("issues", []):
            rows.append({"round": index, **issue})
    return rows


st.set_page_config(page_title="DeepResearch-Agent", layout="wide")
st.title("DeepResearch-Agent")

with st.sidebar:
    provider = st.selectbox("模型选择", ["mock", "openai", "deepseek"], index=0)
    concurrency = st.slider("最大并发数", min_value=1, max_value=6, value=3)
    enable_red_blue = st.checkbox("启用 Red-Blue 修复", value=True)
    enable_memory = st.checkbox("启用共享记忆", value=True)
    enable_web_search = st.checkbox("启用真实搜索", value=False)
    search_provider = st.selectbox("搜索 provider", ["mock", "tavily"], index=0)
    max_search_results = st.slider("每个查询搜索结果数", min_value=1, max_value=5, value=3)
    max_pages_per_task = st.slider("每个任务最多抓取网页", min_value=1, max_value=6, value=4)

question = st.text_area(
    "研究问题",
    value="分析多 Agent 系统在企业知识库问答中的应用",
    height=120,
)

run_clicked = st.button("运行 DeepResearch", type="primary")

if run_clicked:
    with st.spinner("DeepResearch workflow is running..."):
        try:
            st.session_state["result"] = run_async(
                run_pipeline(
                    question=question,
                    provider=provider,
                    concurrency=concurrency,
                    enable_red_blue=enable_red_blue,
                    enable_memory=enable_memory,
                    enable_web_search=enable_web_search,
                    search_provider=search_provider,
                    max_search_results=max_search_results,
                    max_pages_per_task=max_pages_per_task,
                    save_outputs=True,
                )
            )
        except Exception as exc:  # noqa: BLE001 - UI should surface provider/runtime failures.
            st.error(str(exc))

result = st.session_state.get("result")
if result:
    tasks = result["tasks"]
    task_df = pd.DataFrame(
        [
            {
                "id": task["id"],
                "title": task["title"],
                "depends_on": ", ".join(task.get("depends_on", [])),
                "status": task["status"],
                "retry_count": task["retry_count"],
            }
            for task in tasks
        ]
    )

    tab_dag, tab_tasks, tab_reports, tab_sources, tab_review, tab_eval = st.tabs(
        ["DAG", "任务结果", "报告", "搜索与来源", "Red-Blue", "评估"]
    )

    with tab_dag:
        st.graphviz_chart(dag_to_dot(tasks), use_container_width=True)
        st.dataframe(task_df, use_container_width=True, hide_index=True)

    with tab_tasks:
        for item in result["task_results"]:
            task = item["task"]
            with st.expander(f"{task['id']} · {task['title']} · {task['status']}", expanded=False):
                st.json(item["result"])

    with tab_reports:
        st.subheader("初版报告")
        st.markdown(result["initial_report"])
        st.subheader("最终报告")
        st.markdown(result["final_report"])
        st.download_button(
            "下载 Markdown 报告",
            data=result["final_report"].encode("utf-8"),
            file_name="deepresearch_report.md",
            mime="text/markdown",
        )

    with tab_sources:
        st.subheader("搜索查询")
        queries = result.get("search_queries", [])
        if queries:
            st.dataframe(pd.DataFrame({"query": queries}), use_container_width=True, hide_index=True)
        else:
            st.info("No web search queries.")

        st.subheader("来源列表")
        used_sources = result.get("used_sources", [])
        if used_sources:
            st.dataframe(pd.DataFrame(used_sources), use_container_width=True, hide_index=True)
        else:
            st.info("No cited web sources.")

        st.subheader("网页抓取状态")
        fetch_statuses = result.get("fetch_statuses", [])
        if fetch_statuses:
            st.dataframe(pd.DataFrame(fetch_statuses), use_container_width=True, hide_index=True)
        else:
            st.info("No page fetch status.")

    with tab_review:
        issue_rows = flatten_issues(result.get("red_reviews", []))
        if issue_rows:
            st.subheader("Red Agent 审查意见")
            st.dataframe(pd.DataFrame(issue_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No Red Agent issues.")
        if result.get("blue_actions"):
            st.subheader("Blue Agent 修复动作")
            st.dataframe(pd.DataFrame(result["blue_actions"]), use_container_width=True, hide_index=True)
        else:
            st.info("No Blue Agent actions.")

    with tab_eval:
        st.subheader("Evaluator Agent 评分")
        st.json(result["evaluation"])
        st.subheader("规则指标")
        metrics = compute_rule_metrics(
            result["final_report"],
            red_reviews=result.get("red_reviews", []),
        )
        st.json(metrics)
        if result.get("output_paths"):
            st.caption(f"Report: {result['output_paths'].get('report')}")
            st.caption(f"Log: {result['output_paths'].get('log')}")
