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
    vector_store = st.selectbox("Vector store", ["none", "qdrant"], index=0)
    qdrant_mode = st.selectbox("Qdrant mode", ["local", "server"], index=0)
    qdrant_url = st.text_input("Qdrant URL", value="http://localhost:6333")
    qdrant_collection = st.text_input("Qdrant collection", value="research_evidence")
    retrieval_mode = st.selectbox("Retrieval mode", ["hybrid", "dense", "sparse"], index=0)
    sparse_backend = st.selectbox("Sparse backend", ["local_bm25", "qdrant_bm25"], index=0)
    bm25_model = st.text_input("BM25 model", value="qdrant/bm25")
    bm25_tokenizer = st.text_input("BM25 tokenizer", value="multilingual")
    hybrid_fusion = st.selectbox("Hybrid fusion", ["rrf"], index=0)
    embedding_model = st.text_input(
        "Embedding model",
        value="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    dense_top_n = st.slider("Dense top-N", min_value=1, max_value=20, value=8)
    sparse_top_n = st.slider("Sparse top-N", min_value=1, max_value=20, value=8)
    final_top_k = st.slider("Final top-K", min_value=1, max_value=10, value=6)
    enable_reranker = st.checkbox("Enable reranker", value=False)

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
                    vector_store=vector_store,
                    qdrant_mode=qdrant_mode,
                    qdrant_url=qdrant_url,
                    qdrant_collection=qdrant_collection,
                    embedding_model=embedding_model,
                    retrieval_mode=retrieval_mode,
                    sparse_backend=sparse_backend,
                    bm25_model=bm25_model,
                    bm25_tokenizer=bm25_tokenizer,
                    hybrid_fusion=hybrid_fusion,
                    dense_top_n=dense_top_n,
                    sparse_top_n=sparse_top_n,
                    final_top_k=final_top_k,
                    enable_reranker=enable_reranker,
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

    tab_dag, tab_tasks, tab_reports, tab_sources, tab_retrieval, tab_review, tab_eval = st.tabs(
        ["DAG", "任务结果", "报告", "搜索与来源", "Retrieval", "Red-Blue", "评估"]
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

    with tab_retrieval:
        st.subheader("Retrieval config")
        st.json(result.get("logs", {}).get("retrieval_config", {}))

        st.subheader("Collection info")
        collection_info = result.get("collection_info") or result.get("logs", {}).get("collection_info", {})
        if collection_info:
            st.json(collection_info)
        else:
            st.info("No vector collection is active.")

        st.subheader("Vector upserts")
        vector_upserts = result.get("vector_upserts", [])
        if vector_upserts:
            st.dataframe(pd.DataFrame(vector_upserts), use_container_width=True, hide_index=True)
        else:
            st.info("No vector upserts. Set vector store to qdrant and enable web search.")

        st.subheader("Retrieval results")
        retrieval_rows = []
        for hit in result.get("retrieval_results", []):
            payload = hit.get("payload", {}) if isinstance(hit, dict) else {}
            retrieval_rows.append(
                {
                    "task_id": hit.get("task_id"),
                    "final_rank": hit.get("final_rank"),
                    "dense_rank": hit.get("dense_rank"),
                    "bm25_rank": hit.get("bm25_rank", hit.get("sparse_rank")),
                    "rrf_score": hit.get("rrf_score"),
                    "rerank_score": hit.get("rerank_score"),
                    "source_id": hit.get("source_id"),
                    "chunk_id": hit.get("chunk_id"),
                    "domain": payload.get("domain"),
                    "memory_type": payload.get("memory_type"),
                    "verification_status": payload.get("verification_status"),
                    "title": hit.get("title"),
                    "url": hit.get("url"),
                }
            )
        if retrieval_rows:
            st.dataframe(pd.DataFrame(retrieval_rows), use_container_width=True, hide_index=True)
            with st.expander("Payload details", expanded=False):
                st.json(result.get("retrieval_results", []))
        else:
            st.info("No retrieval results.")

        st.subheader("Retrieval trace")
        retrieval_traces = result.get("retrieval_traces", [])
        if retrieval_traces:
            for trace in retrieval_traces:
                task_id = trace.get("task_id", "")
                with st.expander(f"{task_id} retrieval stages", expanded=False):
                    st.write("Dense rankings")
                    st.dataframe(pd.DataFrame(trace.get("dense_rankings", [])), use_container_width=True, hide_index=True)
                    st.write("BM25 rankings")
                    st.dataframe(pd.DataFrame(trace.get("bm25_rankings", [])), use_container_width=True, hide_index=True)
                    st.write("RRF rankings")
                    st.dataframe(pd.DataFrame(trace.get("rrf_rankings", [])), use_container_width=True, hide_index=True)
                    st.write("Final rankings")
                    st.dataframe(pd.DataFrame(trace.get("final_rankings", [])), use_container_width=True, hide_index=True)
                    st.json({key: trace.get(key) for key in ("sparse_backend", "bm25_model", "bm25_tokenizer", "fusion_backend", "reranker_model", "reranker_kind", "reranker_skipped", "reranker_fallback")})
        else:
            st.info("No retrieval trace.")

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
