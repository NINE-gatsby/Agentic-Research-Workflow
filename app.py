from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from eval.metrics import compute_rule_metrics
from main import run_pipeline
from runtime_profiles import (
    RUNTIME_PROFILE_NAMES,
    check_qdrant_health,
    default_runtime_profile,
    resolve_runtime_profile,
    tavily_key_configured,
)
from streamlit_runtime import (
    PipelineAlreadyRunningError,
    pipeline_is_running,
    run_in_worker,
    write_error_log,
)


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


def request_pipeline_run() -> None:
    if not pipeline_is_running():
        st.session_state["pipeline_running"] = True
        st.session_state["pipeline_run_requested"] = True


st.set_page_config(page_title="DeepResearch-Agent", layout="wide")
st.title("DeepResearch-Agent")

active_pipeline = pipeline_is_running()
if "pipeline_running" not in st.session_state:
    st.session_state["pipeline_running"] = active_pipeline
if "pipeline_run_requested" not in st.session_state:
    st.session_state["pipeline_run_requested"] = False
if st.session_state["pipeline_running"] and not active_pipeline and not st.session_state["pipeline_run_requested"]:
    st.session_state["pipeline_running"] = False

with st.sidebar:
    configured_profile = default_runtime_profile()
    runtime_profile = st.selectbox(
        "Runtime Profile",
        RUNTIME_PROFILE_NAMES,
        index=RUNTIME_PROFILE_NAMES.index(configured_profile),
        key="runtime_profile",
    )
    profile_resolution = resolve_runtime_profile(runtime_profile=runtime_profile)
    provider = st.selectbox("LLM Provider", ["mock", "openai", "deepseek"], index=0)
    concurrency = st.slider("最大并发数", min_value=1, max_value=6, value=3)
    enable_red_blue = st.checkbox("启用 Red-Blue 修复", value=True)
    enable_memory = st.checkbox("启用共享记忆", value=True)
    enable_web_search = st.checkbox("Enable Web Search", value=False)
    search_provider = st.selectbox("Search Provider", ["mock", "tavily"], index=0)
    max_search_results = st.slider("每个查询搜索结果数", min_value=1, max_value=5, value=3)
    max_pages_per_task = st.slider("每个任务最多抓取网页", min_value=1, max_value=6, value=4)

    qdrant_collection = st.text_input(
        "Qdrant collection",
        value=profile_resolution.vector_config.qdrant_collection,
    )
    qdrant_url: str | None = None
    if runtime_profile == "server-native":
        qdrant_url = st.text_input(
            "Qdrant URL",
            value=profile_resolution.vector_config.qdrant_url or "http://127.0.0.1:6333",
            key="server_qdrant_url",
        )
    embedding_model = st.text_input(
        "Embedding model",
        value=profile_resolution.vector_config.embedding_model,
    )
    dense_top_n = st.slider("Dense top-N", min_value=1, max_value=20, value=8)
    sparse_top_n = st.slider("Sparse top-N", min_value=1, max_value=20, value=8)
    final_top_k = st.slider("Final Top-K", min_value=1, max_value=10, value=6)
    enable_reranker = st.checkbox("Enable reranker", value=False)
    enable_context_compression = st.checkbox(
        "Context Compression",
        value=profile_resolution.context_config.enabled,
    )
    researcher_context_budget = st.number_input(
        "Researcher context budget", min_value=500, max_value=20000, value=3500, step=500
    )
    synthesizer_context_budget = st.number_input(
        "Synthesizer context budget", min_value=1000, max_value=40000, value=8000, step=500
    )
    context_candidate_top_k = st.slider("Context Candidate Top-K", min_value=1, max_value=30, value=12)
    max_chunks_per_source = st.slider("Max chunks per source", min_value=1, max_value=6, value=2)
    max_sources_per_domain = st.slider("Max sources per domain", min_value=1, max_value=6, value=2)
    near_duplicate_threshold = st.slider(
        "Near duplicate threshold", min_value=0.70, max_value=1.0, value=0.92, step=0.01
    )
    keep_neighbor_sentences = st.checkbox("保留相邻句", value=True)

runtime_resolution = resolve_runtime_profile(
    runtime_profile=runtime_profile,
    search_provider=search_provider,
    qdrant_url=qdrant_url,
    qdrant_collection=qdrant_collection,
    embedding_model=embedding_model,
    dense_top_n=dense_top_n,
    sparse_top_n=sparse_top_n,
    final_top_k=final_top_k,
    enable_reranker=enable_reranker,
    enable_context_compression=enable_context_compression,
    researcher_context_budget=int(researcher_context_budget),
    synthesizer_context_budget=int(synthesizer_context_budget),
    context_candidate_top_k=int(context_candidate_top_k),
    max_chunks_per_source=int(max_chunks_per_source),
    max_sources_per_domain=int(max_sources_per_domain),
    near_duplicate_threshold=float(near_duplicate_threshold),
    keep_neighbor_sentences=keep_neighbor_sentences,
)
effective_runtime_config = runtime_resolution.to_safe_dict(enable_web_search=enable_web_search)

st.subheader("Effective Runtime Config")
st.json(effective_runtime_config)

qdrant_health = {"healthy": True, "error_type": None}
if runtime_profile == "server-native":
    qdrant_health = check_qdrant_health(runtime_resolution.vector_config.qdrant_url)
    if qdrant_health["healthy"]:
        st.success(
            f"Qdrant healthy: {qdrant_health['url']} "
            f"({qdrant_health['elapsed_seconds']}s)"
        )
    else:
        st.error(
            f"Qdrant unavailable: {qdrant_health['url']} "
            f"({qdrant_health['error_type']})."
        )
        st.code("docker compose -f docker-compose.qdrant.yml up -d", language="powershell")

missing_tavily_key = enable_web_search and search_provider == "tavily" and not tavily_key_configured()
if missing_tavily_key:
    st.error("TAVILY_API_KEY is not configured. Add it to .env before using Tavily search.")

question = st.text_area(
    "研究问题",
    value="分析多 Agent 系统在企业知识库问答中的应用",
    height=120,
)

run_blocked = (
    bool(st.session_state["pipeline_running"])
    or missing_tavily_key
    or (runtime_profile == "server-native" and not qdrant_health["healthy"])
)
st.button(
    "运行 DeepResearch",
    type="primary",
    disabled=run_blocked,
    on_click=request_pipeline_run,
)

if st.session_state.pop("last_pipeline_error", None):
    error_info = st.session_state["last_pipeline_error_display"]
    st.error(error_info["message"])
    st.caption(f"Error log: {error_info['log_path']}")
if st.session_state.pop("last_pipeline_success", False):
    st.success("DeepResearch workflow completed.")

if st.session_state["pipeline_run_requested"]:
    status = st.status("Initializing isolated pipeline worker...", expanded=True)
    try:
        status.write(f"Runtime Profile: {runtime_profile}")
        status.write(f"Retrieval mode: {runtime_resolution.vector_config.retrieval_mode}")
        st.session_state["result"] = run_in_worker(
            lambda: run_pipeline(
                question=question,
                provider=provider,
                concurrency=concurrency,
                enable_red_blue=enable_red_blue,
                enable_memory=enable_memory,
                enable_web_search=enable_web_search,
                search_provider=search_provider,
                max_search_results=max_search_results,
                max_pages_per_task=max_pages_per_task,
                qdrant_url=qdrant_url,
                qdrant_collection=qdrant_collection,
                embedding_model=embedding_model,
                dense_top_n=dense_top_n,
                sparse_top_n=sparse_top_n,
                final_top_k=final_top_k,
                enable_reranker=enable_reranker,
                enable_context_compression=enable_context_compression,
                researcher_context_budget=int(researcher_context_budget),
                synthesizer_context_budget=int(synthesizer_context_budget),
                context_candidate_top_k=int(context_candidate_top_k),
                max_chunks_per_source=int(max_chunks_per_source),
                max_sources_per_domain=int(max_sources_per_domain),
                near_duplicate_threshold=float(near_duplicate_threshold),
                keep_neighbor_sentences=keep_neighbor_sentences,
                runtime_profile=runtime_profile,
                save_outputs=True,
            )
        )
        st.session_state["last_pipeline_success"] = True
        st.session_state.pop("last_pipeline_error_display", None)
        status.update(label="DeepResearch workflow completed.", state="complete", expanded=False)
    except PipelineAlreadyRunningError as exc:
        log_path = write_error_log(exc, runtime_config=effective_runtime_config)
        st.session_state["last_pipeline_error"] = True
        st.session_state["last_pipeline_error_display"] = {
            "message": "A DeepResearch pipeline is already running.",
            "log_path": log_path,
        }
        status.update(label="Pipeline already running.", state="error")
    except Exception as exc:  # noqa: BLE001 - UI records full traceback and shows a concise message.
        log_path = write_error_log(exc, runtime_config=effective_runtime_config)
        st.session_state["last_pipeline_error"] = True
        st.session_state["last_pipeline_error_display"] = {
            "message": f"Run failed ({exc.__class__.__name__}): {str(exc)[:300]}",
            "log_path": log_path,
        }
        status.update(label="DeepResearch workflow failed.", state="error")
    finally:
        st.session_state["pipeline_running"] = False
        st.session_state["pipeline_run_requested"] = False
    st.rerun()

result = st.session_state.get("result")
if result:
    tasks = result["tasks"]
    fetch_summary = result.get("fetch_summary", {})
    context_summary = result.get("context_summary", {})
    summary_columns = st.columns(5)
    summary_columns[0].metric("Tasks", len(tasks))
    summary_columns[1].metric("Search queries", len(result.get("search_queries", [])))
    summary_columns[2].metric("Fetch success", fetch_summary.get("success", 0))
    summary_columns[3].metric("Fetch failed", fetch_summary.get("failed", 0))
    summary_columns[4].metric("Context blocks", context_summary.get("selected_block_count", 0))
    st.caption(
        f"Retrieval: {result.get('runtime_config', {}).get('retrieval_mode', 'n/a')} | "
        f"Report: {result.get('output_paths', {}).get('report', 'not saved')}"
    )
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

    tab_dag, tab_tasks, tab_reports, tab_sources, tab_retrieval, tab_context, tab_review, tab_eval = st.tabs(
        ["DAG", "任务结果", "报告", "搜索与来源", "Retrieval", "Context", "Red-Blue", "评估"]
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

    with tab_context:
        st.subheader("Context compression config")
        st.json(result.get("logs", {}).get("context_config", {}))

        st.subheader("Context summary")
        context_summary = result.get("context_summary") or result.get("logs", {}).get("context_summary", {})
        if context_summary:
            st.json(context_summary)
        else:
            st.info("No ContextPackage was created.")

        context_packages = result.get("context_packages", [])
        if context_packages:
            package_rows = []
            block_rows = []
            discard_rows = []
            for package in context_packages:
                package_rows.append(
                    {
                        "mode": package.get("mode"),
                        "task_id": package.get("task_id"),
                        "candidate_count": package.get("original_candidate_count"),
                        "valid_candidate_count": package.get("valid_candidate_count"),
                        "selected_block_count": package.get("selected_block_count"),
                        "original_tokens": package.get("original_token_count"),
                        "selected_tokens": package.get("selected_token_count"),
                        "compression_ratio": package.get("compression_ratio"),
                        "fallback_used": package.get("fallback_used"),
                        "warnings": "; ".join(package.get("warnings", [])),
                    }
                )
                for block in package.get("evidence_blocks", []):
                    block_rows.append(
                        {
                            "mode": package.get("mode"),
                            "task_id": package.get("task_id"),
                            "context_order": block.get("context_order"),
                            "source_id": block.get("source_id"),
                            "chunk_id": block.get("chunk_id"),
                            "domain": block.get("domain"),
                            "final_rank": block.get("final_rank"),
                            "tokens": block.get("estimated_tokens"),
                            "selected_text": block.get("selected_text"),
                            "url": block.get("url"),
                        }
                    )
                for item in package.get("discarded_items", []):
                    discard_rows.append(
                        {
                            "mode": package.get("mode"),
                            "task_id": package.get("task_id"),
                            "source_id": item.get("source_id"),
                            "chunk_id": item.get("chunk_id"),
                            "reason": item.get("reason"),
                            "detail": item.get("detail"),
                            "original_rank": item.get("original_rank"),
                        }
                    )
            st.write("Packages")
            st.dataframe(pd.DataFrame(package_rows), use_container_width=True, hide_index=True)
            st.write("Evidence blocks")
            if block_rows:
                st.dataframe(pd.DataFrame(block_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No selected evidence blocks.")
            st.write("Discarded evidence")
            if discard_rows:
                st.dataframe(pd.DataFrame(discard_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No discarded evidence records.")
            with st.expander("Raw ContextPackage JSON", expanded=False):
                st.json(context_packages)
        else:
            st.info("No context packages. Enable web search or context compression to inspect this stage.")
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
            if result['output_paths'].get('validation_dir'):
                st.caption(f"Validation: {result['output_paths'].get('validation_dir')}")
