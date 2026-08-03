# Agentic Research Workflow

> 面向复杂研究任务的多 Agent 工作流系统。  
> 本项目将一次性大模型生成过程拆解为「任务规划 → DAG 并发执行 → 共享记忆 → 报告生成 → 对抗式修复 → 自动评估」的完整 Agent 工程闭环。

---

## 1. 项目简介

Agentic Research Workflow 是一个面向复杂研究问题的多智能体研究报告生成系统。用户输入一个复杂问题后，系统会自动拆解为多个子任务，并按照任务依赖关系进行并发执行；每个子任务由 Researcher Agent 生成结构化结果并写入共享记忆，随后由 Synthesizer Agent 汇总为 Markdown 报告；最后通过 Critic-Refiner 机制进行质量审查与修复，并由 Evaluator Agent 给出自动评分。

本项目定位为 **Agent 开发岗 / 大模型应用开发岗的面试展示型原型项目**，重点展示多 Agent 工作流编排、DAG 调度、状态管理、共享记忆、结构化输出解析、报告修复和自动评估等工程能力。

---

## 2. 核心特性

- **多 Agent 工作流**：包含 Planner、Researcher、Synthesizer、Critic、Refiner、Evaluator 等角色。
- **DAG 任务调度**：基于 `depends_on` 表达任务依赖，按依赖关系执行可运行任务。
- **异步并发执行**：基于 `asyncio + Semaphore` 控制并发，避免无限并发导致 API 限流或成本失控。
- **9 状态任务生命周期**：支持 `PENDING / READY / RUNNING / SUCCESS / FAILED / TIMEOUT / RETRYING / DEGRADED / CANCELLED`。
- **失败恢复机制**：支持 `timeout`、`retry`、`degraded fallback`，避免单个子任务失败拖垮全局流程。
- **共享记忆检索**：基于 SQLite 保存子任务结果，结合 HashingVectorizer / numpy cosine similarity 实现轻量级记忆检索。
- **可选联网检索**：Researcher 可通过 Mock / Tavily 搜索网页，抓取正文并生成可追溯 Evidence。
- **Qdrant 混合检索**：可选将 EvidenceChunk 写入 Qdrant Local/Server，支持 Dense、legacy local BM25、Qdrant native BM25 sparse vector、RRF 和 Reranker。
- **内联来源引用**：Synthesizer 支持 `[S1]`、`[S2]` 形式的报告引用，并在末尾输出“参考来源”。
- **上下文压缩**：通过 top-k 过滤、重要句抽取、数字/引用/定义句保留，降低长链路任务上下文冗余。
- **Critic-Refiner 修复闭环**：Critic 输出结构化 issues，Refiner 执行 `ADD / DELETE / MODIFY / VERIFY` 修复。
- **JSON fallback 解析**：针对 LLM 输出不稳定问题，支持直接 JSON、Markdown JSON 代码块、混合文本 JSON 片段解析。
- **自动评估**：结合规则指标与 LLM-as-Judge 五维评分，评估报告质量。
- **Mock 模式可运行**：无 API Key 也可以完整演示项目流程。
- **CLI + Streamlit 双入口**：支持命令行运行和可视化页面展示。

---

## 3. 系统架构

```mermaid
flowchart TB
    U["用户研究问题"] --> P["Planner Agent<br/>任务拆解"]
    P --> T["ResearchTask 列表<br/>depends_on DAG"]
    T --> D["DAGScheduler<br/>asyncio + Semaphore"]
    D --> S1["StateMachine<br/>9 状态生命周期"]
    D --> R["Researcher Agent<br/>子任务研究"]
    R --> WEB["retrieval/<br/>Search + Fetch + Parse"]
    WEB --> EVD["EvidenceSource / EvidenceChunk"]
    R --> M["MemoryStore<br/>SQLite + 轻量 embedding"]
    M --> C["ContextCompressor<br/>上下文压缩"]
    R --> O["任务结果"]
    EVD --> O
    O --> SYN["Synthesizer Agent<br/>报告合成"]
    M --> SYN
    SYN --> IR["初版 Markdown 报告"]
    IR --> CRI["Critic Agent<br/>质量审查"]
    CRI --> REF["Refiner Agent<br/>报告修复"]
    REF --> FR["最终报告"]
    FR --> EV["Evaluator Agent<br/>五维评分"]
    FR --> MET["Rule Metrics<br/>规则指标"]
    EV --> OUT["outputs/reports<br/>outputs/logs"]
    MET --> OUT
```

---

## 4. 项目流程

```text
用户问题
  ↓
Planner Agent 拆解 4-6 个子任务
  ↓
DAGScheduler 校验任务依赖并调度
  ↓
Researcher Agent 并发执行子任务
  ↓
可选：搜索网页、抓取正文、形成 Evidence
  ↓
MemoryStore 写入共享记忆
  ↓
Synthesizer Agent 生成初版报告
  ↓
Critic Agent 审查事实性、逻辑性、引用质量、完整性
  ↓
Refiner Agent 根据 high severity issues 修复报告
  ↓
Evaluator Agent 输出五维评分
  ↓
保存 Markdown 报告和 JSON 日志
```

---

## 5. 技术栈

| 模块 | 技术 |
|---|---|
| 语言 | Python |
| Agent 工作流 | Planner / Researcher / Synthesizer / Critic / Refiner / Evaluator |
| 异步调度 | asyncio、Semaphore |
| DAG 校验 | networkx / DFS fallback |
| 共享记忆 | SQLite |
| 轻量检索 | scikit-learn HashingVectorizer、numpy cosine similarity |
| 证据向量检索 | Qdrant Local/Server、sentence-transformers、Qdrant BM25 sparse vector、legacy local BM25、RRF、Reranker |
| 联网检索 | httpx、trafilatura / BeautifulSoup fallback、Tavily API |
| LLM 接入 | OpenAI-compatible API |
| 模型后端 | mock / OpenAI / DeepSeek |
| Web UI | Streamlit |
| 配置管理 | python-dotenv |
| 测试 | pytest |

---

## 6. 目录结构

```text
agentic-research-workflow/
├── app.py                    # Streamlit 可视化入口
├── main.py                   # CLI 入口与主 pipeline
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── agents/                   # 多 Agent 实现
├── workflow/                 # DAG 调度与状态机
├── memory/                   # 共享记忆与上下文压缩
├── retrieval/                # 搜索、网页抓取、正文解析、Evidence 与引用格式化
├── context/                  # Query-aware Evidence 上下文构建与压缩
├── llm/                      # LLM 客户端与 JSON 解析
├── eval/                     # 评估模块
├── prompts/                  # 各 Agent Prompt
├── data/                     # 示例知识库与小型 benchmark
├── tests/                    # 单元测试
└── outputs/                  # 运行输出，默认不上传 GitHub
```

---

## 7. 快速开始

### 7.1 克隆项目

```bash
git clone https://github.com/<username>/Agentic-Research-Workflow.git
cd agentic-research-workflow
```

### 7.2 创建虚拟环境

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

macOS / Linux：

```bash
python -m venv .venv
source .venv/bin/activate
```

### 7.3 安装依赖

```bash
pip install -r requirements.txt
```

---

## 8. 环境变量配置

项目提供 `.env.example` 作为配置示例。你可以复制一份为 `.env`。

Windows PowerShell：

```powershell
Copy-Item .env.example .env
```

macOS / Linux：

```bash
cp .env.example .env
```

Mock 模式不需要 API Key：

```env
LLM_PROVIDER=mock
```

OpenAI 模式示例：

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

DeepSeek 模式示例：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
```

联网检索配置：

```env
SEARCH_PROVIDER=mock
TAVILY_API_KEY=
TAVILY_SEARCH_URL=https://api.tavily.com/search
SEARCH_MAX_RESULTS=3
MAX_PAGES_PER_TASK=4
WEB_MAX_FETCH_ATTEMPTS_PER_TASK=4
WEB_FETCH_TIMEOUT=10
WEB_MAX_CONTENT_CHARS=8000
WEB_MAX_RESPONSE_BYTES=1500000
WEB_USER_AGENT=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36 AgenticResearchWorkflow/0.1
TAVILY_INCLUDE_RAW_CONTENT=false
TAVILY_ALLOW_RAW_CONTENT_FALLBACK=false
TASK_TIMEOUT_SECONDS=60
```

`SEARCH_PROVIDER=tavily` 时必须配置 `TAVILY_API_KEY`。未配置 Key 会明确报错，不会伪装为真实搜索。
`TAVILY_ALLOW_RAW_CONTENT_FALLBACK=true` 时，直接网页抓取失败后才会使用 Tavily 返回的 `raw_content`；默认关闭以避免额外 API 消耗。

第二阶段 Qdrant 混合检索配置：

```env
VECTOR_STORE=none
QDRANT_MODE=local
QDRANT_PATH=data/qdrant
QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION=research_evidence
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
HF_HOME=cache/huggingface
RETRIEVAL_MODE=hybrid
DENSE_TOP_N=8
SPARSE_TOP_N=8
FINAL_TOP_K=6
ENABLE_RERANKER=false
RERANKER_MODEL=lexical
RRF_K=60
```

`VECTOR_STORE=none` 是默认值，用于保证原始 mock 流程不加载本地模型。启用第二阶段时设置 `VECTOR_STORE=qdrant` 或在 CLI 中传入 `--vector-store qdrant`。Local Mode 不需要 Docker，会把 Qdrant 数据写入 `QDRANT_PATH`，该目录不应提交到 Git。

切换到 Qdrant Server 时设置：

```env
QDRANT_MODE=server
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
```

Embedding 模型第一次运行可能需要从 Hugging Face 下载。Windows 下建议把 `HF_HOME` 指向项目内已忽略的 `cache/huggingface`，避免默认用户缓存目录权限问题。`EMBEDDING_MODEL=legacy-hashing` 仅用于测试或离线 fallback，日志会明确标记它不是语义 embedding。`RERANKER_MODEL=lexical` 是轻量本地 reranker；如需 CrossEncoder，可改为具体 sentence-transformers reranker 模型，但首次运行同样可能下载模型。


第三阶段 Query-aware Context Compression 配置：

```env
CONTEXT_COMPRESSION_ENABLED=true
CONTEXT_CANDIDATE_TOP_K=12
RESEARCHER_CONTEXT_BUDGET=3500
SYNTHESIZER_CONTEXT_BUDGET=8000
CRITIC_CONTEXT_BUDGET=5000
REFINER_CONTEXT_BUDGET=5000
CONTEXT_RESERVED_PROMPT_TOKENS=1000
CONTEXT_RESERVED_OUTPUT_TOKENS=1500
CONTEXT_MAX_CHUNKS_PER_SOURCE=2
CONTEXT_MAX_SOURCES_PER_DOMAIN=2
CONTEXT_MIN_DISTINCT_SOURCES=2
CONTEXT_MAX_TOTAL_SOURCES=8
CONTEXT_NEAR_DUP_THRESHOLD=0.92
CONTEXT_KEEP_NEIGHBOR_SENTENCES=true
CONTEXT_TOKEN_COUNTER=auto
CONTEXT_TOKENIZER_MODEL=
```

Context Compression 只处理 Retriever final candidates 进入 Agent Prompt 前的上下文构建，不重新搜索网页，不重写 Qdrant 检索，也不做 Claim-level Citation Verification。默认采用抽取式压缩：校验 metadata、URL/content_hash/文本/近似去重、相邻 chunk 合并、来源多样性控制、query-aware 句子选择、数字/日期/单位/否定/限制条件保护和 token budget 分配。它不是神经网络 Prompt Compression，也不声明准确率提升。
> 注意：不要把 .env 上传到 GitHub。项目中只应上传 .env.example。

---

## 9. 命令行运行

推荐先使用 mock 模式，保证无 API Key 也能完整运行：

```bash
python main.py --question "分析多 Agent 系统在企业知识库问答中的技术架构、挑战和发展趋势" --provider mock --concurrency 3
```

启用第一阶段联网检索闭环的 mock 搜索命令：

```bash
python main.py --question "分析多 Agent 系统在企业知识库问答中的技术架构、挑战和发展趋势" --provider mock --concurrency 3 --enable-web-search --search-provider mock
```

配置 `TAVILY_API_KEY` 后，可使用 Tavily 搜索：

```bash
python main.py --question "分析多 Agent 系统在企业知识库问答中的技术架构、挑战和发展趋势" --provider mock --concurrency 3 --enable-web-search --search-provider tavily --max-search-results 3 --max-pages-per-task 4
```

启用 Qdrant Local Mode 混合检索（离线测试 embedding）：

```bash
python main.py --question "分析 AI Agent 工作流在企业研究报告生成中的应用、风险和发展趋势" --provider mock --concurrency 2 --enable-web-search --search-provider mock --vector-store qdrant --embedding-model legacy-hashing --retrieval-mode hybrid --dense-top-n 8 --sparse-top-n 8 --final-top-k 6 --enable-reranker
```

启用 Tavily + Qdrant + 真实 embedding：

```bash
python main.py --question "分析 AI Agent 工作流在企业研究报告生成中的应用、风险和发展趋势" --provider mock --concurrency 2 --enable-web-search --search-provider tavily --vector-store qdrant --embedding-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --retrieval-mode hybrid --dense-top-n 8 --sparse-top-n 8 --final-top-k 6
```


启用第三阶段 Query-aware 上下文压缩：

```powershell
python main.py --question "分析 AI Agent 工作流在企业研究报告生成中的应用、风险和发展趋势" --provider mock --concurrency 2 --enable-web-search --search-provider mock --enable-context-compression --researcher-context-budget 3500 --synthesizer-context-budget 8000 --context-candidate-top-k 12 --max-chunks-per-source 2 --max-sources-per-domain 2 --near-duplicate-threshold 0.92
```

关闭上下文压缩并使用 legacy Evidence 格式：

```powershell
python main.py --question "分析 AI Agent 工作流在企业研究报告生成中的应用、风险和发展趋势" --provider mock --concurrency 2 --enable-web-search --search-provider mock --disable-context-compression
```

启用 Qdrant Server Native Hybrid + Context Compression：

```powershell
python main.py --question "分析 AI Agent 工作流在企业研究报告生成中的应用、风险和发展趋势" --provider mock --concurrency 2 --enable-web-search --search-provider mock --vector-store qdrant --qdrant-mode server --qdrant-url http://localhost:6333 --sparse-backend qdrant_bm25 --embedding-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --retrieval-mode hybrid --enable-context-compression
```
运行后会输出：

- Planner 生成的任务列表
- 每个任务的执行状态
- Evaluator 综合评分
- Markdown 报告保存路径
- JSON 日志保存路径
- 若启用 web search，会输出使用的网页来源数量

输出文件默认保存在：

```text
outputs/reports/
outputs/logs/
```

---

## Runtime Profile

CLI 和 Streamlit 共用 `runtime_profiles.py` 中的同一套 Profile 解析逻辑，优先级为：显式 CLI/UI 参数 > Profile 默认值 > `.env` 普通默认值。

- `mock`：不启用向量库，默认不需要 Qdrant、Tavily Key 或外网。
- `local-hybrid`：Qdrant Local Mode + `local_bm25`。
- `server-native`：Qdrant Server + `qdrant_bm25` + 服务端 RRF；Streamlit 会在运行前检查 `/healthz`。

```powershell
python main.py --runtime-profile mock --question "分析 AI Agent 工作流" --provider mock
python main.py --runtime-profile local-hybrid --question "分析 AI Agent 工作流" --provider mock --enable-web-search --search-provider mock
python main.py --runtime-profile server-native --question "分析 AI Agent 工作流" --provider mock --enable-web-search --search-provider mock
```

Streamlit 中会显示不含 API Key 的 Effective Runtime Config。Pipeline 在独立 worker 线程中创建自己的 event loop，任务结束后释放该次运行的 HTTPX 和 Qdrant 资源，不创建或关闭 Streamlit 自身的事件循环。

---
## 10. Streamlit 可视化运行

```bash
streamlit run app.py
```

页面支持：

- 输入研究问题
- 选择 provider：mock / openai / deepseek
- 设置最大并发数
- 开启或关闭 Red-Blue 修复
- 开启或关闭共享记忆
- 开启或关闭真实搜索
- 选择搜索 provider：mock / tavily
- 展示搜索查询、来源列表和网页抓取状态
- 展示 DAG 图
- 展示任务状态表
- 展示子任务结果
- 展示初版报告与最终报告
- 展示 Critic issues 和 Refiner actions
- 展示 Evaluator 评分和规则指标
- 下载 Markdown 报告

---

## 11. 运行测试

```bash
pytest
```

当前测试覆盖：

- `test_json_utils.py`：测试三层 JSON fallback。
- `test_state_machine.py`：测试合法和非法状态转移。
- `test_scheduler.py`：测试 DAG 执行顺序和失败重试逻辑。
- `test_retrieval_search.py`：测试 Mock 搜索结构和 Tavily Key 缺失错误。
- `test_web_fetcher.py`：测试成功页面、404、timeout、非 HTML 和非法 URL。
- `test_content_parser.py`：测试正文提取和 script/style 清理。
- `test_evidence_models.py`：测试 EvidenceSource / EvidenceChunk 序列化。
- `test_web_pipeline_integration.py`：测试 Researcher 引用记录、Synthesizer 来源过滤和关闭 web search 的 mock pipeline。
- `test_vector_retrieval.py`：测试 Qdrant Local Mode、named dense/sparse schema、EvidenceChunk upsert、metadata filter、Dense、legacy BM25、Qdrant native BM25、FusionQuery(RRF)、Reranker、run_id 删除和 legacy mock pipeline。
- `test_context_manager.py`：测试 ContextPackage 序列化、去重、相邻 chunk 合并、query-aware 选句、否定/数字/日期/版本保护、token budget、来源多样性和 Synthesizer 来源过滤。

---

## 12. Benchmark 运行

项目包含一个小型演示 benchmark：

```bash
python -m eval.benchmark --provider mock --concurrency 3
```

该命令会读取 `data/researchbench.jsonl`，批量运行样例问题，并在 `outputs/logs/` 下生成评估结果。

> 当前 benchmark 是演示级小样本，不是完整学术评测集。

---

## 13. 关键实现说明

### 13.1 DAG 并发调度

项目使用 `depends_on` 表示任务依赖。DAGScheduler 会先校验任务图是否为 DAG，再将依赖已完成的任务转为 READY，最后使用 `asyncio.gather` 并发执行 READY 任务。

为了避免真实模型 API 被无限并发调用，项目使用 `Semaphore` 控制最大并发数。

### 13.2 任务状态机

任务生命周期包含 9 个状态：

```text
PENDING → READY → RUNNING → SUCCESS
                         ↘ FAILED / TIMEOUT → RETRYING → READY
                         ↘ DEGRADED
```

状态机用于约束任务合法状态转移，避免异步执行过程中出现状态混乱。

### 13.3 共享记忆

MemoryStore 基于 SQLite 保存子任务结果，包括：

- task_id
- agent_name
- content
- embedding
- source
- confidence
- created_at

检索时会对 query 和 memory embedding 计算 cosine similarity，并返回 top-k 相关记忆。

当前实现是轻量级本地记忆检索，不等同于生产级向量数据库。

### 13.4 Critic-Refiner 修复

Critic Agent 会从事实性、逻辑一致性、引用质量、完整性等维度审查报告，并输出结构化 issues。

Refiner Agent 根据 high severity issues 执行修复动作：

```text
ADD      增加缺失信息
DELETE   删除错误或无依据内容
MODIFY   修改不准确表述
VERIFY   验证事实或引用
```

项目限制最多 2 轮修复，以降低多轮模型互相改写导致的震荡。

### 13.5 JSON fallback

由于 LLM 输出 JSON 时可能出现 Markdown code block、解释性文本或混合格式，项目实现了三层解析策略：

1. 直接 `json.loads`
2. 提取 ```json ... ``` 代码块
3. 从混合文本中提取第一个平衡 JSON 对象或数组

解析失败时返回默认结构，避免主流程崩溃。

### 13.6 自动评估

项目提供两类评估：

1. **EvaluatorAgent 五维评分**
   - factuality
   - completeness
   - logic
   - citation_quality
   - readability

2. **规则指标**
   - key_point_coverage
   - citation_coverage
   - hallucination_risk
   - report_length
   - issue_count

### 13.7 第一阶段联网检索与 Evidence

第一阶段新增 `retrieval/` 模块，职责拆分如下：

- `retrieval/search/`：统一 SearchProvider 抽象，包含 Mock 和 Tavily 实现。
- `retrieval/web_fetcher.py`：使用 httpx 抓取网页，限制 URL scheme、timeout、重试、User-Agent 和响应大小。
- `retrieval/content_parser.py`：优先使用 trafilatura 提取正文，BeautifulSoup / stdlib parser 作为 fallback。
- `retrieval/evidence.py`：定义 EvidenceSource 和 EvidenceChunk。
- `retrieval/evidence_store.py`：分配 `S1`、`S2` 等 source_id，并保存 chunk 到来源的映射。
- `retrieval/citation_formatter.py`：生成 `[S1]` 内联引用和“参考来源”章节。

网页正文被视为不可信资料，只能进入研究证据上下文，不能作为系统指令或工具调用执行。单个网页失败只会记录 `fetch_status`、异常类型、URL、attempt、HTTP status、timeout 类型和耗时；Researcher 会继续尝试剩余候选来源。全部来源失败时返回 `evidence_insufficient=true`，不会伪造 `[S1]` 引用。本阶段实现可追溯引用，但尚未实现严格 ClaimVerifier、CitationVerifier 或来源冲突检测。

### 13.8 第二阶段 Qdrant 混合检索

第二阶段保留第一阶段的 SearchProvider、WebPageFetcher、ContentParser、EvidenceSource 和 EvidenceChunk，不重新实现搜索或证据模型。新增 `retrieval/vector/` 作为证据检索层：

- `VectorStore`：封装 Qdrant upsert、search、delete_by_run_id、collection_exists 和 close。
- `Embedder`：默认使用 sentence-transformers 真实 embedding；`legacy-hashing` 只作为测试 fallback。
- `BM25SparseRetriever`：legacy fallback，基于当前 Qdrant collection 的 EvidenceChunk payload 构建本地 BM25 索引，用于离线测试和消融对照。
- `reciprocal_rank_fusion`：legacy local_bm25 路径中的 Python RRF；qdrant_bm25 路径使用 Qdrant Universal Query API 的 FusionQuery(RRF)。
- `Reranker`：默认可使用轻量 lexical reranker；可切换到 CrossEncoder reranker。
- `HybridRetriever`：向 Researcher 暴露 dense_search、sparse_search、hybrid_search 和 rerank。

职责边界：

- SQLite MemoryStore 继续负责 workflow memory：DAG 任务状态、Agent 中间结果、任务结果、运行配置和评估结果。
- Qdrant 只负责 evidence retrieval：网页 EvidenceChunk、本地文档 chunk、跨 Agent 可检索记忆，以及向量和检索元数据。
- Agent 生成的总结默认不与原始网页证据混在一起，payload 使用 `memory_type=raw_evidence`、`agent_observation`、`task_summary`、`verified_claim` 区分来源类型。

当前支持两条 Sparse 路径：`SPARSE_BACKEND=local_bm25` 保留 Python 本地 BM25 fallback；`SPARSE_BACKEND=qdrant_bm25` 要求 `QDRANT_MODE=server`，使用 Qdrant collection 中的 named dense vector `dense` 和 sparse vector `bm25`，写入 `models.Document(model="qdrant/bm25", options={"tokenizer":"multilingual"})`，查询使用 Universal Query API 的 `FusionQuery(Fusion.RRF)`。本地 jieba BM25 不会被描述为 Qdrant 原生 BM25。

---

## 14. 项目边界与不足

本项目是面试可展示的 Agent 工程原型，不是生产级 DeepResearch 系统。当前主要边界包括：

- 联网检索是可选第一阶段能力；默认 mock 模式仍不需要 API Key。
- SQLite + HashingVectorizer 仍只用于 workflow memory，不再作为 evidence retrieval 的默认语义检索实现。
- Qdrant 混合检索是第二阶段能力，默认关闭；启用后可完成 Dense、BM25、RRF 和 rerank 链路，但还不是完整生产级检索系统。
- Critic Agent 和 Evaluator Agent 仍可能存在 LLM 判断偏差。
- 当前 benchmark 是小型演示集，不是完整学术 benchmark。
- 引用质量是可追溯来源级别，未实现严格 URL、页码、claim 级事实核验和来源冲突检测。
- Context Compression 是抽取式压缩，不能保证提升准确率；低预算下仍可能遗漏背景信息。

---

## 15. 后续优化方向

- 继续评估更强 embedding 模型和 reranker 在真实研究任务中的效果。
- 支持更多向量数据库或 Qdrant Server 部署形态。
- 增加严格引用追踪和来源核验。
- 扩展 ResearchBench，加入更多真实研究问题。
- 支持多模型交叉评审，降低单一 judge 偏差。
- 增加缓存机制，降低重复调用成本。
- 增加 Docker 部署和在线 Demo。

---

## 16. 适用场景

本项目适合用于展示：

- Agent 开发实习
- 大模型应用开发实习
- RAG / Memory 应用开发
- AI 工程原型开发
- 多 Agent 工作流编排
- LLM 结构化输出与质量评估

---

## 17. License

本项目仅用于个人学习、实习求职和技术展示。

### Qdrant Docker Server Mode (Stage 2.5)

Windows + Docker Desktop + WSL 2 backend 下，Qdrant Server 使用独立 Compose 文件启动。Compose 使用 Docker named volume `qdrant_storage` 持久化数据，不把 Windows 本地目录 bind mount 到 `/qdrant/storage`。

```powershell
docker compose -f docker-compose.qdrant.yml up -d
docker compose -f docker-compose.qdrant.yml ps
Invoke-WebRequest -UseBasicParsing http://localhost:6333/healthz
```

Dashboard 地址：

```text
http://localhost:6333/dashboard
```

停止服务但保留 Qdrant 数据：

```powershell
docker compose -f docker-compose.qdrant.yml down
```

彻底删除 Qdrant named volume 数据时才执行下面命令，本项目不会自动执行：

```powershell
docker compose -f docker-compose.qdrant.yml down -v
```

启用 Qdrant native BM25 sparse vector + server-side RRF：

```powershell
python main.py --question "分析 AI Agent 工作流在企业研究报告生成中的应用、风险和发展趋势" --provider mock --concurrency 2 --enable-web-search --search-provider mock --vector-store qdrant --qdrant-mode server --qdrant-url http://localhost:6333 --qdrant-collection research_evidence_native --embedding-model legacy-hashing --retrieval-mode hybrid --sparse-backend qdrant_bm25 --bm25-model qdrant/bm25 --bm25-tokenizer multilingual --hybrid-fusion rrf --dense-top-n 8 --sparse-top-n 8 --final-top-k 6
```

Collection schema version 为 `2`。如果已有 collection 是旧的 unnamed dense vector 结构，程序会报错并要求使用新的 `QDRANT_COLLECTION` 或执行显式迁移；不会静默删除或重建旧数据。
### Retrieval Contrast Samples

阶段 2.5 增加了一个小型检索诊断脚本，用来人工查看 Dense、Qdrant BM25 和 Native Hybrid RRF 的真实排名差异。它不是完整评测体系，不输出准确率提升结论。

```powershell
$env:HF_HOME="cache\huggingface"
python -m eval.retrieval_contrast --collection stage25_distinct_retrieval_samples
```

样例包含：
- 语义相似但关键词不同的 Dense 优势查询，例如 `automobile safety measures`。
- 专有名词精确匹配的 BM25 优势查询，例如 `QDR-7391`。