# DeepResearch-Agent

基于 DAG 工作流与 Red-Blue 对抗修复的多智能体研究报告生成系统。这个项目是一个面试可展示版原型，重点展示 Agent 工程闭环，而不是论文级检索系统复刻。

## 核心亮点

- Planner Agent 将复杂研究问题拆解为 4 到 6 个子任务，并生成 DAG 依赖关系。
- DAGScheduler 基于 `asyncio` + `Semaphore` 并发执行任务，支持 timeout、retry 和 degraded fallback。
- Researcher Agent 读取本地知识库和 SQLite 共享记忆，输出结构化研究结果。
- Synthesizer Agent 合成 Markdown 初版报告。
- Red Agent 从事实性、逻辑一致性、引用质量等维度审查报告。
- Blue Agent 根据 high severity issues 执行 ADD / DELETE / MODIFY / VERIFY 修复，最多 2 轮。
- Evaluator Agent 输出 factuality、completeness、logic、citation_quality、readability 五维评分。
- Mock 模式无需 API Key，适合稳定演示。

## 系统架构

```mermaid
flowchart LR
    U["User Question"] --> P["Planner Agent"]
    P --> DAG["Task DAG"]
    DAG --> S["DAG Scheduler<br/>asyncio + Semaphore"]
    S --> R1["Researcher Task 1"]
    S --> R2["Researcher Task 2"]
    S --> R3["Researcher Task N"]
    R1 --> M["SQLite Shared Memory<br/>Hashing/TF-IDF style embedding"]
    R2 --> M
    R3 --> M
    M --> SY["Synthesizer Agent"]
    R1 --> SY
    R2 --> SY
    R3 --> SY
    SY --> REP["Initial Markdown Report"]
    REP --> RED["Red Agent Review"]
    RED --> BLUE["Blue Agent Repair"]
    BLUE --> RED
    BLUE --> FINAL["Final Report"]
    FINAL --> EVAL["Evaluator Agent<br/>LLM-as-Judge + rule metrics"]
```

## 运行方式

```bash
cd C:\Users\HP\Desktop\agent\deepresearch-agent

python -m venv .venv
.\.venv\Scripts\activate

pip install -r requirements.txt
python main.py --question "分析多 Agent 系统的技术架构" --provider mock --concurrency 3
streamlit run app.py
```

CLI 运行后会在 `outputs/reports/` 保存 Markdown 报告，在 `outputs/logs/` 保存 JSON 日志。`outputs/` 已被 `.gitignore` 忽略。

## 环境变量

复制 `.env.example` 为 `.env` 后按需填写：

```env
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini

DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

LLM_PROVIDER=mock
```

`--provider mock` 不读取 API Key。`--provider openai` 使用 OpenAI-compatible Chat Completions API；`--provider deepseek` 使用 DeepSeek 的 OpenAI-compatible API。

DeepSeek 示例：

```env
DEEPSEEK_API_KEY=你的 DeepSeek Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
```

然后运行：

```bash
python main.py --question "分析多 Agent 系统的技术架构" --provider deepseek --concurrency 2
```

如果 Streamlit 已经在运行，修改 `.env` 或代码后建议停止服务并重新执行 `streamlit run app.py`。

常见报错：如果页面显示类似 `'\n  "score"'`，说明旧版本 prompt 渲染把 JSON 示例里的花括号误识别成 Python 占位符；当前版本已改为安全渲染，只替换 `{question}`、`{report}` 等明确占位符。

## Mock 模式说明

Mock 模式不会调用真实 API，所有 Agent 返回确定性结构化内容。它的目标是让项目在没有 Key、没有联网搜索、没有向量数据库的情况下完整跑通，用于面试展示工作流、状态日志和质量修复闭环。

## 项目目录

```text
deepresearch-agent/
├── app.py
├── main.py
├── agents/
├── workflow/
├── memory/
├── llm/
├── eval/
├── prompts/
├── data/
├── outputs/
└── tests/
```

## 核心流程

1. Planner 生成任务 JSON，并通过三层 JSON fallback 解析。
2. `ResearchTask` 进入状态机，从 PENDING 到 READY、RUNNING、SUCCESS 或 DEGRADED。
3. DAGScheduler 检查依赖，按 DAG 层级并发执行 READY 任务。
4. Researcher 读取相关共享记忆和本地知识库，生成结构化结果。
5. Scheduler 将任务结果写入 SQLite，共享记忆用轻量 HashingVectorizer embedding 做相似度检索。
6. ContextCompressor 使用 L1 top-k、L2 关键词/句长抽取、L3 数字/引用/定义句保留来压缩上下文。
7. Synthesizer 合成初版 Markdown 报告。
8. Red Agent 审查报告；若存在 high severity issue，Blue Agent 最多修复 2 轮。
9. Evaluator Agent 输出五维评分，`eval.metrics` 输出规则指标。

## Benchmark

```bash
python -m eval.benchmark --provider mock --concurrency 3
```

Benchmark 会读取 `data/researchbench.jsonl`，批量运行问题并在 `outputs/logs/` 生成 CSV。

## 测试

```bash
pytest
```

测试覆盖：

- JSON 正常解析、Markdown code block 解析、混乱文本 JSON 提取。
- 合法和非法任务状态转移。
- DAG 依赖执行顺序和失败重试逻辑。

## 面试讲解口径

- **多 Agent 工作流**：Planner、Researcher、Synthesizer、Red、Blue、Evaluator 分工明确，输入输出结构化，方便替换真实模型。
- **DAG 并发调度**：任务依赖显式建模，独立任务用 `asyncio` 并发执行，`Semaphore` 控制 API 并发上限。
- **任务状态机**：所有任务状态转移受 `StateMachine` 约束，日志记录 from/to、retry_count 和错误信息。
- **Red-Blue 对抗修复**：Red 负责找问题，Blue 只根据 issues 修复；如果没有 high severity issue 就停止，避免无意义改写。
- **SQLite + numpy / TF-IDF 共享记忆**：任务结果写入 SQLite，embedding 以 JSON 字符串保存，用轻量向量相似度检索相关上下文。
- **LLM-as-Judge 自动评估**：Evaluator 给出五维评分，规则指标提供 key point coverage、citation coverage、hallucination risk 等辅助解释。

## 后续可扩展方向

- 接入真实搜索 API 或企业知识库检索器。
- 增加引用级事实核验和来源去重。
- 将 SQLite memory 抽象为可插拔后端。
- 为 Streamlit UI 增加实时日志流和任务耗时统计。
- 增加人工审批节点，让 Blue Agent 的高风险修改需要人确认。
