# Agentic RAG 智能问答系统

## 1. 项目简介

本项目是一个基于 **LangGraph** 和大语言模型（LLM）实现的 **Agentic RAG (检索增强生成)** 系统。它融合了动态查询分析、智能混合检索、内外双循环自我纠错和长期记忆机制，能够根据用户问题的复杂度智能地选择最优策略（直接回答、分层检索、直接区块检索或网络搜索），并对检索文档和生成答案进行双重相关性评估，从而实现更高质量的问答效果。

## 2. 核心特性

- **智能路由**：LLM仅根据问题本身分析意图，自动从四种路径（`direct`、`hierarchical_search`、`direct_chunk_search`、`web_search`）中选择最优策略。
- **智能混合检索 (Intelligent Hybrid Retrieval)**：Agent根据问题类型（概念理解 vs. 精确查找）自动选择分层检索或直接区块检索，解决了特定实体查不准、查不全的问题。
- **内外双循环自我纠错**：
  - **内循环**：检索后评估文档相关性，若不相关则自动切换检索策略重试（`hierarchical_search` → `direct_chunk_search` → `web_search`），直至找到相关文档。
  - **外循环**：生成答案后评估答案相关性，若不相关则触发修正性查询重写并重新检索生成，最多重试2次。
- **长期记忆**：采用 SQLite + ChromaDB 混合存储方案，支持记忆的语义检索、混合加权排序（语义相似度 × 重要性 × 新近度）和交互式管理。
- **智能数据注入**：叙事型文档调用LLM生成摘要，表格型数据直接使用原文作为摘要，确保100%信息保真度并将注入时间从数小时缩短至数分钟。
- **动态知识源**：集成本地向量数据库（ChromaDB）和实时网络搜索（Tavily），本地检索无果时自动回退至网络搜索。
- **高度可配置**：支持切换不同的语言模型和嵌入模型，兼容OpenAI API格式的各种模型（包括本地部署的VLLM、Ollama等）和本地Sentence-Transformers模型。
- **模块化设计**：代码结构清晰，分为状态（`state.py`）、节点（`nodes.py`）、链（`chains.py`）、图（`graph.py`）、检索器（`hierarchical_retriever.py`）、记忆（`memory.py`）等模块，便于维护和二次开发。

## 3. 系统架构

### 3.1 整体架构：智能混合检索

为了根治"大海捞针"和"特定条目查不全"的矛盾，本项目架构采用**智能混合检索（Intelligent Hybrid Retrieval）**模式。

Agent的核心不再是单一的检索链路，而是一个更聪明的**智能调度器**。它首先仅根据用户问题本身进行意图分析，然后决定调用哪一种最合适的"武器"去获取知识：

1. **直接区块检索 (Direct Chunk Search)**：当用户查询一个**具体实体**（如药品名、产品型号）时，Agent会选择此策略。它将直接在最细粒度的"区块层"进行高精度搜索，确保最高的查全率。
2. **分层检索 (Hierarchical Search)**：当用户提出一个**开放性、概念性**问题时，Agent则采用此策略。它会先通过"摘要层"定位相关文档，再到文档内部寻找答案，保证了上下文的完整性。

这种设计让Agent能"因材施教"，针对不同问题采用不同策略，兼顾了查全率与查准率。

```mermaid
graph TB
    User[用户问题] --> Router[智能路由调度器]

    Router -->|具体实体查询| DCS[直接区块检索<br/>Direct Chunk Search]
    Router -->|开放性/概念性问题| HS[分层检索<br/>Hierarchical Search]
    Router -->|最新信息/通用知识| WS[网络搜索<br/>Web Search]
    Router -->|简单对话/问候| DR[直接回答<br/>Direct Response]

    HS --> Step1[步骤1: 摘要层检索<br/>定位相关文档]
    Step1 --> Step2[步骤2: 区块层过滤检索<br/>在相关文档内精确查找]

    DCS --> ChunkLayer[区块层全量检索<br/>最高查全率]
    WS --> Tavily[Tavily Search]

    Step2 --> Context[检索上下文]
    ChunkLayer --> Context
    Tavily --> Context
    DR --> Answer[直接生成答案]
    Context --> Answer
```

### 3.2 双层向量数据库

系统采用**摘要-区块双层架构**的ChromaDB向量数据库：

- **摘要层 (`doc_summaries`)**：存储每份文档的摘要及其元数据，用于分层检索的第一步——快速定位相关文档。
- **区块层 (`doc_chunks`)**：存储文档切分后的细粒度文本块及其元数据，用于分层检索的第二步（在定位文档内精确查找）以及直接区块检索。

```mermaid
graph LR
    subgraph ChromaDB 双层向量数据库
        direction TB
        SL[摘要层<br/>doc_summaries<br/>─────────────<br/>文档摘要 + 元数据<br/>source, data_type]
        CL[区块层<br/>doc_chunks<br/>─────────────<br/>文本块 + 元数据<br/>source, data_type, row_index]
    end

    HS[分层检索] -->|步骤1| SL
    SL -->|返回相关文档source| CL
    CL -->|步骤2: where过滤| HS_Result[定位文档内精确文本块]

    DCS[直接区块检索] -->|全量搜索| CL
    CL --> DCS_Result[高精度匹配文本块]
```

### 3.3 长期记忆系统

采用 **SQLite + ChromaDB** 的混合存储方案：

- **SQLite**：存储记忆的结构化文本和元数据（类型、重要性、创建时间、最后访问时间）。
- **ChromaDB**：存储记忆的向量嵌入，用于语义检索。

检索时采用**混合加权排序算法**：`最终得分 = 语义相似度 × (1 + 0.1 × 重要性) × (1 + 0.5 × 新近度)`，综合考量语义相关性、信息重要性和时间衰减，确保最关键的记忆优先返回。

```mermaid
graph TB
    subgraph 记忆写入
        MI[记忆信息] --> SQLite_W[SQLite<br/>text, type, importance<br/>created_at, last_accessed_at]
        MI --> Chroma_W[ChromaDB<br/>向量嵌入 + 元数据]
    end

    subgraph 记忆检索
        Query[用户问题] --> Chroma_Q[ChromaDB语义检索<br/>获取候选记忆]
        Chroma_Q --> |Top-K×3 候选| Scoring[混合加权排序]
        Scoring --> |语义×重要性×新近度| Rank[按得分降序排序]
        Rank --> TopK[返回 Top-K 记忆]
        Rank --> |更新时间戳| SQLite_U[SQLite<br/>更新last_accessed_at]
    end
```

## 4. 系统流程

系统的工作流程基于LangGraph状态图构建，包含内外双循环机制，其核心步骤如下：

```mermaid
flowchart TB
    START((开始)) --> RM[检索长期记忆<br/>retrieve_memory]
    RM --> RQ[智能路由<br/>route_query]

    RQ -->|direct_chunk_search| RWQ
    RQ -->|hierarchical_search| RWQ
    RQ -->|web_search| RWQ
    RQ -->|direct| DR[直接回答<br/>direct_response]

    RWQ[重写查询<br/>rewrite_query] --> RD[知识检索<br/>retrieve_documents]
    RD --> GD[评估文档相关性<br/>grade_documents]

    GD -->|文档相关| GR[生成答案<br/>generate_response]
    GD -->|文档不相关<br/>切换策略重试| RD
    GD -->|所有策略均失败| END1((结束))

    DR --> GRel[评估答案相关性<br/>grade_relevance]
    GR --> GRel

    GRel -->|答案相关| CM[巩固记忆<br/>consolidate_memory]
    GRel -->|答案不相关<br/>且未达最大重试次数| RWQ
    GRel -->|达到最大重试次数| CM

    CM --> END2((结束))

    style RM fill:#e1f5fe
    style RQ fill:#fff3e0
    style RWQ fill:#f3e5f5
    style RD fill:#e8f5e9
    style GD fill:#fce4ec
    style GR fill:#e8eaf6
    style DR fill:#e0f2f1
    style GRel fill:#fce4ec
    style CM fill:#e1f5fe
```

1. **检索长期记忆 (Retrieve Memory)**：根据用户问题从长期记忆库中检索相关历史信息，注入后续路由决策的上下文。
2. **智能路由 (Route Query)**：LLM仅根据问题本身及历史记忆分析意图，决定最合适的处理路径（`direct_chunk_search`、`hierarchical_search`、`web_search`、`direct`）。
3. **重写查询 (Rewrite Query)**：若需要检索，首先使用LLM优化和改写用户问题，使其更适合作为检索输入。首次使用初始重写链，重试时使用修正性重写链（结合不满意的答案进行改写）。
4. **知识检索 (Retrieve Documents)**：根据路由决策调用对应的检索函数获取上下文。本地检索无果时自动回退至网络搜索。
5. **评估文档相关性 (Grade Documents)** — **内循环**：使用LLM评估检索到的文档是否与问题相关。
   - **如果相关**：进入答案生成。
   - **如果不相关**：自动切换到下一个未尝试的检索策略（`hierarchical_search` → `direct_chunk_search` → `web_search`），回到步骤4重试。
   - **所有策略均失败**：流程终止。
6. **生成答案 (Generate Response)**：LLM结合检索到的上下文信息和优化后的问题生成答案。
7. **评估答案相关性 (Grade Relevance)** — **外循环**：使用LLM评估生成的答案是否与原始问题相关。
   - **如果相关**：进入记忆巩固，流程结束。
   - **如果不相关且未达最大重试次数(2次)**：触发修正性重写，回到步骤3重新尝试。
   - **如果达到最大重试次数**：进入记忆巩固，流程结束。
8. **巩固记忆 (Consolidate Memory)**：LLM提炼本次对话中的关键信息（事实、偏好、结论），结构化存储至长期记忆库。

## 5. 技术栈

- **语言**: Python 3.11+
- **流程编排**: LangGraph (StateGraph + 条件边)
- **LLM框架**: LangChain (ChatPromptTemplate + JsonOutputParser + Pydantic模型)
- **核心语言模型**: Qwen3-14B (本地VLLM部署) / GPT / 任何兼容OpenAI API的自定义模型
- **向量数据库**: ChromaDB (PersistentClient, 双层集合架构)
- **嵌入模型**: BGE-M3 (本地Sentence-Transformers) / OpenAI兼容模型
- **网络搜索**: Tavily Search
- **长期记忆**: SQLite + ChromaDB (混合加权排序)
- **数据注入**: 多进程并行 + 批处理 (multiprocessing.Pool + ChromaDB批量写入)
- **文档加载**: LangChain Community Loaders (PDF, TXT, Markdown, Word, Excel)

## 6. 项目结构

```
AgentiRAG/
├── main.py                          # 主入口，交互循环与记忆管理指令
├── config.py                        # 全局配置（模型、嵌入、API等）
├── ingest.py                        # 数据注入脚本（并行化+批处理）
├── agentic_rag/
│   ├── __init__.py
│   ├── state.py                     # AgentState状态定义（TypedDict）
│   ├── graph.py                     # LangGraph工作流图构建（内外双循环）
│   ├── nodes.py                     # 工作流节点实现（路由、检索、评估等）
│   ├── chains.py                    # LLM链定义（路由、重写、评估、摘要、记忆）
│   ├── hierarchical_retriever.py    # 分层检索与直接区块检索实现
│   ├── retrievers.py                # 网络搜索工具（Tavily）
│   └── memory.py                    # 长期记忆模块（SQLite+ChromaDB混合存储）
├── data/                            # 知识库文档目录
├── chroma_db/                       # ChromaDB持久化存储目录
└── long_term_memory.sqlite          # 长期记忆SQLite数据库
```

## 7. 核心模块解析

### 7.1 状态定义 (`state.py`)

`AgentState` 继承自 `TypedDict`，承载工作流在节点间传递的全部状态：

| 字段 | 类型 | 说明 |
|------|------|------|
| `query` | `str` | 用户原始问题 |
| `updated_query` | `str` | 经重写优化后的查询 |
| `documents` | `List[str]` | 检索到的文档列表 |
| `response` | `str` | LLM生成的答案 |
| `route` | `str` | 当前路由决策 |
| `is_relevant` | `bool` | 答案相关性评估结果 |
| `documents_are_relevant` | `bool` | 文档相关性评估结果 |
| `correction_attempts` | `int` | 外循环重试计数器 |
| `tried_routes` | `List[str]` | 已尝试的检索策略列表 |
| `retrieved_memories` | `Optional[List[str]]` | 检索到的长期记忆 |
| `conversation_history` | `List` | 当前对话交互历史 |
| `error` | `Optional[str]` | 工作流错误信息 |

### 7.2 工作流图 (`graph.py`)

基于 LangGraph `StateGraph` 构建，核心设计：

- **入口**：`retrieve_memory` → `route_query`
- **条件路由**：`route_query` 根据 `state["route"]` 分发至 `rewrite_query`（检索路径）或 `direct_response`（直接回答）
- **内循环**：`retrieve_documents` → `grade_documents` → 条件决策（`generate` / `retry_retrieve` / `fallback`）
- **外循环**：`generate_response` / `direct_response` → `grade_relevance` → 条件决策（`end` → `consolidate_memory` / `retry` → `rewrite_query`）
- **递归限制**：`recursion_limit=10`，防止无限循环

### 7.3 LLM链 (`chains.py`)

系统定义了7条核心LLM链，均基于 `ChatPromptTemplate + Pydantic模型 + JsonOutputParser` 构建：

| 链名称 | 输出结构 | 功能 |
|--------|----------|------|
| `query_router_chain` | `RouteQuery` | 分析问题意图，选择路由策略 |
| `initial_rewriter_chain` | `RewriteQuery` | 首次查询优化改写 |
| `correctional_rewriter_chain` | `RewriteQuery` | 结合不满意答案的修正性改写 |
| `document_relevance_grader_chain` | `DocumentRelevanceGrade` | 评估文档与问题的相关性 |
| `relevance_grader_chain` | `RelevanceGrade` | 评估答案与问题的相关性 |
| `summarizer_chain` | 纯文本 | 为叙事型文档生成摘要 |
| `memory_consolidation_chain` | `MemoryToSave` | 提炼对话关键信息形成结构化记忆 |

### 7.4 智能数据注入 (`ingest.py`)

数据注入过程采用**并行化+批处理**策略：

```mermaid
flowchart TB
    DATA[知识库文档目录<br/>data/] --> Load[文档加载]

    subgraph 文档加载
        Load --> PDF[PDF<br/>PyPDFLoader]
        Load --> TXT[TXT<br/>TextLoader]
        Load --> MD[Markdown<br/>UnstructuredMarkdownLoader]
        Load --> DOCX[Word<br/>UnstructuredWordDocumentLoader]
        Load --> XLSX[Excel<br/>pandas按行拆分]
    end

    PDF --> Narrative[标记 data_type=narrative]
    TXT --> Narrative
    MD --> Narrative
    DOCX --> Narrative
    XLSX --> Tabular[标记 data_type=tabular<br/>提取指定列为元数据]

    Narrative --> Pool[multiprocessing.Pool<br/>多进程并行处理]
    Tabular --> Pool

    subgraph 并行处理 process_document_worker
        Pool --> Check{数据类型?}
        Check -->|narrative| LLM_Sum[调用LLM生成摘要]
        Check -->|tabular| Raw_Sum[原文即摘要<br/>跳过LLM调用]
        LLM_Sum --> Split[RecursiveCharacterTextSplitter<br/>chunk_size=1000]
        Raw_Sum --> Split
    end

    Split --> Batch[批量写入 ChromaDB<br/>批次大小: 4096]
    Batch --> SC[摘要层<br/>doc_summaries]
    Batch --> CC[区块层<br/>doc_chunks]
```

1. **文档加载**：支持 PDF、TXT、Markdown、Word、Excel 五种格式。Excel文件按行拆分，每行作为一个独立文档，并提取指定列作为元数据；其他格式文档标记为 `narrative` 类型。
2. **并行处理**：使用 `multiprocessing.Pool` 多进程并行执行摘要生成和文本切分，充分利用多核CPU。
3. **智能摘要**：叙事型文档调用LLM生成摘要；表格型数据直接使用原文作为摘要，跳过LLM调用。
4. **批量写入**：以4096条为批次，分批将摘要和区块写入ChromaDB的双层集合。

### 7.5 长期记忆 (`memory.py`)

提供完整的记忆生命周期管理：

- **添加**：同时写入SQLite（结构化数据）和ChromaDB（向量嵌入）
- **检索**：ChromaDB语义检索获取候选 → 混合加权排序（语义×重要性×新近度）→ 更新访问时间戳
- **删除**：同时从SQLite和ChromaDB中删除
- **查看**：按创建时间倒序返回最近N条记忆
