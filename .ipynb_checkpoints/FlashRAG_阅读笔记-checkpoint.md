# FlashRAG 项目详细分析文档

> 文档生成日期：2026-03-05
> 项目路径：`/root/autodl-tmp/FlashRAG/`
> 用途：学习并使用 FlashRAG 构建自己的 RAG 评估系统

---

## 1. 项目概述

### 1.1 项目简介

FlashRAG 是一个用于**检索增强生成（RAG）研究**的 Python 工具包，由中国人民大学 NLPIR 团队开发。该项目已发表在 **ACM Web Conference 2025 (WWW 2025)**。

**核心特性**：
- 36 个预处理的 RAG 基准数据集
- 23 个最先进的 RAG 算法实现（包括 7 个基于推理的方法）
- 模块化设计，支持自定义组件和管道
- 提供 WebUI 可视化界面

### 1.2 项目结构

```
FlashRAG/
├── flashrag/                 # 核心代码模块
│   ├── config/              # 配置系统
│   ├── dataset/             # 数据集处理
│   ├── retriever/           # 检索器模块
│   ├── generator/           # 生成器模块
│   ├── pipeline/            # 管道系统
│   ├── evaluator/           # 评估器
│   ├── refiner/             # 精炼器（上下文压缩）
│   ├── prompt/              # 提示模板
│   ├── judger/              # 判断器（用于条件管道）
│   └── utils/               # 工具函数
├── examples/                 # 示例代码
│   ├── quick_start/         # 快速入门示例
│   ├── methods/             # 各方法实现示例
│   └── run_mm/              # 多模态示例
├── webui/                    # 可视化界面
├── docs/                     # 文档
├── scripts/                  # 脚本工具
├── README.md                 # 英文说明文档
├── README_zh.md              # 中文说明文档
├── requirements.txt          # 依赖列表
├── setup.py                  # 安装脚本
└── pyproject.toml           # 项目配置
```

---

## 2. 核心架构分析

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                         RAG Pipeline                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  问题输入 → 检索器 → 精炼器 (可选) → 提示构建 → 生成器 → 输出  │
│              ↑                        ↑                         │
│              │                        │                         │
│         向量索引/倒排索引          提示模板                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
                        评估器
                              ↓
                      指标分数输出
```

### 2.2 数据流分析

```
初始数据状态 (Item):
├── id: 样本 ID
├── question: 问题
├── golden_answers: 标准答案列表
├── choices: 选择题选项
├── metadata: 元数据
└── output: {} (空)

推理后数据状态 (Item):
├── id, question, golden_answers, choices, metadata (不变)
└── output: {
    ├── retrieval_result: 检索结果
    ├── refine_result: 精炼结果 (如有)
    ├── prompt: 构建的提示
    ├── pred: 预测答案
    └── metric_score: {em: 0.5, f1: 0.6, ...}
}
```

---

## 3. 核心模块详解

### 3.1 配置系统 (`flashrag/config/`)

**核心文件**：
- [`config.py`](flashrag/config/config.py) - 配置类 `Config`
- [`basic_config.yaml`](flashrag/config/basic_config.yaml) - 默认配置模板

**配置加载流程**：
```python
Config 类初始化
  ├── 1. _load_file_config()      # 加载 YAML 文件
  ├── 2. _merge_external_config() # 合并外部配置
  ├── 3. _get_internal_config()   # 获取内置配置
  ├── 4. _get_final_config()      # 合并得到最终配置
  └── 5. _check_final_config()    # 配置校验
```

**配置使用示例**：
```python
from flashrag.config import Config

# 方式 1: 从文件加载
config = Config("my_config.yaml")

# 方式 2: 从字典加载
config_dict = {
    "data_dir": "dataset/",
    "retrieval_method": "e5",
    "generator_model": "llama3-8B-instruct",
}
config = Config(config_dict=config_dict)

# 方式 3: 混合加载（字典优先级更高）
config = Config(config_file_path="config.yaml", config_dict=config_dict)
```

**关键配置项**：
```yaml
# 检索器配置
retrieval_method: "e5"           # 检索模型名称
retrieval_topk: 5                # 检索文档数量
index_path: ~                    # 索引路径
corpus_path: ~                   # 语料库路径

# 生成器配置
generator_model: "llama3-8B-instruct"
framework: "hf"                  # hf/vllm/fschat/openai
generator_max_input_len: 1024

# 评估配置
metrics: ["em", "f1", "acc", "rouge-l", "bleu"]

# 精炼器配置
refiner_name: "llmlingua"        # 可选：llmlingua/selective_context等
```

### 3.2 数据集模块 (`flashrag/dataset/`)

**核心类**：

#### `Item` 类 - 数据样本容器
```python
class Item:
    def __init__(self, item_dict):
        self.id = item_dict.get("id")
        self.question = item_dict.get("question")
        self.golden_answers = item_dict.get("golden_answers", [])
        self.choices = item_dict.get("choices", [])
        self.metadata = item_dict.get("metadata", {})
        self.output = item_dict.get("output", {})

    def update_output(self, key, value):
        """更新输出字典"""
        self.output[key] = value

    def update_evaluation_score(self, metric_name, score):
        """更新评估分数"""
        self.output["metric_score"][metric_name] = score
```

#### `Dataset` 类 - 数据集容器
```python
class Dataset:
    def __init__(self, config, dataset_path=None, data=None):
        self.data = [Item(item_dict) for item_dict in data]

    # 属性访问器 - 可以直接获取属性列表
    @property
    def question(self):
        return [item.question for item in self.data]

    @property
    def golden_answers(self):
        return [item.golden_answers for item in self.data]

    # 批量更新
    def update_output(self, key, value_list):
        for item, value in zip(self.data, value_list):
            item.update_output(key, value)

    # 保存数据
    def save(self, save_path):
        save_data = [item.to_dict() for item in self.data]
        with open(save_path, "w") as f:
            json.dump(save_data, f, ensure_ascii=False, indent=4)
```

**数据格式**：
```jsonl
{"id": "1", "question": "什么是 RAG?", "golden_answers": ["检索增强生成"], "metadata": {}}
{"id": "2", "question": "..." , "golden_answers": ["..."], "choices": ["A", "B", "C", "D"]}
```

### 3.3 检索器模块 (`flashrag/retriever/`)

**核心文件**：
- [`retriever.py`](flashrag/retriever/retriever.py) - 检索器基类和实现
- [`encoder.py`](flashrag/retriever/encoder.py) - 文本编码器
- [`index_builder.py`](flashrag/retriever/index_builder.py) - 索引构建工具
- [`reranker.py`](flashrag/retriever/reranker.py) - 重排序模块

**检索器类结构**：
```python
class BaseRetriever:
    def __init__(self, config):
        self.config = config
        self.topk = config["retrieval_topk"]
        self.corpus = load_corpus(config["corpus_path"])
        self.index = load_index(config["index_path"])

    @cache_manager  # 缓存装饰器
    def search(self, query, num=None, return_score=False):
        """单个查询检索"""
        pass

    def batch_search(self, queries, num=None):
        """批量检索"""
        pass
```

**支持的检索方法**：
| 方法 | 类型 | 描述 |
|------|------|------|
| `e5` | 稠密检索 | 基于 E5 嵌入模型 + FAISS |
| `bge` | 稠密检索 | 基于 BGE 嵌入模型 + FAISS |
| `contriever` | 稠密检索 | 基于 Contriever + FAISS |
| `bm25` | 稀疏检索 | 基于 BM25s 或 Pyserini |
| `splade` | 稀疏神经检索 | 基于 SPLADE + Seismic |
| `clip` | 多模态检索 | 基于 CLIP 的图文检索 |

**索引构建命令**：
```bash
# 稠密检索索引 (E5)
python -m flashrag.retriever.index_builder \
  --retrieval_method e5 \
  --model_path /path/to/e5-base-v2 \
  --corpus_path indexes/corpus.jsonl \
  --save_dir indexes/ \
  --use_fp16 \
  --batch_size 256

# BM25 索引
python -m flashrag.retriever.index_builder \
  --retrieval_method bm25 \
  --corpus_path indexes/corpus.jsonl \
  --bm25_backend bm25s \
  --save_dir indexes/
```

### 3.4 生成器模块 (`flashrag/generator/`)

**核心文件**：
- [`generator.py`](flashrag/generator/generator.py) - 生成器基类和实现

**生成器类层次**：
```
BaseGenerator (基类)
├── EncoderDecoderGenerator (T5, BART - 支持 FiD)
├── VLLMGenerator (基于 vLLM 加速)
├── HFCausalLMGenerator (基于 HuggingFace - LLaMA, Qwen 等)
└── FastChatGenerator (基于 FastChat 加速)
```

**生成器使用示例**：
```python
from flashrag.utils import get_generator

# 通过配置自动加载
generator = get_generator(config)

# 直接使用
prompts = ["问题 1", "问题 2"]
responses = generator.generate(prompts, temperature=0.7, max_new_tokens=256)
```

**支持的生成框架**：
| 框架 | 描述 |
|------|------|
| `hf` | 原生 HuggingFace Transformers |
| `vllm` | vLLM 加速推理 |
| `fschat` | FastChat 加速推理 |
| `openai` | OpenAI API 调用 |

### 3.5 管道系统 (`flashrag/pipeline/`)

**核心文件**：
- [`pipeline.py`](flashrag/pipeline/pipeline.py) - 各种管道实现

**管道类型**：

#### 1. SequentialPipeline (顺序管道)
```
问题 → 检索 → (精炼) → 提示构建 → 生成 → 输出
```
```python
from flashrag.pipeline import SequentialPipeline
from flashrag.prompt import PromptTemplate

# 自定义提示模板
prompt_template = PromptTemplate(
    config,
    system_prompt="根据给定文档回答问题。只输出答案。\n{reference}",
    user_prompt="问题：{question}\n答案："
)

pipeline = SequentialPipeline(config, prompt_template=prompt_template)
dataset = pipeline.run(dataset, do_eval=True)
```

#### 2. ConditionalPipeline (条件管道)
```
问题 → Judger → [需要检索 → SequentialPipeline]
              → [不需要检索 → NaiveGenerate]
```
```python
from flashrag.pipeline import ConditionalPipeline

pipeline = ConditionalPipeline(config)
dataset = pipeline.run(dataset)
```

#### 3. AdaptivePipeline (自适应管道)
```
问题 → Judger → [A: 无检索] / [B: 单跳检索] / [C: 多跳检索 (IRCoT)]
```

#### 4. IRCOTPipeline (迭代式思维链管道)
```
问题 → 检索 → 生成思考步骤 → 判断是否完成 → (循环)
```

#### 5. 其他管道
- `BranchingPipeline` - 多路径并行
- `REPLUGPipeline` - 多生成路径概率整合
- `SelfAskPipeline` - 问题分解
- `SelfRAGPipeline` - 自适应检索和反思
- `FLAREPipeline` - 生成过程中的动态检索
- `ReasoningPipeline` - 推理式检索（支持 Search-R1, R1-Searcher 等）

### 3.6 精炼器模块 (`flashrag/refiner/`)

**核心文件**：
- [`refiner.py`](flashrag/refiner/refiner.py) - 精炼器实现

**支持的精炼方法**：
| 方法 | 类型 | 描述 |
|------|------|------|
| `LLMLingua` | 提示压缩 | 基于 LLMLingua 系列方法 |
| `SelectiveContext` | 提示压缩 | 基于 Self-Info 的句子选择 |
| `ExtractiveRefiner` | 抽取式压缩 | 使用检索方法选择句子 |
| `AbstractiveRecompRefiner` | 摘要式压缩 | 基于 RECOMP 的 seq2seq 模型 |
| `KGRefiner` | 知识图谱 | 基于 Trace 方法构建 KG |

**精炼器使用示例**：
```python
# 在配置中启用精炼器
config_dict = {
    "refiner_name": "llmlingua",
    "refiner_model_path": "/path/to/llmlingua-model",
    "refiner_input_prompt_flag": True,  # 是否将 prompt 作为输入
    "llmlingua_config": {
        "rate": 0.55,  # 压缩率
    }
}

pipeline = SequentialPipeline(config)
# 精炼器会自动在检索后调用
dataset = pipeline.run(dataset)
```

### 3.7 评估器模块 (`flashrag/evaluator/`)

**核心文件**：
- [`evaluator.py`](flashrag/evaluator/evaluator.py) - 评估器类
- [`metrics.py`](flashrag/evaluator/metrics.py) - 评估指标

**支持的评估指标**：

#### 答案质量指标
| 指标 | 类名 | 描述 |
|------|------|------|
| EM | `ExactMatch` | 精确匹配 |
| F1 | `F1_Score` | Token 级别 F1 |
| Precision | `Precision_Score` | Token 级别精确率 |
| Recall | `Recall_Score` | Token 级别召回率 |
| BLEU | `BLEU` | BLEU 分数 |
| ROUGE | `Rouge_1/2/L` | ROUGE 系列 |
| 中文 ROUGE | `ZH_Rouge_*` | 中文 ROUGE (带分词) |

#### 检索质量指标
| 指标 | 类名 | 描述 |
|------|------|------|
| Recall@K | `Retrieval_Recall` | TopK 检索召回率 |
| Precision@K | `Retrieval_Precision` | TopK 检索精确率 |

#### 其他指标
| 指标 | 类名 | 描述 |
|------|------|------|
| LLM Judge | `LLMJudge` | 基于 LLM 的评分 |
| Token Count | `CountToken` | 输入 token 统计 |
| 高考准确率 | `GAOKAOMM_Accuracy` | 高考多选题准确率 |

**评估器使用示例**：
```python
from flashrag.evaluator import Evaluator

evaluator = Evaluator(config)
eval_result = evaluator.evaluate(dataset)
# 结果自动保存到 save_dir/metric_score.txt
```

### 3.8 提示模板模块 (`flashrag/prompt/`)

**核心文件**：
- [`base_prompt.py`](flashrag/prompt/base_prompt.py) - 提示模板基类

**PromptTemplate 使用**：
```python
from flashrag.prompt import PromptTemplate

# 创建模板
prompt_template = PromptTemplate(
    config,
    system_prompt="根据给定文档回答问题。\n{reference}",
    user_prompt="问题：{question}\n答案："
)

# 生成提示
prompt = prompt_template.get_string(
    question="什么是 RAG?",
    retrieval_result=[{"contents": "RAG 是检索增强生成..."}]
)
```

---

## 4. 快速入门示例

### 4.1 最简单的 RAG 流程

```python
from flashrag.config import Config
from flashrag.utils import get_dataset
from flashrag.pipeline import SequentialPipeline
from flashrag.prompt import PromptTemplate

# 1. 配置
config_dict = {
    "data_dir": "dataset/",
    "index_path": "indexes/e5_Flat.index",
    "corpus_path": "indexes/corpus.jsonl",
    "model2path": {
        "e5": "intfloat/e5-base-v2",
        "llama3-8B-instruct": "meta-llama/Meta-Llama-3-8B-Instruct"
    },
    "generator_model": "llama3-8B-instruct",
    "retrieval_method": "e5",
    "retrieval_topk": 3,
    "metrics": ["em", "f1"],
    "save_intermediate_data": True,
}
config = Config(config_dict=config_dict)

# 2. 加载数据集
all_split = get_dataset(config)
test_data = all_split["test"]

# 3. 创建管道
prompt_template = PromptTemplate(
    config,
    system_prompt="根据给定文档回答问题。只输出答案。\n{reference}",
    user_prompt="问题：{question}\n答案："
)
pipeline = SequentialPipeline(config, prompt_template=prompt_template)

# 4. 运行推理
output_dataset = pipeline.run(test_data, do_eval=True)

# 5. 获取结果
print("预测答案:", output_dataset.pred)
print("评估结果:", output_dataset.output[0].get("metric_score", {}))
```

### 4.2 自定义管道

```python
from flashrag.pipeline import BasicPipeline
from flashrag.utils import get_retriever, get_generator

class MyPipeline(BasicPipeline):
    def __init__(self, config, prompt_template=None):
        super().__init__(config, prompt_template)
        self.retriever = get_retriever(config)
        self.generator = get_generator(config)

    def run(self, dataset, do_eval=True):
        # 检索
        retrieval_results = self.retriever.batch_search(dataset.question)
        dataset.update_output("retrieval_result", retrieval_results)

        # 构建提示
        prompts = [
            self.prompt_template.get_string(question=q, retrieval_result=r)
            for q, r in zip(dataset.question, retrieval_results)
        ]
        dataset.update_output("prompt", prompts)

        # 生成
        preds = self.generator.generate(prompts)
        dataset.update_output("pred", preds)

        # 评估
        return self.evaluate(dataset, do_eval=do_eval)

# 使用
pipeline = MyPipeline(config, prompt_template)
result = pipeline.run(dataset)
```

### 4.3 使用 Demo (Streamlit)

```bash
# 安装依赖
pip install streamlit

# 运行 demo
cd examples/quick_start
streamlit run demo_en.py
```

---

## 5. 构建自己的 RAG 评估系统

### 5.1 环境准备

```bash
# 基础安装
pip install flashrag-dev --pre

# 或从源码安装
git clone https://github.com/RUC-NLPIR/FlashRAG.git
cd FlashRAG
pip install -e .

# 可选依赖
pip install vllm>=0.4.1              # vLLM 加速
pip install sentence-transformers    # Sentence Transformers
pip install pyserini                 # BM25 (Pyserini 后端)

# FAISS 安装 (必须使用 conda)
conda install -c pytorch faiss-cpu=1.8.0        # CPU 版
# 或
conda install -c pytorch -c nvidia faiss-gpu=1.8.0  # GPU 版
```

### 5.2 准备自己的数据集

**数据格式要求**：
```jsonl
{"id": "1", "question": "问题内容", "golden_answers": ["答案 1", "答案 2"], "metadata": {}}
{"id": "2", "question": "另一个问题", "golden_answers": ["另一个答案"], "choices": []}
```

**存放位置**：
```
dataset/
└── my_dataset/
    ├── train.jsonl    # 训练集 (可选)
    ├── dev.jsonl      # 开发集 (可选)
    └── test.jsonl     # 测试集 (必需)
```

### 5.3 准备自己的语料库和索引

**语料库格式**：
```jsonl
{"id": "0", "contents": "文档标题\n文档内容..."}
{"id": "1", "contents": "另一个标题\n另一个内容..."}
```

**构建索引**：
```bash
# 1. 稠密检索索引
python -m flashrag.retriever.index_builder \
  --retrieval_method e5 \
  --model_path intfloat/e5-base-v2 \
  --corpus_path my_corpus.jsonl \
  --save_dir my_indexes/ \
  --use_fp16 \
  --batch_size 256

# 2. BM25 索引
python -m flashrag.retriever.index_builder \
  --retrieval_method bm25 \
  --corpus_path my_corpus.jsonl \
  --bm25_backend bm25s \
  --save_dir my_indexes/
```

### 5.4 配置文件模板

```yaml
# my_rag_config.yaml

# ============ 全局路径 ============
model2path:
  e5: "intfloat/e5-base-v2"
  llama3-8B-instruct: "meta-llama/Meta-Llama-3-8B-Instruct"

model2pooling:
  e5: "mean"

method2index:
  e5: "my_indexes/e5_Flat.index"

# ============ 环境设置 ============
data_dir: "dataset/"
save_dir: "output/"
gpu_id: "0"
dataset_name: "my_dataset"
split: ["test"]
seed: 2024

# ============ 检索设置 ============
retrieval_method: "e5"
index_path: "my_indexes/e5_Flat.index"
corpus_path: "my_corpus.jsonl"
retrieval_topk: 5
retrieval_batch_size: 256
retrieval_use_fp16: True
use_retrieval_cache: False
save_retrieval_cache: False

# ============ 生成设置 ============
generator_model: "llama3-8B-instruct"
framework: "hf"  # hf / vllm / fschat
generator_max_input_len: 2048
generator_batch_size: 4
generation_params:
  max_tokens: 256
  temperature: 0.7

# ============ 评估设置 ============
metrics: ["em", "f1", "acc", "rouge-l"]
metric_setting:
  retrieval_recall_topk: 5
  tokenizer_name: "gpt-4"
save_metric_score: True
save_intermediate_data: True
save_note: "my_experiment"
```

### 5.5 完整评估流程

```python
from flashrag.config import Config
from flashrag.utils import get_dataset
from flashrag.pipeline import SequentialPipeline
from flashrag.prompt import PromptTemplate

# 1. 加载配置
config = Config("my_rag_config.yaml")

# 2. 加载数据集
all_split = get_dataset(config)
test_data = all_split["test"]

# 3. 创建管道
prompt_template = PromptTemplate(
    config,
    system_prompt="Answer the question based on the given document. Only give me the answer.\n{reference}",
    user_prompt="Question: {question}\nAnswer:"
)
pipeline = SequentialPipeline(config, prompt_template=prompt_template)

# 4. 运行评估
output_dataset = pipeline.run(test_data, do_eval=True)

# 5. 查看结果
print(f"总样本数：{len(output_dataset)}")
print(f"预测答案样本：{output_dataset.pred[:3]}")

# 6. 评估结果保存在 output/my_experiment/metric_score.txt
```

---

## 6. 高级功能

### 6.1 使用多检索器融合

```yaml
use_multi_retriever: True
multi_retriever_setting:
  merge_method: "rrf"  # concat / rrf / rerank
  topk: 5
  retriever_list:
    - retrieval_method: "e5"
      retrieval_topk: 10
      index_path: "indexes/e5.index"
    - retrieval_method: "bm25"
      retrieval_topk: 10
      index_path: "indexes/bm25.index"
```

### 6.2 使用重排序器

```yaml
use_reranker: True
rerank_model_name: "bge-reranker"
rerank_model_path: "BAAI/bge-reranker-base"
rerank_topk: 5
rerank_max_length: 512
rerank_batch_size: 256
```

### 6.3 使用推理管道（Reasoning Pipeline）

```python
from flashrag.pipeline import ReasoningPipeline

config_dict = {
    "is_reasoning": True,
    "generator_model": "Qwen-2.5-7B-base-RAG-RL",
    # ... 其他配置
}
config = Config(config_dict=config_dict)
pipeline = ReasoningPipeline(config, max_iter=5)
result = pipeline.run(dataset)
```

### 6.4 使用 WebUI

```bash
# 安装 Gradio
pip install gradio==5.9.1

# 启动 WebUI
cd webui
python interface.py
```

---

## 7. 支持的 RAG 方法

### 7.1 顺序型方法
| 方法 | 描述 |
|------|------|
| Standard RAG | 标准 RAG 流程 |
| LongLLMLingua | 基于 LLMLingua 的长文档压缩 |
| RECOMP-abstractive | 基于摘要的文档压缩 |
| Selective-Context | 基于自信息的上下文选择 |
| Trace | 基于知识图谱的精炼 |
| Spring | 基于嵌入表训练的增强 |

### 7.2 分支型方法
| 方法 | 描述 |
|------|------|
| REPLUG | 多生成路径概率整合 |
| SuRe | 基于文档的生成结果排序 |

### 7.3 条件型方法
| 方法 | 描述 |
|------|------|
| SKR | 基于检索知识判断是否检索 |
| Adaptive-RAG | 根据查询类型自适应选择流程 |

### 7.4 循环型方法
| 方法 | 描述 |
|------|------|
| Ret-Robust | 鲁棒性检索增强 |
| Self-RAG | 自适应检索和反思 |
| FLARE | 生成过程中的动态检索 |
| Iter-Retgen | 迭代检索和生成 |
| IRCoT | 结合思维链的检索 |
| RQRAG | 基于强化学习的检索 |

### 7.5 推理型方法 (NEW!)
| 方法 | 描述 |
|------|------|
| Search-R1 | 基于强化学习的搜索推理 |
| R1-Searcher | 检索推理一体化 |
| O2-Searcher | 优化搜索推理 |
| AutoRefine | 自动推理精炼 |
| ReaRAG | 推理增强 RAG |
| CoRAG | 基于思维链的 RAG |
| SimpleDeepSearcher | 简单深度搜索 |

---

## 8. 常见问题 (FAQ)

### Q1: 如何设置不同的实验参数？
参考 `docs/configuration.md` 或在配置文件中修改对应字段。

### Q2: 如何构建自己的语料库索引？
参考第 5.3 节，使用 `index_builder` 模块。

### Q3: 如何复现论文中的方法？
参考 `examples/methods/` 目录和 `docs/reproduce_experiment.md`。

### Q4: 如何使用 GPU？
在配置中设置 `gpu_id`，确保正确安装 CUDA 和 FAISS-GPU。

### Q5: 如何保存中间结果？
设置 `save_intermediate_data: True`，结果会保存在 `output/` 目录。

### Q6: 如何使用 OpenAI 模型？
```yaml
framework: "openai"
generator_model: "gpt-4"
openai_setting:
  api_key: "sk-..."
  base_url: "https://api.openai.com/v1"
```

---

## 9. 扩展开发指南

### 9.1 自定义检索器

```python
from flashrag.retriever.retriever import BaseRetriever

class MyRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        # 初始化自定义检索器

    def search(self, query, num=None, return_score=False):
        # 实现检索逻辑
        return results

    def batch_search(self, queries, num=None):
        # 实现批量检索
        return all_results
```

### 9.2 自定义生成器

```python
from flashrag.generator.generator import BaseGenerator

class MyGenerator(BaseGenerator):
    def generate(self, input_list, **params):
        # 实现生成逻辑
        return responses
```

### 9.3 自定义管道

```python
from flashrag.pipeline import BasicPipeline

class MyPipeline(BasicPipeline):
    def run(self, dataset, do_eval=True):
        # 实现自定义流程
        return dataset
```

### 9.4 自定义评估指标

```python
from flashrag.evaluator.metrics import BaseMetric

class MyMetric(BaseMetric):
    metric_name = "my_metric"

    def calculate_metric(self, data):
        pred_list = data.pred
        golden_answers_list = data.golden_answers
        # 计算指标
        score_list = [...]
        avg_score = sum(score_list) / len(score_list)
        return {self.metric_name: avg_score}, score_list
```

---

## 10. 参考资源

### 10.1 官方文档
- GitHub: https://github.com/RUC-NLPIR/FlashRAG
- HuggingFace Datasets: https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets
- 论文: https://arxiv.org/abs/2405.13576

### 10.2 文档目录
- `docs/zh-cn/` - 中文文档
  - `component/` - 组件说明
  - `configuration/` - 配置说明
  - `data_preparation/` - 数据准备
  - `get_started/` - 快速开始
- `docs/original_docs/` - 原始文档

### 10.3 示例目录
- `examples/quick_start/` - 快速入门示例
- `examples/methods/` - 各方法实现
- `examples/run_mm/` - 多模态示例

---

## 11. 总结

FlashRAG 是一个功能强大且灵活的 RAG 研究工具包，具有以下优势：

1. **模块化设计**：各组件独立，易于替换和扩展
2. **丰富的方法支持**：23 种 SOTA 方法开箱即用
3. **完善的评估体系**：多种评估指标全面衡量效果
4. **易用的接口**：简洁的 API 和可视化界面
5. **活跃的社区**：持续更新和维护

对于想要构建自己 RAG 评估系统的用户，建议按以下步骤进行：

1. 熟悉基础配置和数据结构
2. 运行快速入门示例
3. 准备自己的数据集和语料库
4. 构建索引并配置参数
5. 运行评估并分析结果
6. 根据需要扩展自定义组件
