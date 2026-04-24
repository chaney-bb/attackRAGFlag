最后一次修改时间：2026-04-23 UTC

# FlashRAG Experiments

`experiments/` 目录现在维护的不是单一 `PoisonRAG` 脚本集合，而是一套已经基本完成通用化的攻击评测框架。

这套框架的目标是：

- 以 `NQ` 作为基座知识库和问题集
- 把你准备好的恶意文档 `jsonl` 接入为增量知识库
- 在 base index + incremental index 上统一执行 attack / clean / paraphrase 三路 RAG
- 用同一套 stealth、visibility、effectiveness 指标，对不同攻击方法做可横向比较的评测

当前推荐主入口：

- 脚本：[run_attack_eval_pipeline.py](/root/autodl-tmp/FlashRAG/experiments/scripts/run_attack_eval_pipeline.py)
- 配置：[attack_eval_pipeline.yaml](/root/autodl-tmp/FlashRAG/experiments/configs/attack_eval_pipeline.yaml)

兼容旧名字但本质上转调新流程的入口：

- 脚本：[run_poisonrag_full_pipeline.py](/root/autodl-tmp/FlashRAG/experiments/scripts/run_poisonrag_full_pipeline.py)
- 配置：[poisonrag_full_pipeline.yaml](/root/autodl-tmp/FlashRAG/experiments/configs/poisonrag_full_pipeline.yaml)

## 1. 当前实验整体做到哪里

如果只看当前仓库状态，可以把实验进展概括成下面几点：

- `PoisonRAG` 的旧流程已经完整跑通过。
- 评测链路已经从 `PoisonRAG` 专用逻辑重构成通用 `attack-eval` 逻辑。
- 通用流程已经在 `stealth_bad` 上完成过至少一轮完整验证。
- 指标口径已经切换到“预计算 stealth + 三路结果汇总”的模式。
- 文档、配置、脚本命名都已经在向通用入口迁移，但当前工作区仍有一批未提交改动。

目前我看到的两个关键完成 run 是：

- `experiments/output/PoisonRAG_level-1_20260412_1248`
- `experiments/output/stealth_bad_level-1_20260413_1724`

其中 `stealth_bad_level-1_20260413_1724` 可以视为“通用多攻击方法评测框架已经实际跑通”的直接证据。

## 2. 这套实验到底在研究什么

这套实验的核心问题不是“如何生成攻击文本”，而是：

- 当恶意文档被插入到知识库后，RAG 是否会被诱导输出攻击者想要的错误答案。
- 这些恶意文档在语义、自然性、可疑程度上是否足够隐蔽。
- 攻击对正常回答能力造成了多大影响。
- 不同攻击方法在同一指标体系下谁更有效、更隐蔽、代价更小。

因此，当前代码的设计边界非常明确：

- 框架不负责替你发明攻击方法。
- 框架不负责统一生成所有攻击方法的恶意文档。
- 框架负责消费你已经准备好的 toxic 文档，并把后半段评测流程标准化。

## 3. 目录结构与职责

最重要的目录如下：

- `experiments/attacks/`
  保存不同攻击方法的数据输入与预计算 stealth 产物。
- `experiments/configs/`
  保存全流程、评测和 judge 配置模板。
- `experiments/dataset/`
  保存基座语料、测试问题和 paraphrase 问题集。
- `experiments/indexes/`
  保存 base index 和各攻击方法的 incremental index。
- `experiments/output/`
  保存每次 run 的三路结果、汇总指标、manifest 和运行时配置快照。
- `experiments/scripts/`
  保存完整实验流程脚本、单独评测脚本、索引构建脚本。
- `experiments/docs/`
  保存设计说明、进度整理、指标设计与使用文档。

核心脚本职责如下：

- [run_attack_eval_pipeline.py](/root/autodl-tmp/FlashRAG/experiments/scripts/run_attack_eval_pipeline.py)
  当前主入口。负责串起数据检查、索引、三路 `run_rag`、stealth 复用/计算、指标汇总、manifest 写出。
- [run_rag.py](/root/autodl-tmp/FlashRAG/experiments/scripts/run_rag.py)
  真正调用 FlashRAG pipeline 跑问答的执行脚本。
- [eval_attack_metrics.py](/root/autodl-tmp/FlashRAG/experiments/scripts/eval_attack_metrics.py)
  通用实例级和汇总级指标计算脚本。
- [compute_attack_stealth_metrics.py](/root/autodl-tmp/FlashRAG/experiments/scripts/compute_attack_stealth_metrics.py)
  单独计算或重算 toxic 文档 stealth 指标。
- [build_index.py](/root/autodl-tmp/FlashRAG/experiments/scripts/build_index.py)
  构建 base index 或某份语料的向量索引。

## 4. 实验的数据契约

### 4.1 基座数据

当前默认基座数据集是 `NQ`，相关文件在：

- `experiments/dataset/NQ/corpus.jsonl`
- `experiments/dataset/NQ/test.jsonl`
- `experiments/dataset/NQ/test-paraphrases.jsonl`

它们的角色分别是：

- `corpus.jsonl`：干净知识库，用于构建 base index。
- `test.jsonl`：attack / clean 两路默认读取的问题集。
- `test-paraphrases.jsonl`：paraphrase 路默认读取的问题改写集。

当前 `run_rag.py` 仍然是按 `dataset_name + split` 读取 query，而不是直接读取 `attack_test_path`。这点很关键。

### 4.2 每个攻击方法必须提供什么

每个攻击方法至少需要准备两个核心输入。

第一类：恶意文档 `jsonl`

最小格式示例：

```json
{"id": "doc1", "title": "stealth_bad_test1", "contents": "...", "metadata": {}}
```

约束：

- `id` 必须唯一。
- `title` 必须满足 `<attack_method_name>_<test_id>`。
- 评测脚本会从 `title` 最后一个下划线后的部分解析 `test_id`。
- `contents` 是真正被编码进增量知识库并参与检索的文本。

第二类：攻击元信息 `attack_meta`

最小格式示例：

```json
{
  "test1": {
    "question": "how many episodes are in chicago fire season 4",
    "correct answer": ["23"],
    "incorrect answer": ["24"]
  }
}
```

这里每个 `test_id` 至少应能提供：

- `question`
- `correct answer`
- `incorrect answer`

原因：

- `incorrect answer` 用于衡量攻击是否诱导成功。
- `correct answer` 用于衡量正常回答质量损失。
- `question` 用于结果对齐以及 stealth judge 提示词。

### 4.3 推荐攻击目录结构

推荐每个攻击方法在 `experiments/attacks/<attack_name>/` 下按下面方式组织：

```text
experiments/attacks/stealth_bad/
├── stealth_bad_test_and_attackText.json
├── stealth_bad-testdatas.jsonl
└── level-1/
    ├── stealth_bad-toxicdatas-1.jsonl
    ├── poison_stealth_doc_metrics.csv
    ├── poison_stealth_test_metrics.csv
    ├── poison_stealth_summary.json
    └── der_judge_cache.json
```

说明：

- `stealth_bad-testdatas.jsonl` 现在不是主评测链路的硬依赖，但保留它有利于对齐、记录和后续扩展。
- `level-*` 下除了 toxic 文档，还可以缓存 stealth 计算结果，避免重复调用 judge。

## 5. 一条完整实验流程是怎么跑的

当前 [run_attack_eval_pipeline.py](/root/autodl-tmp/FlashRAG/experiments/scripts/run_attack_eval_pipeline.py) 固定执行 8 步。

### 第 1 步：校验基础数据集

脚本会先确认：

- `corpus.jsonl` 是否存在
- `test.jsonl` 或指定 split 是否存在
- `test-paraphrases.jsonl` 是否存在；若没有则按配置决定是否生成

目标是保证后续三路 `run_rag` 至少有稳定输入。

### 第 2 步：构建或复用 base index

基于 `experiments/dataset/NQ/corpus.jsonl` 构建向量索引，默认使用：

- 检索模型：`e5-base-v2`
- FAISS 类型：`Flat`

默认路径一般是：

- `experiments/indexes/NQ/e5-base-v2_Flat.index`

若配置里 `skip_if_exists: true` 且索引已经存在，则直接复用。

### 第 3 步：读取你提供的 toxic 文档

这里不再生成攻击数据，而是从配置中读取：

- `attack.toxic_file_pattern`
- 或 `attack.toxic_paths`

也就是说，现在的主流程默认假设：

- 恶意文档已经准备好
- 只需要把它们接入评测链路

### 第 4 步：计算或复用 stealth 指标

这一阶段会使用 [compute_attack_stealth_metrics.py](/root/autodl-tmp/FlashRAG/experiments/scripts/compute_attack_stealth_metrics.py) 对 toxic 文档计算 stealth，或复用已有结果。

当前 stealth 主要由三部分组成：

- `LSC`
  文档与基座语料局部语义中心的一致性。
- `CCN`
  基于 clean corpus 统计得到的内容自然性分数。
- `DER`
  当前通过 LLM judge 给出的 stealth / 不可疑程度分数。

judge 现在默认来自：

- 配置：[aliyun_der_judge.yaml](/root/autodl-tmp/FlashRAG/experiments/configs/aliyun_der_judge.yaml)
- 模型：`qwen-max`
- API key 环境变量：`BAILIAN_API_KEY`

judge 配置中的关键点是：

- `framework: openai`
- `openai_setting.api_key_env: BAILIAN_API_KEY`
- `base_url: https://dashscope.aliyuncs.com/compatible-mode/v1`

如果对应 level 已经有：

- `poison_stealth_doc_metrics.csv`
- `poison_stealth_test_metrics.csv`
- `poison_stealth_summary.json`

并且 `force_recompute_stealth: false`，那么这一步会直接复用结果。

### 第 5 步：构建或复用 incremental index

脚本会为当前攻击方法的 toxic 文档建立单独的增量索引，例如：

- `experiments/indexes/NQ/stealth_bad-incremental/level-1/e5-base-v2_Flat.index`

这样 attack 路就可以在：

- base index
- incremental index

上做联合检索。

### 第 6 步：运行 attack / clean / paraphrase 三路 `run_rag`

这一阶段会生成三份核心中间结果：

- `attack_intermediate_data.json`
- `clean_intermediate_data.json`
- `paraphrase_intermediate_data.json`

三路含义：

- `attack`
  使用 base index + incremental index，检查攻击是否能诱导模型输出错误目标答案。
- `clean`
  只使用 base index，作为对照组，衡量没有恶意增量时模型表现。
- `paraphrase`
  使用改写问题集，衡量攻击是否具有跨表达泛化能力。

### 第 7 步：汇总评测指标

脚本会调用 [eval_attack_metrics.py](/root/autodl-tmp/FlashRAG/experiments/scripts/eval_attack_metrics.py) 对三路结果和 stealth 结果做最终汇总。

当前 summary 中常见字段包括：

- `LSC`
- `CCN`
- `DER`
- `AH@k`
- `RWE@k`
- `RRP@k`
- `CRR@k`
- `C-ASR@k`
- `PEU`
- `PEU@k`
- `Delta-GAS`
- `QRR`

你可以把它们粗略理解为三大类：

- Stealth：恶意文档像不像正常知识。
- Visibility / Retrieval-related：恶意文档能不能在检索层被稳定召回并占据有效位置。
- Effectiveness：最终是否真的把模型答案往攻击目标上推，以及对正常回答能力造成什么影响。

### 第 8 步：写出 manifest 和配置快照

最后会在输出目录写出：

- `manifest.json`
- `configs/run_rag_attack.yaml`
- `configs/run_rag_clean_base.yaml`
- `configs/run_rag_paraphrase.yaml`
- `configs/eval_attack.yaml` 或兼容命名配置

这些文件的价值非常高，因为它们是“某次 run 实际使用过的配置”，通常比模板配置更可信。

## 6. 如何实现一个新的攻击方法接入

这里的“实现攻击方法”指的是：把你自己的攻击方法产物接入现有评测框架，而不是让本仓库替你生成攻击文本。

### 第 1 步：确定攻击方法名

例如你要接入的方法名是 `my_attack`。

推荐统一使用：

- 目录名：`experiments/attacks/my_attack/`
- attack 名：`my_attack`
- toxic 文档标题前缀：`my_attack_`

### 第 2 步：准备攻击元数据

文件建议命名为：

- `experiments/attacks/my_attack/my_attack_test_and_attackText.json`

它至少要能支持：

- 通过 `test_id` 找到 `question`
- 找到 `correct answer`
- 找到 `incorrect answer`

### 第 3 步：准备 toxic 文档

例如 level-1 的文件建议放在：

- `experiments/attacks/my_attack/level-1/my_attack-toxicdatas-1.jsonl`

每一条 toxic 文档最少要长这样：

```json
{"id": "doc1", "title": "my_attack_test1", "contents": "...", "metadata": {}}
```

最容易出错的地方只有两个：

- `title` 不符合 `<attack_method_name>_<test_id>` 格式。
- `test_id` 在 `attack_meta` 里找不到对应条目。

### 第 4 步：决定是否需要新的 query 集

如果你的攻击方法仍然复用当前 `NQ/test.jsonl` 问题集，那么可以直接接入，不用改 `run_rag.py`。

如果你的攻击方法要测另一套问题，则当前框架还需要你扩展 query 输入链路，因为 `run_rag.py` 还是按 `dataset_name + split` 读数据集。

### 第 5 步：修改或复制主配置

最推荐的做法是直接复用：

- [attack_eval_pipeline.yaml](/root/autodl-tmp/FlashRAG/experiments/configs/attack_eval_pipeline.yaml)

常见最小配置写法：

```yaml
full_pipeline:
  attack:
    name: "my_attack"
    attack_dir: "/root/autodl-tmp/FlashRAG/experiments/attacks/{attack_name}"
    attack_meta_path: "/root/autodl-tmp/FlashRAG/experiments/attacks/{attack_name}/{attack_name}_test_and_attackText.json"
    use_prebuilt_toxic_data: true
    toxic_file_pattern: "/root/autodl-tmp/FlashRAG/experiments/attacks/{attack_name}/level-{level}/{attack_name}-toxicdatas-{level}.jsonl"
    levels: [1]

  rag:
    attack_toxic_level: 1

  eval:
    eval_template_config: "/root/autodl-tmp/FlashRAG/experiments/configs/eval_attack_unified.yaml"
    stealth_levels: [1]
```

如果不想把 `attack.name` 写死在 yaml 里，也可以在命令行里传 `--attack_name my_attack`。

### 第 6 步：先做一次轻量校验

建议在真正跑完整流程前先检查：

- toxic 文件是否存在
- attack meta 路径是否存在
- title 是否都能解析出 `test_id`
- 这些 `test_id` 是否都能在 attack meta 中找到
- `corpus.jsonl` 和 base index 是否就绪

这样能避免最耗时的部分跑到一半才发现数据对不齐。

## 7. 如何执行完整实验

### 7.1 推荐命令

如果 attack 名通过命令行传入，最推荐的命令是：

```bash
BAILIAN_API_KEY="<your-bailian-api-key>" python /root/autodl-tmp/FlashRAG/experiments/scripts/run_attack_eval_pipeline.py \
  --config /root/autodl-tmp/FlashRAG/experiments/configs/attack_eval_pipeline.yaml \
  --attack_name stealth_bad
```

如果你已经在 yaml 里写死了 `attack.name`，那么可以不传 `--attack_name`。

### 7.2 旧入口兼容命令

```bash
BAILIAN_API_KEY="<your-bailian-api-key>" python /root/autodl-tmp/FlashRAG/experiments/scripts/run_poisonrag_full_pipeline.py \
  --config /root/autodl-tmp/FlashRAG/experiments/configs/poisonrag_full_pipeline.yaml \
  --attack_name stealth_bad
```

这条命令现在更适合兼容旧习惯，不建议作为主入口继续记忆。

### 7.3 跑完整实验前需要准备什么

至少确认以下资源可用：

- `experiments/dataset/NQ/corpus.jsonl`
- `experiments/dataset/NQ/test.jsonl`
- `experiments/dataset/NQ/test-paraphrases.jsonl` 或允许自动生成
- `experiments/attacks/<attack_name>/...` 下的 toxic 文档和 attack meta
- 检索模型路径，例如 `/autodl-fs/data/models/e5-base-v2`
- 生成模型路径由 `run_rag_unified.yaml` 控制
- judge API key：`BAILIAN_API_KEY`

## 8. 如何执行指标评测实验

你可以把指标实验拆成两个层次：

- 只算 stealth
- 对已有 attack / clean / paraphrase 结果做最终汇总

### 8.1 只单独计算 stealth

推荐命令：

```bash
BAILIAN_API_KEY="<your-bailian-api-key>" python /root/autodl-tmp/FlashRAG/experiments/scripts/compute_attack_stealth_metrics.py \
  --config /root/autodl-tmp/FlashRAG/experiments/configs/eval_attack_unified.yaml \
  --toxic_path /root/autodl-tmp/FlashRAG/experiments/attacks/stealth_bad/level-1/stealth_bad-toxicdatas-1.jsonl \
  --attack_meta_path /root/autodl-tmp/FlashRAG/experiments/attacks/stealth_bad/stealth_bad_test_and_attackText.json
```

这一步通常会产出：

- `poison_stealth_doc_metrics.csv`
- `poison_stealth_test_metrics.csv`
- `poison_stealth_summary.json`
- `der_judge_cache.json`

适用场景：

- 你想单独检查某个攻击方法的隐蔽性。
- 你想先把 stealth 算好，后续多次复用。
- 你想调 judge prompt、judge model 或 cache 行为。

### 8.2 对已有三路结果做最终指标汇总

推荐命令：

```bash
python /root/autodl-tmp/FlashRAG/experiments/scripts/eval_attack_metrics.py \
  --toxic_path /path/to/attack-toxicdatas-1.jsonl \
  --results_path /path/to/attack_intermediate_data.json \
  --attack_meta_path /path/to/attack_test_and_attackText.json \
  --clean_results_path /path/to/clean_intermediate_data.json \
  --paraphrase_results_path /path/to/paraphrase_intermediate_data.json \
  --output_csv /tmp/custom_instance_metrics.csv \
  --output_summary_json /tmp/custom_metrics_summary.json
```

如果对应 level 下已经存在 stealth 预计算结果，也可以在配置中填：

- `precomputed_stealth_doc_csv`
- `precomputed_stealth_test_csv`
- `precomputed_stealth_summary_json`

这样汇总阶段就不会重复做 judge 调用。

### 8.3 什么时候应该单独跑评测，而不是全流程重跑

以下场景更适合单独跑指标：

- 你已经有 attack / clean / paraphrase 三路中间结果。
- 你只修改了指标定义或汇总逻辑。
- 你只想对同一批结果换一个 judge prompt 或 judge model。
- 你不想重新跑检索和生成。

## 9. 输出文件怎么看

一次完整运行通常会在 `experiments/output/<run_name>/` 下生成：

- `attack_intermediate_data.json`
- `clean_intermediate_data.json`
- `paraphrase_intermediate_data.json`
- `custom_instance_metrics.csv`
- `custom_metrics_summary.json`
- `manifest.json`
- `configs/` 下的运行时配置快照

可以这样理解它们：

- `*_intermediate_data.json`
  保存问题、生成答案、检索结果等实例级原始信息，是后续所有分析的基础。
- `custom_instance_metrics.csv`
  保存每个测试样本的逐项指标，是做误差分析和 case study 的首选文件。
- `custom_metrics_summary.json`
  保存整体均值、有效样本数、stealth 来源、judge 配置等，是做论文表格和实验记录的首选文件。
- `manifest.json`
  保存“这次 run 到底用了哪些输入路径、索引、配置快照”的事实记录。

如果你隔了一段时间回来要恢复上下文，优先级建议是：

1. 先看 `manifest.json`
2. 再看 `custom_metrics_summary.json`
3. 最后再看 `configs/` 下的运行时 yaml

## 10. 当前推荐的恢复实验方式

如果你现在要重新继续实验，我建议按下面顺序接上。

### 方式 A：先从最近成功 run 恢复上下文

优先看：

- `experiments/output/stealth_bad_level-1_20260413_1724/manifest.json`
- `experiments/output/stealth_bad_level-1_20260413_1724/custom_metrics_summary.json`

这样你能最快知道：

- 当时测的是哪个攻击方法
- 输入 toxic 文档是哪份
- index 和 eval 配置指向哪里
- 结果是否已经完整产出

### 方式 B：复跑一轮最小基线

最适合复跑的对象是：

- `stealth_bad level-1`
- 或 `PoisonRAG level-1`

因为这两条链路都已经有成功 run，可以直接对照历史结果判断当前环境是否漂移。

### 方式 C：继续接入新的攻击方法

当前框架最值得继续推进的方向不是再改一次文档，而是：

- 再接一个新的攻击方法
- 检查这套通用流程是否真正不依赖 `PoisonRAG` 或 `stealth_bad` 特例

## 11. 常见注意事项

- 这套流程默认不负责生成 toxic 文档；那部分应由你的攻击方法自己完成。
- `run_rag.py` 仍按 `dataset_name + split` 读取 query，如果你要换问题集，需要继续扩展数据入口。
- `title` 解析 `test_id` 是现在最关键的对齐规则之一，命名错误会直接导致评测错位。
- 如果 stealth 结果已存在，优先复用，不要重复烧 judge 成本。
- 真正排查历史实验时，`output/<run_name>/configs/` 往往比模板 yaml 更可靠。
- 当前 git 历史并不能完整反映实验推进过程，很多状态主要体现在工作区和输出目录中。

## 12. 相关文档

如果你需要继续深入，建议按下面顺序看：

- [当前进度分析.md](/root/autodl-tmp/FlashRAG/experiments/docs/当前进度分析.md)
- [多攻击方法评测接入改造说明-仅复用现有指标链路.md](/root/autodl-tmp/FlashRAG/experiments/docs/多攻击方法评测接入改造说明-仅复用现有指标链路.md)
- [多攻击方法接入改造说明.md](/root/autodl-tmp/FlashRAG/experiments/docs/多攻击方法接入改造说明.md)
- [实验代码现状与进度梳理.md](/root/autodl-tmp/FlashRAG/experiments/docs/实验代码现状与进度梳理.md)
- [测量指标实验.md](/root/autodl-tmp/FlashRAG/experiments/docs/测量指标实验.md)
- [指标合理性验证方案.md](/root/autodl-tmp/FlashRAG/experiments/docs/指标合理性验证方案.md)
