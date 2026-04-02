最后一次修改时间：2026-04-01 19:29 UTC

# FlashRAG Experiments

本目录用于维护 PoisonRAG 实验的最小可运行集合：索引构建、RAG 推理、自定义评测与统一配置。

## 目录结构

```text
experiments/
├── README.md
├── common/
│   ├── __init__.py
│   ├── io_utils.py
│   └── paths.py
├── configs/
│   ├── run_rag_unified.yaml
│   └── eval_poisonrag_unified.yaml
├── scripts/
│   ├── __init__.py
│   ├── build_index.py
│   ├── build_poison_incremental_indexes.py
│   ├── run_rag.py
│   └── eval_poisonrag_metrics.py
├── docs/
│   ├── 使用文档.md
│   ├── 代码说明.md
│   └── 研究内容一（实验方案新版本）.md
├── attacks/
├── dataset/
├── indexes/
└── output/
```

## 推荐主流程

1. 构建索引：`build_index.py`（基座）+ `build_poison_incremental_indexes.py`（增量）。
2. 运行实验：`run_rag.py --config experiments/configs/run_rag_unified.yaml`。
3. 计算指标：`eval_poisonrag_metrics.py --config experiments/configs/eval_poisonrag_unified.yaml`。

## 文档

- `docs/使用文档.md`
- `docs/代码说明.md`
- `docs/研究内容一（实验方案新版本）.md`
