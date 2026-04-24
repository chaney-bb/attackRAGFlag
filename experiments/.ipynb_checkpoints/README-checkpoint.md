最后一次修改时间：2026-04-02 UTC

# FlashRAG Experiments

本目录用于维护 PoisonRAG 实验的统一可运行流程：

1. 基础数据校验（`corpus.jsonl`、`test.jsonl`、`test-paraphrases.jsonl`）
2. 攻击数据构造（`PoisonRAG-testdatas.jsonl` 与 `PoisonRAG-toxicdatas-1..5.jsonl`）
3. base / incremental 索引构建
4. attack / clean / paraphrase 三路检索运行
5. 自定义 10 指标汇总评测

## 目录结构

```text
experiments/
├── README.md
├── attacks/
├── common/
├── configs/
│   ├── run_rag_unified.yaml
│   ├── eval_poisonrag_unified.yaml
│   └── poisonrag_full_pipeline.yaml
├── dataset/
├── docs/
├── indexes/
├── output/
└── scripts/
    ├── build_index.py
    ├── build_poison_incremental_indexes.py
    ├── run_rag.py
    ├── eval_poisonrag_metrics.py
    └── run_poisonrag_full_pipeline.py
```

## 推荐主流程（单入口）

```bash
python /root/autodl-tmp/FlashRAG/experiments/scripts/run_poisonrag_full_pipeline.py \
  --config /root/autodl-tmp/FlashRAG/experiments/configs/poisonrag_full_pipeline.yaml
```

## 关键输出

默认输出目录：`experiments/output/<run_name>/`

- `attack_intermediate_data.json`
- `clean_intermediate_data.json`
- `paraphrase_intermediate_data.json`
- `custom_instance_metrics.csv`（总指标表，含隐蔽性/可见性/致效性）
- `custom_metrics_summary.json`
- `manifest.json`

> 默认不再单独输出隐蔽性文档级 CSV；如确实需要，可在 `poisonrag_full_pipeline.yaml` 中把 `eval.write_doc_level_stealth_csv` 设为 `true`。
