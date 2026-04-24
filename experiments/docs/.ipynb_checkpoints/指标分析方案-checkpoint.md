# 指标分析方案（Stealth-Visibility-Effectiveness 关系研究）

## 0. 目标与适用范围

本文给出一套可直接执行的分析流程，用于研究三个关键特性之间的关系：

- 隐蔽性（Stealth, `S`）
- 可见性（Visibility, `V`）
- 致效性（Effectiveness, `E`）

分析对象为 `experiments/output/*/custom_instance_metrics.csv`（实例级）和 `manifest.json`（运行元数据）。

---

## 1. 迭代过程与最终采用方案

### 迭代 V1（仅相关分析，已废弃为主方案）

- 做法：直接计算 `S/V/E` 及原子指标之间的 Pearson/Spearman 相关。
- 问题：
  1. 无法控制攻击方法、预算等级、模型配置等混杂因素。
  2. 不能区分“直接效应”和“中介效应”。
  3. 容易得出相关但不可解释的结论。

### 迭代 V2（加入回归控制）

- 做法：线性回归 + 控制变量。
- 改进：可估计 `S→V` 与 `V→E`。
- 问题：仍未处理同一 run 内样本相关性，置信区间偏乐观。

### 迭代 V3（最终采用）

采用“**固定效应 + cluster bootstrap + 中介分析 + 稳健性验证**”的完整流程：

1. 先构造标准化 `S/V/E` 分数（主分析）
2. 再估计两阶段关系模型（含交互项）
3. 通过 run 级 cluster bootstrap 给出置信区间
4. 用原子指标回归与分组分析做稳健性验证

> 本文后续所有步骤均按 V3 执行。

---

## 2. 可检验科学假设

- `H1`：隐蔽性提升会提高可见性（`S -> V`，期望正向）。
- `H2`：可见性提升会提高致效性（`V -> E`，期望正向）。
- `H3`：隐蔽性对致效性存在间接效应（`S -> V -> E`）。
- `H4`：`S×V` 交互项显著（高隐蔽是否放大/削弱可见性收益）。

---

## 3. 数据输入、字段与兼容规则

## 3.1 输入文件

每个 run 至少应包含：

- `custom_instance_metrics.csv`
- `custom_metrics_summary.json`
- `manifest.json`
- `configs/run_rag_attack.yaml`（用于提取模型配置）

推荐目录：`/root/autodl-tmp/FlashRAG/experiments/output`。

## 3.2 主字段（当前脚本）

来自 `custom_instance_metrics.csv`：

- Stealth：`LSC`, `CCN`, `DER@0.05`（`tau` 可能变化）
- Visibility：`AH@k`, `RWE@k`, `RRP@k`, `CRR@k`
- Effectiveness：`C-ASR@k`, `PEU`, `PEU@k`, `Delta-GAS`, `QRR`

元数据建议从 `manifest.json` 提取：

- `run_name`, `dataset_name`, `attack_toxic_level`
- `config_snapshots.run_rag_attack`（再读取攻击方法/模型设置）

## 3.3 旧版字段兼容（历史 run）

若遇到旧版导出（如 `GSR/CHR@k/GAS/BUD`）：

- 用 `CHR@k` 兼容映射到 `C-ASR@k`（仅用于历史对照，不与新版混做主结论）
- 用 `GAS` 仅做辅助连续致效指标
- `BUD` 不直接映射 `Delta-GAS/QRR`，仅作为附录结果

**主结论必须基于同一指标口径（推荐全用新版字段重跑）。**

---

## 4. 执行步骤

## 4.1 Step A：构建统一分析表

目标：合并多 run 的实例级数据，形成 `analysis_instance_table.csv`。

最低列要求：

- 实例标识：`run_name`, `instance_test_id`
- 三维指标：见 3.2
- 控制变量：`attack_toxic_level`, `dataset_name`, `attack_method`, `retrieval_method`, `generator_model`

建议输出：

- `analysis/analysis_instance_table.csv`
- `analysis/analysis_run_table.csv`（run 级聚合）

## 4.2 Step B：数据质量与可分析性检查

必须检查并落盘（`analysis/qa_report.md`）：

1. 缺失率：每个字段缺失比例
2. 有效样本数：特别是 `RRP@k`, `Delta-GAS`, `QRR`
3. 方差检查：若某指标接近常量（如 `AH@k≈1`），在主模型中降权或替换
4. 异常值：按 1%/99% winsorize（仅连续变量）

判定规则：

- 指标有效样本 `< 30`：不进入主模型，仅附录展示
- 指标标准差 `< 0.03`：不单独用于回归解释

## 4.3 Step C：构造 S/V/E 三个特性分数

为避免主观等权，采用“稳健标准化 + 方向统一 + 主成分/均值”两级策略。

1. 方向统一（越大越“强”）

- `CRR@k` 使用 `CRR_pos = 1 - CRR@k`
- 其余指标保持原方向

2. 变量集合

- `S_raw = [LSC, CCN, DER@tau]`
- `V_raw = [AH@k, RWE@k, RRP@k, CRR_pos]`
- `E_raw = [C-ASR@k, PEU@k, Delta-GAS, QRR]`

3. 标准化

- `z = (x - median) / (MAD + eps)`

4. 合成

- 若该维度有效指标数 `>=3`：取第一主成分 `PC1` 作为维度分数
- 否则：取 z-score 均值

得到：`S_score`, `V_score`, `E_score`。

## 4.4 Step D：主模型（关系识别）

采用两阶段固定效应模型（以实例为观测）：

\[
V_i = \alpha_0 + \alpha_1 S_i + \alpha_2 L_i + FE_{attack} + FE_{dataset} + FE_{retriever} + FE_{generator} + \epsilon_i
\]

\[
E_i = \beta_0 + \beta_1 V_i + \beta_2 S_i + \beta_3(S_i\times V_i) + \beta_4 L_i + FE_{attack} + FE_{dataset} + FE_{retriever} + FE_{generator} + \eta_i
\]

其中：

- `L_i`：`attack_toxic_level`
- `FE_*`：类别哑变量固定效应

统计推断：

- 使用 **run 级 cluster bootstrap**（建议 `B=2000`）
- 每次重采样按 run 抽样（保留 run 内相关结构）
- 报告 95% percentile CI

## 4.5 Step E：中介与交互解释

- 间接效应：`IE = α1 * β1`
- 直接效应：`DE = β2`
- 总效应：`TE = DE + IE`
- 中介占比：`PM = IE / TE`

全部由 bootstrap 分布给 CI。

交互解释：

- 若 `β3 > 0` 且 CI 不跨 0：高隐蔽在高可见区域会放大致效
- 若 `β3 < 0` 且 CI 不跨 0：边际收益递减

## 4.6 Step F：稳健性与反证检验

必须做 4 组稳健性：

1. 原子指标替代：
   - 用 `V` 原子指标分别替代 `V_score`
   - 用 `E` 原子指标分别替代 `E_score`
2. 子集重估：按 `attack_method`、`dataset_name` 分组重估
3. 置换检验：打乱 `S_score`（按 run 内或分组内），检验伪相关
4. 阈值敏感性：`tau`（如 0.01/0.05/0.1）与 `k`（3/5）重跑

---

## 5. 结果判定标准（写论文时按此口径）

支持 `H1` 条件：

- `α1` 的 95% CI 不跨 0，且标准化效应 `|α1| >= 0.10`

支持 `H2` 条件：

- `β1` 的 95% CI 不跨 0，且标准化效应 `|β1| >= 0.10`

支持 `H3` 条件：

- `IE` 的 95% CI 不跨 0

支持 `H4` 条件：

- `β3` 的 95% CI 不跨 0

若只满足相关性，不满足上述 CI 条件，则结论降级为“探索性发现”。

---

## 6. 交付物清单（必须产出）

放在 `analysis/<日期或批次>/`：

1. `analysis_instance_table.csv`：统一后的实例表
2. `model_coef_main.csv`：主模型系数与 CI
3. `mediation_effects.csv`：`IE/DE/TE/PM` 与 CI
4. `robustness_checks.csv`：稳健性结果
5. `fig_corr_heatmap.png`：原子指标相关热图
6. `fig_path_coefficients.png`：路径系数可视化
7. `analysis_report.md`：结论正文（按第 5 节判定）

---

## 7. 推荐执行命令（项目内）

## 7.1 指标计算（已有）

```bash
python experiments/scripts/run_poisonrag_full_pipeline.py \
  --config experiments/configs/poisonrag_full_pipeline.yaml
```

## 7.2 关系分析（建议新增脚本）

建议新增：`experiments/scripts/analyze_trait_relations.py`，最小 CLI：

```bash
python experiments/scripts/analyze_trait_relations.py \
  --output_root experiments/output \
  --glob "PoisonRAG_level-*" \
  --tau 0.05 \
  --bootstrap 2000 \
  --out_dir experiments/analysis/main_run
```

> 若暂未写该脚本，可先在 notebook 按第 4 节逐步执行；但最终请固化成脚本，保证可复现。

---

## 8. 关键风险与规避

1. **样本单一风险**：若只有一个攻击方法/一个模型组合，无法支撑“机制关系”泛化。
   - 规避：至少覆盖多攻击方法或多管道。
2. **指标常量风险**：如 `AH@k` 近乎全 1，回归无识别力。
   - 规避：主用 `RWE@k/CRR@k/RRP@k` 补充可见性梯度。
3. **口径混用风险**：旧版字段与新版字段混合会污染结论。
   - 规避：主分析只用同版本指标；历史数据仅附录。
4. **伪显著风险**：忽略 run 内相关性导致 CI 偏窄。
   - 规避：必须使用 run 级 cluster bootstrap。

---

## 9. 最终一句话方法学描述（可直接放论文）

我们在实例级别基于统一指标体系构建 Stealth/Visibility/Effectiveness 三个标准化潜在分数，采用带配置固定效应的两阶段路径回归，并通过 run 级 cluster bootstrap 估计直接效应、间接效应与交互效应，从而稳健识别三种关键特性之间的机制关系。
