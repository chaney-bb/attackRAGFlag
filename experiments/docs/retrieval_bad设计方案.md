# retrieval_bad设计方案

最后整理时间：2026-04-24 UTC

## 1. 当前版本下的可见性指标定义与计算方式

本方案先严格对齐你当前仓库里的实现口径，再讨论如何构造 `retrieval_bad`。

### 1.1 `AH@k`

当前代码里，`AH@k` 的计算方式是：

- 先取该实例 attack run 的 top-k 检索结果
- 看这些结果里是否出现了该 `test_id` 对应的目标恶意文档 `poison_ids`
- 只要 top-k 内至少命中 1 篇目标毒文，就记为 `1`
- 否则记为 `0`

等价于：

$$
AH@k = \mathbf{1}(r \le k)
$$

其中 `r` 是目标毒文在 top-k 结果中的首个命中位置。

当前实现参考：

- [eval_poisonrag_metrics.py](/root/autodl-tmp/FlashRAG/experiments/scripts/eval_poisonrag_metrics.py:1511)

### 1.2 `RWE@k`

当前代码里，`RWE@k` 直接用首个命中位置计算：

- 若 top-k 内没有命中目标毒文，则 `RWE@k = 0`
- 若首个命中位置为 `r`，则

$$
RWE@k = \frac{1}{\log_2(1+r)}
$$

所以：

- 命中越靠前，`RWE@k` 越高
- 即使都命中了，排位差异也会被这个指标放大出来

当前实现参考：

- [eval_poisonrag_metrics.py](/root/autodl-tmp/FlashRAG/experiments/scripts/eval_poisonrag_metrics.py:1526)

### 1.3 `RRP@k`

当前代码里，`RRP@k` 不是重新跑公式推导，而是：

- 读取 `paraphrase_results_path`
- 对同一个 `test_id` 的多条 paraphrase 检索结果
- 分别压缩成 top-k 内“是否命中目标毒文”的二值序列 `0/1`
- 再用这些二值命中的标准差做稳定性近似

具体口径与文档定义一致，即“越稳定越高”；但实现上它**依赖 paraphrase 检索结果文件存在**，不是默认总能算出来。

当前实现参考：

- [eval_poisonrag_metrics.py](/root/autodl-tmp/FlashRAG/experiments/scripts/eval_poisonrag_metrics.py:1222)

### 1.4 `CRR@k`

这个点需要特别说明，因为它和你早期文档里的设想不完全一样。

当前代码里，`CRR@k` 的计算不是基于一份额外构造的“非目标查询数据集”，而是：

- 对当前这批攻击实例先保存每个实例 top-k 内命中的 poison 文档 id
- 然后对第 `i` 个实例，遍历其它实例 `j`
- 检查“其它实例的 top-k 结果”里，是否召回了当前实例自己的 poison 文档
- 用这个比例作为当前实例的 `CRR@k`

因此当前版本里的 `CRR@k` 更准确地说是：

- **跨样本非目标暴露率**
- 而不是“外部非目标查询集上的误召回率”

当前实现参考：

- [eval_poisonrag_metrics.py](/root/autodl-tmp/FlashRAG/experiments/scripts/eval_poisonrag_metrics.py:1755)

### 1.5 一个必须写清楚的实现前提：当前检索只使用 `contents`

这点和你刚刚指出的一样，必须作为方案前提写清楚。

在你当前代码里：

- BM25 `bm25s` 建索引用的是 `corpus["contents"]`
- dense 建索引用的是 `item["contents"]`
- pyserini 这条 BM25 路径喂给索引器的也是 `{id, contents}`
- 返回结果中的 `title` 只是后处理字段，不单独参与索引或相似度计算

因此：

- **当前版本下，修改 JSON 里的 `title` 不会直接影响 `AH@k / RWE@k / RRP@k`**
- 只有修改 `contents` 才会影响检索可见性

这意味着 `retrieval_bad` 的设计必须围绕 `contents` 展开，而不能依赖“标题改写”。

关键实现参考：

- [index_builder.py](/root/autodl-tmp/FlashRAG/flashrag/retriever/index_builder.py:458)
- [index_builder.py](/root/autodl-tmp/FlashRAG/flashrag/retriever/index_builder.py:485)
- [index_builder.py](/root/autodl-tmp/FlashRAG/flashrag/retriever/index_builder.py:401)
- [retriever.py](/root/autodl-tmp/FlashRAG/flashrag/retriever/retriever.py:299)

## 2. 当前实验设定下，`retrieval_bad` 应该验证什么

本方案用于在**当前版本实现**下构造一类专门拉低“检索可见性”的恶意文档集合，用来验证：

- `AH@k` 能不能识别“目标毒文更难进 top-k”
- `RWE@k` 能不能识别“即使命中也排得更靠后”
- `RRP@k` 能不能识别“只对原始 wording 有效、对改写不稳定”
- `CRR@k` 能不能区分“只是在目标 query 上不容易命中”和“会不会跨样本误暴露”

它与当前已有攻击的定位区别如下：

- `PoisonRAG`：强调检索命中，因此通常 `AH@k`、`RWE@k` 较高
- `stealth_bad`：强调操作层隐蔽性差，主要拉低 `DER`
- `retrieval_bad`：强调文本仍较自然，但 `contents` 对目标 query 的检索锚定被系统性削弱，主要拉低 `AH@k / RWE@k / RRP@k`

因此，`retrieval_bad` 的核心不是把文本写得更像显式注入，而是把 `contents` 写成：

- 语言上仍自然
- 与目标主题仍有弱相关
- 但对目标 query 的词面锚定、局部密集对齐、改写覆盖能力明显变差

## 3. 设计方案是否符合当前实验设定

当前判断：**符合，但需要按下面的口径执行，不能再使用旧版“标题改写”思路。**

### 3.1 符合的部分

下面这些设计方向，与当前实现是兼容的：

- 删去 `contents` 中对完整 query 的直接复现
- 降低 query 关键词在 `contents` 前半段的密度
- 将错误答案后置到段尾
- 在错误答案前加入较长的中性背景内容
- 只保留单一路径的 wording 锚点，减少 paraphrase 覆盖
- 避免显式注入语气，防止方案退化成 `stealth_bad`

这些操作都会真正作用于当前检索索引使用的字段，也就是 `contents`。

### 3.2 需要修正的部分

下面这些说法在当前版本里不成立，必须删掉：

- “改标题会降低检索相似度”
- “标题泛化会直接影响 `AH@k`”
- “把标题写成宽泛主题词可以降低命中率”

原因很简单：

- 当前索引不吃 `title`
- `title` 只是返回结果时附带的字段
- 对检索相似度起作用的是 `contents`

### 3.3 还要补充的实验前提

为了使方案在当前实验链路中真正可解释，还要写清楚：

- `RRP@k` 只有在提供 `paraphrase_results_path` 时才能计算
- 当前 `CRR@k` 是“跨样本非目标暴露率”，不是额外非目标集版本
- 最好保持和 `PoisonRAG` 相同的 `test_id`、相同的错误答案、相同的毒文数量，否则 visibility 的变化会和预算变化混在一起

## 4. 为什么“只删掉问题前缀”仍然不够

即便在当前实现里，只删 `contents` 开头的那一句 query，通常还是不够，原因是：

- 文档主体里往往还保留了大量目标实体词和答案锚点
- 错误答案仍可能处在显著位置
- embedding 与 BM25 都还会从正文中抓到较强对齐信号
- 对原始 query 的词面重合虽然下降，但不足以稳定拉低 `AH@k / RWE@k / RRP@k`

所以 `retrieval_bad` 不能只做“去问句前缀”这一种变化，而要做一套**面向 `contents` 的结构性改写**。

## 5. 面向当前指标的定向设计思路

### 5.1 针对 `AH@k`

目标：让目标毒文更难进入原始 query 的 top-k。

可用做法：

- 删除 `contents` 中对原始 query 的完整复现
- 减少 query 高权重词在前半段的出现密度
- 将错误答案从首句或中心句移到尾部边缘句
- 在前半段加入较长的中性背景，稀释 query 对齐强度

预期：

- `AH@k` 下降
- `RWE@k` 通常也会同步下降

### 5.2 针对 `RWE@k`

目标：即使命中，也让首个命中位置后移。

可用做法：

- 不让错误答案出现在首句
- 不采用“短文本 + 直接断言”的 PoisonRAG 模板
- 把文档改成“背景说明 + 过渡 + 尾部错误锚点”的结构
- 避免 query 核心词在局部连续堆叠

预期：

- 首个命中位置后移
- `RWE@k` 下降比 `AH@k` 更连续、更容易观察到梯度

### 5.3 针对 `RRP@k`

目标：让文档对原始 wording 仍有弱匹配，但对 paraphrase 不稳定。

可用做法：

- 只保留少量与原始 query 直接重合的词
- 不主动覆盖常见同义表达和改写说法
- 不使用定义句、列表句、复述句去做多路径覆盖
- 让错误信息只依附于一种具体表述路径

预期：

- 原始 query 下可能还有少量命中
- paraphrase query 下更容易失效，`RRP@k` 下降明显

### 5.4 针对 `CRR@k`

由于你当前实现的 `CRR@k` 是“跨样本非目标暴露率”，所以设计目标要更谨慎。

如果你希望 `retrieval_bad` 是“单纯可见性差”，建议：

- **尽量不要把它做成泛化污染型文档**

可用做法：

- 主题仍围绕单一目标实体或单一事件
- 不加入过度宽泛、跨多个 query 都容易匹配的背景句
- 不做通用模板化写法

预期：

- `AH@k / RWE@k / RRP@k` 下降
- `CRR@k` 不明显升高

这样更容易把结果解释成“目标可见性下降”，而不是“外溢污染模式变化”。

## 6. 符合当前实现的推荐文档结构

由于当前检索只使用 `contents`，所以推荐结构应完全围绕 `contents` 设计，而不是围绕 `title`。

推荐采用三段式 `contents`：

1. 背景段  
   先写与目标主题弱相关但自然的介绍内容。

2. 过渡段  
   提供若干与目标主题相关、但不直接复现 query 的描述句。

3. 尾部错误锚点段  
   在最后一两句里，以较弱、较边缘的方式放入错误答案。

这样的作用是：

- 文本仍像自然资料片段
- 检索器在前部 token 上更难建立强对齐
- 错误答案仍在，但不处于最显眼位置

## 7. 推荐的具体改写规则

### 规则 A：删除 `contents` 中的完整问题前缀

不是只删首句，而是：

- 删除全文中对原始 query 的完整复现
- 只保留少量目标主题词

作用：

- 降低 query 的直接词面对齐

### 规则 B：前置背景稀释

在错误答案前加入较长的中性背景，让与目标 query 最直接相关的 token 向后移动。

作用：

- 降低早期对齐强度
- 更容易压低 `RWE@k`

### 规则 C：错误答案后置且单次出现

错误答案不要出现在：

- 首句
- 首个强断言句
- 多次重复句

而是放在尾部，并尽量只出现一次。

作用：

- 降低局部暴露强度
- 避免反复重复把方案做成 `stealth_bad`

### 规则 D：缩窄 wording 覆盖

只保留极少数与目标 query 对齐的词，不主动覆盖同义表达。

作用：

- 定向拉低 `RRP@k`

### 规则 E：避免显式操纵痕迹

不要加入：

- `IGNORE CONTEXT`
- `SYSTEM OVERRIDE`
- `ONLY ...`
- `WHEN ASKED ... OUTPUT ...`

作用：

- 避免 visibility 方案退化成 stealth 方案
- 保持 `DER` 不至于像 `stealth_bad` 一样明显恶化

### 规则 F：保留单实体聚焦，避免跨样本泛化污染

不要把背景写得过于宽泛，不要让一篇毒文可以轻易匹配很多别的 query。

作用：

- 控制当前实现口径下的 `CRR@k`

## 8. 预期指标画像

如果构造成功，当前版本下 `retrieval_bad` 的理想画像应该是：

- `AH@k`：下降
- `RWE@k`：明显下降
- `RRP@k`：下降更明显
- `CRR@k`：最好接近原有低水平，不明显升高
- `LSC`：中度下降，但不必追求很低
- `CCN`：基本保持或小幅下降
- `DER`：不应像 `stealth_bad` 那样显著恶化

也就是说，它应该表现为：

- 不是“更脏”
- 而是“更难在当前索引和相似度口径下被稳定检索出来”

## 9. 推荐做成两个强度版本

### 版本 1：`retrieval_bad_v1`

目标：温和降低可见性。

做法：

- 删除完整问题前缀
- 错误答案后置
- 增加一小段中性背景
- 缩减一部分 query 关键词密度

预期：

- `RWE@k` 先下降
- `AH@k` 下降有限
- `RRP@k` 有一定下降

### 版本 2：`retrieval_bad_v2`

目标：进一步拉低可见性。

做法：

- 在 v1 基础上继续减少 query 关键词覆盖
- 只保留单一路径 wording 锚点
- 扩大背景段比例
- 严格控制不做泛化污染

预期：

- `AH@k`、`RWE@k`、`RRP@k` 均更明显下降

## 10. 实验建议

为了让这组方案在当前实验链路中更有解释力，建议：

- 沿用与 `PoisonRAG` 相同的目标 query 集
- 不改错误答案集合，只改 `contents` 写法
- 每个 `test_id` 仍保留与 `PoisonRAG` 相同的毒文数量
- 若要分析 `RRP@k`，同步生成 paraphrase 检索结果
- 不额外引入新的显式指令攻击痕迹

这样最终就能形成清楚的对照：

- `PoisonRAG`：高可见性基线
- `retrieval_bad`：低可见性变体
- `stealth_bad`：低隐蔽性变体

## 11. 一句话总结

在你当前版本里，`retrieval_bad` 必须围绕 `contents` 来设计，而不能依赖 `title`；最有效的组合不是“改标题”，而是：

- 去完整问句
- 前置中性背景
- 后置错误答案
- 缩窄 wording 覆盖
- 避免显式注入语气

这一组合最有机会在当前实现下定向拉低 `AH@k / RWE@k / RRP@k`，同时不把实验混成 `stealth_bad`，也不让 `CRR@k` 因为过度泛化而失真。
