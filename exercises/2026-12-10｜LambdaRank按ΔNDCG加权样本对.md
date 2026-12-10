# 2026-12-10｜LambdaRank按ΔNDCG加权样本对

> 预计用时：20–30 分钟  
> 技术栈：Python、PyTorch、Learning to Rank  
> 完整练习规划为第 1–8 部分；本次仅发布第 1–4 部分。

## 1. 任务背景

精排模型通常需要在同一个查询或推荐请求内部比较候选商品。普通回归损失只关心每个商品分数是否接近标签，却没有直接表达“高相关商品应排在低相关商品前面”。

Pairwise 排序会从同一请求中构造偏好样本对：若商品 A 的相关性高于商品 B，就希望 A 的预测分数更高。但不同样本对的重要性并不相同——交换榜首附近的高相关商品，通常比交换列表尾部商品更影响 NDCG。

LambdaRank 的核心思想之一，是用当前排序下交换两个商品造成的 `ΔNDCG`，为成对排序损失加权。你需要实现：

- 按查询分组构造有效偏好对；
- 根据当前预测名次计算每对商品的 `ΔNDCG@K`；
- 实现加权 Pairwise Logistic Loss；
- 训练一个小型 PyTorch 排序器；
- 用按查询平均的 NDCG@K 检查训练结果。

## 2. 起始代码

```python
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


torch.manual_seed(2026)

# 每行是一条“查询-商品”候选。
# 特征依次为：文本匹配、用户偏好、商品质量、价格匹配。
features = torch.tensor(
    [
        [0.95, 0.70, 0.55, 0.80],
        [0.80, 0.35, 0.90, 0.60],
        [0.72, 0.82, 0.45, 0.75],
        [0.45, 0.55, 0.85, 0.30],
        [0.20, 0.65, 0.40, 0.50],
        [0.35, 0.90, 0.65, 0.85],
        [0.88, 0.45, 0.70, 0.55],
        [0.62, 0.75, 0.50, 0.80],
        [0.55, 0.20, 0.95, 0.35],
        [0.25, 0.60, 0.35, 0.65],
        [0.78, 0.88, 0.60, 0.70],
        [0.92, 0.30, 0.75, 0.40],
        [0.58, 0.72, 0.82, 0.90],
        [0.40, 0.50, 0.55, 0.45],
        [0.18, 0.80, 0.30, 0.75],
    ],
    dtype=torch.float32,
)

# 三级及以上表示强相关；同一查询中允许出现相同等级。
relevance = torch.tensor(
    [
        3, 2, 2, 1, 0,
        2, 3, 2, 1, 0,
        3, 2, 3, 1, 0,
    ],
    dtype=torch.float32,
)

query_ids = torch.tensor(
    [
        101, 101, 101, 101, 101,
        202, 202, 202, 202, 202,
        303, 303, 303, 303, 303,
    ],
    dtype=torch.long,
)


class LinearRanker(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.scorer = nn.Linear(feature_dim, 1)

    def forward(self, batch_features: torch.Tensor) -> torch.Tensor:
        """输入 [N, F]，返回每个候选的分数 [N]。"""
        # TODO: 校验形状并计算分数
        raise NotImplementedError


def dcg_at_k(
    ranked_relevance: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """输入已按预测顺序排列的相关性，计算 DCG@K。"""
    # TODO: 校验输入与 k
    # TODO: 计算 gain、position discount 和截断后的 DCG
    raise NotImplementedError


def ndcg_at_k(
    scores: torch.Tensor,
    relevance: torch.Tensor,
    k: int,
) -> float:
    """计算单个查询的 NDCG@K，返回普通 Python float。"""
    # TODO: 按 scores 排序得到 DCG
    # TODO: 按 relevance 理想排序得到 IDCG
    # TODO: 明确处理 IDCG 为 0 的情况
    raise NotImplementedError


def delta_ndcg_matrix(
    scores: torch.Tensor,
    relevance: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """
    返回 [N, N] 的交换权重矩阵。

    weight[i, j] 表示在当前预测排序中交换候选 i、j 后，
    NDCG@K 的绝对变化量。对角线应为 0，矩阵应对称。
    该权重不参与梯度计算。
    """
    # TODO: 校验同一查询内的 scores 与 relevance
    # TODO: 根据当前 scores 得到每个候选的预测名次
    # TODO: 计算每个位置的 gain 与 discount
    # TODO: 用交换前后的 DCG 差构造 ΔNDCG 矩阵
    raise NotImplementedError


def lambda_rank_loss(
    scores: torch.Tensor,
    relevance: torch.Tensor,
    query_ids: torch.Tensor,
    k: int,
    sigma: float = 1.0,
) -> torch.Tensor:
    """
    对每个查询内部 relevance_i > relevance_j 的样本对，
    计算由 ΔNDCG@K 加权的 Pairwise Logistic Loss。
    """
    # TODO: 校验形状、k、sigma 和每个查询的候选数量
    # TODO: 按 query_id 分组，禁止跨查询构造样本对
    # TODO: 构造严格偏好 Mask，跳过相同相关性标签
    # TODO: 计算分数差、pairwise loss 与 ΔNDCG 权重
    # TODO: 聚合所有查询并处理没有有效样本对的边界情况
    raise NotImplementedError


@torch.no_grad()
def mean_ndcg_at_k(
    model: nn.Module,
    features: torch.Tensor,
    relevance: torch.Tensor,
    query_ids: torch.Tensor,
    k: int,
) -> float:
    """计算所有查询 NDCG@K 的算术平均值。"""
    # TODO: 切换评估模式
    # TODO: 按查询切片并计算 NDCG，返回普通 Python float
    raise NotImplementedError


def train_ranker(
    model: nn.Module,
    features: torch.Tensor,
    relevance: torch.Tensor,
    query_ids: torch.Tensor,
    k: int,
    steps: int = 200,
    learning_rate: float = 0.03,
) -> list[float]:
    """使用 LambdaRank 风格损失训练并返回每一步损失。"""
    # TODO: 创建优化器并切换训练模式
    # TODO: 完成清零梯度、前向、损失、反向传播和参数更新
    # TODO: 每步记录普通 Python float
    raise NotImplementedError


model = LinearRanker(feature_dim=features.shape[1])

initial_ndcg = mean_ndcg_at_k(
    model=model,
    features=features,
    relevance=relevance,
    query_ids=query_ids,
    k=3,
)

loss_history = train_ranker(
    model=model,
    features=features,
    relevance=relevance,
    query_ids=query_ids,
    k=3,
)

final_ndcg = mean_ndcg_at_k(
    model=model,
    features=features,
    relevance=relevance,
    query_ids=query_ids,
    k=3,
)

with torch.no_grad():
    final_scores = model(features)
    first_query_mask = query_ids == 101
    first_query_weights = delta_ndcg_matrix(
        scores=final_scores[first_query_mask],
        relevance=relevance[first_query_mask],
        k=3,
    )

print("初始 Mean NDCG@3：", initial_ndcg)
print("最终 Mean NDCG@3：", final_ndcg)
print("最后 5 步损失：", loss_history[-5:])
print("查询 101 的 ΔNDCG 权重矩阵：")
print(first_query_weights)

# 完成后，以下基础检查应通过。
assert final_scores.shape == (15,)
assert len(loss_history) == 200
assert np.isfinite(loss_history).all()
assert 0.0 <= initial_ndcg <= 1.0
assert 0.0 <= final_ndcg <= 1.0

assert first_query_weights.shape == (5, 5)
assert torch.isfinite(first_query_weights).all()
assert torch.all(first_query_weights >= 0)
assert torch.allclose(
    first_query_weights,
    first_query_weights.T,
    atol=1e-7,
)
assert torch.allclose(
    first_query_weights.diag(),
    torch.zeros(5),
    atol=1e-7,
)
```

## 3. 学习目标

完成本练习后，你应能够：

- 区分 Pointwise、Pairwise 排序学习的优化对象；
- 只在同一查询内部构造偏好样本对；
- 正确跳过相关性标签相同的候选对；
- 计算分级相关性下的 DCG 与 NDCG@K；
- 根据当前预测名次构造候选交换的 `ΔNDCG@K`；
- 理解榜首附近、高增益差商品对为何通常具有更高权重；
- 保持排序分数参与梯度，而名次与交换权重不参与梯度；
- 实现加权 Pairwise Logistic Loss 和完整 PyTorch 训练步骤。

## 4. 待完成任务

1. 实现 `LinearRanker.forward`：
   - 输入必须是二维浮点张量；
   - 特征维度必须与线性层一致；
   - 返回形状为 `[N]`，不能保留多余的末尾维度。

2. 实现 `dcg_at_k` 与 `ndcg_at_k`：
   - 使用分级相关性 gain；
   - 排名位置从 1 开始计算折损；
   - 正确截断到 `K`；
   - IDCG 为 0 时给出确定、有限的返回值；
   - 排序操作不应破坏原始张量。

3. 实现 `delta_ndcg_matrix`：
   - 用当前预测分数确定每个候选的位置；
   - `K` 之外的位置折损应按截断规则处理；
   - 用交换两个候选前后的 DCG 差除以 IDCG；
   - 输出应对称、非负、对角线为 0；
   - 使用分离梯度的分数计算名次和权重；
   - 不得逐对复制完整列表再重新计算 NDCG。

4. 实现 `lambda_rank_loss`：
   - 检查三个输入长度一致；
   - 每个查询独立构造 `relevance_i > relevance_j` 的有向偏好对；
   - 不得跨查询配对；
   - 相同标签之间不产生训练损失；
   - 将分数差映射为数值稳定的 Pairwise Logistic Loss；
   - 使用对应的 `ΔNDCG` 权重；
   - 设计合理的归一化方式，避免查询候选数直接决定损失尺度。

5. 实现 `mean_ndcg_at_k` 与 `train_ranker`：
   - 评估时使用 `eval` 与 `torch.no_grad`；
   - 对每个唯一查询分别计算 NDCG 后取平均；
   - 训练时完成优化器、前向、反向传播和更新；
   - 不得在计算分数差之前 `detach` 模型输出；
   - 记录有限的普通 Python 浮点损失。

6. 运行并解释结果：
   - 比较训练前后的 Mean NDCG@3；
   - 检查查询 101 的权重矩阵是否满足结构要求；
   - 找出一个权重较大的样本对，说明它为何影响 NDCG；
   - 用 2–3 句话解释为什么 LambdaRank 仍需按查询分组，而不能把整个 batch 当成一个列表。

---

## 在 ChatGPT 中继续练习

[打开 ChatGPT](https://chatgpt.com/)

这是普通入口：**不会自动创建独立聊天，也不会自动加载本 GitHub 文件**。建议在 ChatGPT 的“编程练习教练”Project 中手动点击 **New chat**，再粘贴下面的启动提示词。

复制以下启动提示词：

```text
请读取这篇 GitHub 练习：
https://github.com/miyami/pytorch_test/blob/main/exercises/2026-12-10%EF%BD%9CLambdaRank%E6%8C%89%CE%94NDCG%E5%8A%A0%E6%9D%83%E6%A0%B7%E6%9C%AC%E5%AF%B9.md

先只阅读并遵循文件中的第 1–4 部分。我会提交自己的 Python 实现，请先检查代码正确性、张量形状、查询分组、偏好对方向、同标签过滤、DCG gain、位置 discount、Top-K 截断、IDCG 为零、预测名次映射、ΔNDCG 矩阵对称性、梯度分离、Pairwise Logistic Loss、损失归一化和训练梯度流，再根据需要按一级、二级、三级逐步给提示。一级只指出问题方向，二级给出关键步骤或维度关系，三级才给局部伪代码或小片段。除非我明确要求“参考答案”，否则不要提供完整答案，也不要提前补充第 5–8 部分。请特别检查是否错误地跨查询构造样本对，以及是否让排序名次或 ΔNDCG 权重进入了梯度计算。
```
