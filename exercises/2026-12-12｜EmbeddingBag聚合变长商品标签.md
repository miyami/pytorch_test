# 2026-12-12｜EmbeddingBag聚合变长商品标签

> 预计用时：20–30 分钟  
> 技术栈：Python、PyTorch  
> 完整练习规划为第 1–8 部分；本次仅发布第 1–4 部分。

## 1. 任务背景

推荐模型中的商品常带有数量不等的离散标签，例如“低糖”“早餐”“进口”“冷藏”。这些标签是无序集合，不需要像行为序列那样保留位置，也不一定要先 Padding 成相同长度。

`nn.EmbeddingBag` 可以直接接收：

- 所有商品标签 ID 拼接成的一维张量；
- 每个商品在拼接张量中的起始位置 offsets；

然后在每个 bag 内做 `sum` 或 `mean` 聚合。它避免了显式 Padding 和 Mask，但 offsets 的边界、空标签商品以及聚合方式很容易写错。

你需要把变长商品标签打平，构造 `include_last_offset=True` 所需的 offsets，实现一个手工均值聚合作为校验，并将 `EmbeddingBag` 与连续特征拼接完成二分类训练。

## 2. 起始代码

```python
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


torch.manual_seed(2026)

# 每个内部列表属于一个商品；第 3 个商品没有标签。
ITEM_TAG_IDS = [
    [1, 3, 6],
    [2],
    [],
    [1, 4],
    [3, 5, 7, 8],
    [2, 6],
    [4],
    [1, 5, 8],
]

# 连续特征依次为：折扣率、近 7 天销量归一化值。
DENSE_FEATURES = torch.tensor(
    [
        [0.20, 0.75],
        [0.00, 0.30],
        [0.15, 0.10],
        [0.35, 0.65],
        [0.10, 0.85],
        [0.25, 0.55],
        [0.05, 0.20],
        [0.30, 0.90],
    ],
    dtype=torch.float32,
)

LABELS = torch.tensor(
    [1, 0, 0, 1, 1, 0, 0, 1],
    dtype=torch.float32,
)

NUM_TAGS = 9  # 合法标签 ID 为 [0, NUM_TAGS)，本数据实际使用 1–8。


def pack_embedding_bags(
    bags: list[list[int]],
    num_embeddings: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    返回：
    - flat_ids：拼接后的所有标签 ID，形状 [total_tags]
    - offsets：每个 bag 的边界，形状 [batch_size + 1]

    offsets 适配 include_last_offset=True。
    空 bag 会产生相邻且相等的 offset。
    """
    # TODO: 校验 bag、标签 ID 与 num_embeddings
    # TODO: 构造 flat_ids 和包含最后边界的 offsets
    raise NotImplementedError


def manual_bag_mean(
    flat_ids: torch.Tensor,
    offsets: torch.Tensor,
    embedding_weight: torch.Tensor,
) -> torch.Tensor:
    """
    手工实现每个 bag 的 Embedding 均值。

    返回形状 [batch_size, embedding_dim]。
    空 bag 必须返回全 0 向量。
    """
    # TODO: 校验 dtype、维度、设备、offset 单调性和末尾边界
    # TODO: 聚合每个 bag，并正确处理空 bag
    # TODO: 保持梯度可以回传到 embedding_weight
    raise NotImplementedError


class TagCTRModel(nn.Module):
    def __init__(
        self,
        num_tags: int,
        embedding_dim: int,
        dense_dim: int,
    ) -> None:
        super().__init__()

        self.tag_embedding = nn.EmbeddingBag(
            num_embeddings=num_tags,
            embedding_dim=embedding_dim,
            mode="mean",
            include_last_offset=True,
        )
        self.predictor = nn.Sequential(
            nn.Linear(embedding_dim + dense_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(
        self,
        flat_ids: torch.Tensor,
        offsets: torch.Tensor,
        dense_features: torch.Tensor,
    ) -> torch.Tensor:
        """返回每个商品的点击 logit，形状 [batch_size]。"""
        # TODO: 校验输入 batch、dtype 和 device
        # TODO: 聚合标签 Embedding，与连续特征拼接并预测
        raise NotImplementedError


def check_manual_equivalence(
    model: TagCTRModel,
    flat_ids: torch.Tensor,
    offsets: torch.Tensor,
) -> float:
    """
    比较 EmbeddingBag 与 manual_bag_mean 的最大绝对误差。
    该函数只做数值检查，不修改模型。
    """
    # TODO: 使用同一份 embedding 权重计算两种聚合结果
    # TODO: 返回普通 Python float
    raise NotImplementedError


def train_model(
    model: TagCTRModel,
    flat_ids: torch.Tensor,
    offsets: torch.Tensor,
    dense_features: torch.Tensor,
    labels: torch.Tensor,
    steps: int = 200,
    learning_rate: float = 0.03,
) -> list[float]:
    """完成二分类训练并返回每一步损失。"""
    # TODO: 创建优化器、切换训练模式
    # TODO: 完成前向、BCEWithLogits、反向传播与更新
    # TODO: 记录普通 Python float
    raise NotImplementedError


@torch.no_grad()
def predict_probability(
    model: TagCTRModel,
    flat_ids: torch.Tensor,
    offsets: torch.Tensor,
    dense_features: torch.Tensor,
) -> torch.Tensor:
    """返回形状 [batch_size] 的点击概率。"""
    # TODO: 切换评估模式并把 logit 转为概率
    raise NotImplementedError


flat_ids, offsets = pack_embedding_bags(
    bags=ITEM_TAG_IDS,
    num_embeddings=NUM_TAGS,
)

model = TagCTRModel(
    num_tags=NUM_TAGS,
    embedding_dim=4,
    dense_dim=DENSE_FEATURES.shape[1],
)

initial_equivalence_error = check_manual_equivalence(
    model=model,
    flat_ids=flat_ids,
    offsets=offsets,
)

loss_history = train_model(
    model=model,
    flat_ids=flat_ids,
    offsets=offsets,
    dense_features=DENSE_FEATURES,
    labels=LABELS,
)

probability = predict_probability(
    model=model,
    flat_ids=flat_ids,
    offsets=offsets,
    dense_features=DENSE_FEATURES,
)

with torch.no_grad():
    bag_embedding = model.tag_embedding(flat_ids, offsets)

print("flat_ids：", flat_ids)
print("offsets：", offsets)
print("手工聚合最大误差：", initial_equivalence_error)
print("最后 5 步损失：", loss_history[-5:])
print("点击概率：", probability)
print("空标签商品 Embedding：", bag_embedding[2])

# 完成后，以下基础检查应通过。
assert flat_ids.dtype == torch.long
assert offsets.dtype == torch.long
assert flat_ids.ndim == 1
assert offsets.shape == (len(ITEM_TAG_IDS) + 1,)
assert offsets[0].item() == 0
assert offsets[-1].item() == len(flat_ids)
assert torch.all(offsets[1:] >= offsets[:-1])
assert offsets[2].item() == offsets[3].item()

assert initial_equivalence_error < 1e-6
assert len(loss_history) == 200
assert np.isfinite(loss_history).all()

assert probability.shape == LABELS.shape
assert torch.isfinite(probability).all()
assert torch.all((probability >= 0.0) & (probability <= 1.0))

assert bag_embedding.shape == (len(ITEM_TAG_IDS), 4)
assert torch.allclose(
    bag_embedding[2],
    torch.zeros(4),
    atol=1e-7,
)
```

## 3. 学习目标

完成本练习后，你应能够：

- 判断无序类别集合与有序行为序列的不同建模需求；
- 把变长 ID 列表转换为扁平 ID 与 offsets；
- 理解 `include_last_offset=True` 时 offsets 的长度和语义；
- 正确表示连续空 bag；
- 手工实现与 `EmbeddingBag(mode="mean")` 一致的聚合；
- 保持手工聚合对 Embedding 权重可微；
- 将离散标签表示与连续特征拼接；
- 使用 `BCEWithLogitsLoss` 完成二分类训练。

## 4. 待完成任务

1. 实现 `pack_embedding_bags`：
   - `num_embeddings` 必须是正整数；
   - 每个 bag 必须是整数 ID 列表；
   - 标签 ID 必须位于合法范围；
   - 保留输入 bag 顺序和 bag 内顺序；
   - 返回一维 `torch.long` 张量；
   - offsets 首元素为 0、末元素等于标签总数；
   - 空 bag 必须保留为两个相邻的相同边界。

2. 实现 `manual_bag_mean`：
   - 检查 `flat_ids`、`offsets` 与权重处于同一设备；
   - offsets 必须一维、非递减，并覆盖完整 `flat_ids`；
   - 为每个 ID 找到所属 bag；
   - 对同一 bag 的 Embedding 求和并除以非零标签数；
   - 空 bag 返回全 0；
   - 不得把 Embedding 转为 NumPy，也不得切断梯度。

3. 实现 `TagCTRModel.forward`：
   - 标签 ID 与 offsets 使用 `long` 类型；
   - 连续特征为二维浮点张量；
   - offsets 描述的 bag 数必须等于连续特征 batch 大小；
   - 聚合标签 Embedding；
   - 与连续特征沿最后一维拼接；
   - 返回一维 logit。

4. 实现 `check_manual_equivalence`：
   - 使用模型当前的同一份 Embedding 权重；
   - 比较手工聚合和 `EmbeddingBag` 的完整输出；
   - 返回最大绝对误差；
   - 检查过程不能更新参数或累积梯度。

5. 实现 `train_model` 与 `predict_probability`：
   - 检查标签与 batch 大小一致；
   - 训练使用 Adam 与二元交叉熵 logit 版本；
   - 每步完成梯度清零、前向、损失、反向传播和更新；
   - 不得在损失前对 logit 做 `detach`；
   - 预测阶段使用 `eval`、`no_grad` 和 sigmoid。

6. 运行并解释结果：
   - 画出 `flat_ids` 中各段与 offsets 的对应关系；
   - 检查第 3 个空 bag 的两个边界为何相同；
   - 说明空标签商品为何仍可依靠连续特征得到非零 logit；
   - 用 2–3 句话比较 EmbeddingBag 与 Padding + Mask 的适用场景。

---

## 在 ChatGPT 中继续练习

[打开 ChatGPT](https://chatgpt.com/)

这是普通入口：**不会自动创建独立聊天，也不会自动加载本 GitHub 文件**。建议在 ChatGPT 的“编程练习教练”Project 中手动点击 **New chat**，再粘贴下面的启动提示词。

复制以下启动提示词：

```text
请读取这篇 GitHub 练习：
https://github.com/miyami/pytorch_test/blob/main/exercises/2026-12-12%EF%BD%9CEmbeddingBag%E8%81%9A%E5%90%88%E5%8F%98%E9%95%BF%E5%95%86%E5%93%81%E6%A0%87%E7%AD%BE.md

先只阅读并遵循文件中的第 1–4 部分。我会提交自己的 Python 实现，请先检查代码正确性、flat_ids、offsets 长度、include_last_offset 语义、空 bag 边界、标签 ID 范围、张量 dtype/device、手工 mean 聚合、空 bag 除零处理、梯度流、EmbeddingBag 输出、连续特征拼接、logit 形状和训练步骤，再根据需要按一级、二级、三级逐步给提示。一级只指出问题方向，二级给出关键步骤或维度关系，三级才给局部伪代码或小片段。除非我明确要求“参考答案”，否则不要提供完整答案，也不要提前补充第 5–8 部分。请特别检查 offsets 是否错误地只包含起点却仍使用 include_last_offset=True，以及空标签商品是否被误删。
```
