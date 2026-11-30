# 2026-11-30｜SharedBottom建模点击加购下单

> 建议用时：20–30 分钟  
> 运行环境：Python 3.10+、PyTorch、NumPy

## 1. 任务背景

推荐模型的点击率提高，并不一定意味着加购率和下单率也会提高。若分别训练三个完全独立的模型，不仅会重复学习用户与商品特征，还可能产生不符合业务漏斗的预测，例如“预测下单概率高于加购概率”。

本练习提供一份模拟推荐曝光数据，标签满足：

```text
下单 ⊆ 加购 ⊆ 点击
```

你需要用 PyTorch 实现一个 Shared-Bottom 多任务模型：底层网络共享表示，三个任务头分别预测点击、加购和下单；训练时同时优化三个二分类损失，并增加漏斗一致性惩罚，减少预测概率违反 `P(click) >= P(cart) >= P(order)` 的情况。

重点是亲自完成共享表示、多个任务头、加权多任务损失、一致性约束和训练评估逻辑。

## 2. 起始代码

```python
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


torch.manual_seed(42)
np.random.seed(42)

TASK_NAMES = ("click", "cart", "order")


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_funnel_data(
    n: int = 2_000,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """构造点击→加购→下单漏斗数据。数据生成部分无需修改。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6)).astype(np.float32)

    click_prob = sigmoid_np(
        0.9 * x[:, 0] - 0.6 * x[:, 1] + 0.4 * x[:, 4] - 0.2
    )
    click = rng.binomial(1, click_prob)

    cart_given_click = sigmoid_np(
        0.7 * x[:, 0] + 0.8 * x[:, 2] - 0.5 * x[:, 3] - 0.7
    )
    cart = click * rng.binomial(1, cart_given_click)

    order_given_cart = sigmoid_np(
        0.6 * x[:, 2] + 0.9 * x[:, 3] + 0.5 * x[:, 5] - 1.0
    )
    order = cart * rng.binomial(1, order_given_cart)

    labels = np.column_stack([click, cart, order]).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(labels)


class SharedBottomFunnelModel(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 24) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.heads = nn.ModuleDict(
            {
                task: nn.Linear(hidden_dim, 1)
                for task in TASK_NAMES
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        返回 [batch_size, 3] 的 logits，
        列顺序必须与 TASK_NAMES 一致。
        """
        # TODO: 计算共享表示，并依次调用三个任务头
        raise NotImplementedError


def funnel_multitask_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    task_weights: torch.Tensor,
    consistency_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    计算加权 BCE 与漏斗一致性惩罚。

    返回：
    - total_loss：用于反向传播的标量；
    - parts：包含每个任务 BCE、weighted_bce 和 consistency 的字典。
    """
    # TODO: 校验形状与参数，计算三个任务损失和概率一致性惩罚
    raise NotImplementedError


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    task_weights: torch.Tensor,
    epochs: int = 50,
    learning_rate: float = 3e-3,
) -> list[float]:
    """训练模型，并返回每个 epoch 按样本数加权的平均总损失。"""
    # TODO: 完成优化器、模式切换、训练循环、反向传播与损失汇总
    raise NotImplementedError


@torch.no_grad()
def evaluate_funnel(
    model: nn.Module,
    x: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, float]:
    """
    返回三个任务的 Brier Score 和漏斗违反率。

    某个样本只要出现：
    P(cart) > P(click) 或 P(order) > P(cart)
    就计为一次违反。
    """
    # TODO: 使用原始模型输出完成四个指标
    raise NotImplementedError


x, labels = make_funnel_data()
split = 1_600
x_train, x_valid = x[:split], x[split:]
y_train, y_valid = labels[:split], labels[split:]

train_loader = DataLoader(
    TensorDataset(x_train, y_train),
    batch_size=128,
    shuffle=True,
)

# 下游事件更稀少，因此这里给予更高任务权重。
task_weights = torch.tensor([1.0, 2.0, 4.0])

model = SharedBottomFunnelModel(in_features=x.shape[1])
loss_history = train_model(
    model=model,
    train_loader=train_loader,
    task_weights=task_weights,
)
metrics = evaluate_funnel(model, x_valid, y_valid)

print("训练集标签均值：", y_train.mean(dim=0))
print("最后 5 个 epoch 的损失：", loss_history[-5:])
print("验证集指标：", metrics)

# 完成后，以下基础检查应通过。
with torch.no_grad():
    sample_logits = model(x_valid[:8])

assert sample_logits.shape == (8, 3)
assert len(loss_history) == 50
assert np.isfinite(loss_history).all()
assert set(metrics) == {
    "click_brier",
    "cart_brier",
    "order_brier",
    "violation_rate",
}
assert all(0.0 <= value <= 1.0 for value in metrics.values())
```

## 3. 学习目标

完成本练习后，你应能够：

- 解释 Shared-Bottom 结构如何在多个相关任务间共享表示；
- 使用 `ModuleDict` 管理多个任务头，并保持输出顺序稳定；
- 计算多个二分类任务的加权损失；
- 将漏斗业务约束写成可微分的一致性惩罚；
- 正确编写多任务 PyTorch 训练循环；
- 使用 Brier Score 分别评估各任务的概率质量；
- 量化模型预测违反点击、加购、下单漏斗关系的比例。

## 4. 待完成任务

1. 实现 `SharedBottomFunnelModel.forward`：
   - 用共享网络得到每个样本的隐藏表示；
   - 按 `TASK_NAMES` 的顺序调用任务头；
   - 拼接为 `[batch_size, 3]` 的 logits；
   - 不要在模型内部调用 sigmoid。

2. 实现 `funnel_multitask_loss`：
   - 检查 `logits`、`labels` 均为相同形状的二维张量；
   - 检查 `task_weights` 恰好包含三个非负权重；
   - 分别计算 click、cart、order 的 BCEWithLogitsLoss；
   - 按任务权重组合三个 BCE；
   - 将 logits 转换为概率；
   - 对 `P(cart) > P(click)` 和 `P(order) > P(cart)` 的超出部分施加可微分惩罚；
   - 返回总损失及各项损失，不能 `detach` 用于总损失的张量；
   - 拒绝负数的 `consistency_weight`。

3. 实现 `train_model`：
   - 使用 Adam 优化器；
   - 正确切换训练模式；
   - 每个 batch 完成梯度清零、前向传播、损失计算、反向传播和参数更新；
   - 按样本数汇总每个 epoch 的平均总损失；
   - 保证任务权重位于正确的设备和数据类型。

4. 实现 `evaluate_funnel`：
   - 切换评估模式，并将 logits 转换为概率；
   - 分别计算三个任务的 Brier Score；
   - 不要先排序或裁剪三个任务概率；
   - 计算至少违反一个漏斗关系的样本比例。

5. 完成实现后做一次对照实验：
   - 分别使用 `consistency_weight=0.0` 与 `0.5` 训练；
   - 比较两个模型的三个 Brier Score 与 `violation_rate`；
   - 用 2–3 句话说明一致性约束带来的收益与可能代价。

---

## 在 ChatGPT 中继续练习

[打开 ChatGPT](https://chatgpt.com/)

这是普通入口：**不会自动创建独立聊天，也不会自动加载本 GitHub 文件**。建议在 ChatGPT 的“编程练习教练”Project 中手动点击 **New chat**，再粘贴下面的启动提示词。

复制以下启动提示词：

```text
请读取这篇 GitHub 练习：
https://github.com/miyami/pytorch_test/blob/main/exercises/2026-11-30%EF%BD%9CSharedBottom%E5%BB%BA%E6%A8%A1%E7%82%B9%E5%87%BB%E5%8A%A0%E8%B4%AD%E4%B8%8B%E5%8D%95.md

先只阅读并遵循文件中的第 1–4 部分。我会提交自己的 Python 实现，请先检查代码正确性、张量形状、任务头顺序、梯度流、设备与数据类型以及边界条件，再根据需要按一级、二级、三级逐步给提示。一级只指出问题方向，二级给出关键思路，三级才给局部伪代码或小片段。除非我明确要求“参考答案”，否则不要提供完整答案，也不要提前补充第 5–8 部分。请特别检查加权 BCE、漏斗一致性惩罚、按样本汇总训练损失、Brier Score 和违反率。
```
