# 2026-12-21｜FocalLoss聚焦难点击样本

## 1. 任务背景

点击预测数据通常极度不平衡，大量容易分类的未点击样本会主导普通二元交叉熵。Focal Loss 在交叉熵外增加难度调制因子，使模型减少对“已经分得很准”的样本投入，把更多梯度留给难样本。

本练习使用二分类 logits，并约定 `alpha` 是正样本权重：

[
p=sigma(z)
]

[
p_t = ycdot p + (1-y)cdot(1-p)
]

[
alpha_t = ycdotalpha + (1-y)cdot(1-alpha)
]

[
FL = alpha_t(1-p_t)^gamma
cdot BCEWithLogits(z,y)
]

你需要实现数值稳定的二分类 Focal Loss、一个最小点击模型的前向过程、单步训练，以及逐样本难度诊断。不能先对 logits 做 sigmoid 再传给 `binary_cross_entropy_with_logits`。

预计完成时间：20–30 分钟。

## 2. 起始代码

```python
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


FEATURES = torch.tensor(
    [
        [0.1, 0.0, 0.2],
        [0.3, 0.0, 0.1],
        [0.7, 1.0, 0.5],
        [0.2, 0.0, 0.4],
        [0.9, 1.0, 0.8],
        [0.4, 0.0, 0.3],
        [0.6, 0.0, 0.7],
        [0.8, 1.0, 0.6],
        [0.1, 0.0, 0.9],
        [0.5, 0.0, 0.2],
        [0.9, 0.0, 0.4],
        [0.2, 1.0, 0.8],
    ],
    dtype=torch.float32,
)

LABELS = torch.tensor(
    [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0],
    dtype=torch.float32,
)


class ClickModel(nn.Module):
    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(num_features, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """返回形状为 [batch_size] 的原始 logits。"""
        # TODO: 完成线性层前向，并只移除最后一个大小为 1 的维度
        raise NotImplementedError


class BinaryFocalLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()

        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha 必须位于 [0, 1]")
        if gamma < 0.0:
            raise ValueError("gamma 必须非负")
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction 必须是 none、mean 或 sum")

        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        # TODO: 校验形状、dtype、device 和 targets 的 0/1 取值
        # TODO: 使用 reduction='none' 的 BCEWithLogits 计算逐样本 BCE
        # TODO: 计算 p、p_t、alpha_t、调制因子并执行最终 reduction
        raise NotImplementedError


def train_one_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: BinaryFocalLoss,
    features: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """执行一次完整参数更新并返回 Python float 损失。"""
    # TODO: 切换训练模式，清梯度、前向、计算损失、反向和更新参数
    # TODO: 检查 loss 是否为有限标量
    raise NotImplementedError


@torch.no_grad()
def focal_diagnostics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float,
) -> dict[str, torch.Tensor]:
    """
    返回逐样本 probability、p_t 和 modulation=(1-p_t)^gamma。
    所有返回 Tensor 的形状都应与 logits 相同。
    """
    # TODO: 完成逐样本诊断；不要修改输入 Tensor
    raise NotImplementedError


def main() -> None:
    torch.manual_seed(9)

    model = ClickModel(num_features=FEATURES.shape[1])
    criterion = BinaryFocalLoss(
        alpha=0.75,
        gamma=2.0,
        reduction="mean",
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    loss = train_one_step(
        model,
        optimizer,
        criterion,
        FEATURES,
        LABELS,
    )

    after_logits = model(FEATURES)
    report = focal_diagnostics(after_logits, LABELS, gamma=2.0)

    print(f"train_loss={loss:.6f}")
    print("probability:", report["probability"])
    print("p_t:", report["p_t"])
    print("modulation:", report["modulation"])

    assert isinstance(loss, float)
    assert torch.isfinite(torch.tensor(loss))
    assert after_logits.shape == LABELS.shape

    # 至少一个参数应在训练后发生变化。
    changed = [
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    ]
    assert any(changed)

    assert set(report) == {"probability", "p_t", "modulation"}
    assert all(value.shape == LABELS.shape for value in report.values())
    assert torch.all((report["probability"] >= 0) & (report["probability"] <= 1))
    assert torch.all((report["p_t"] >= 0) & (report["p_t"] <= 1))
    assert torch.all((report["modulation"] >= 0) & (report["modulation"] <= 1))

    # gamma=0、alpha=0.5 时，逐样本结果应是 BCE 的一半。
    sample_logits = torch.tensor([-2.0, 0.0, 2.0])
    sample_targets = torch.tensor([0.0, 1.0, 1.0])
    focal = BinaryFocalLoss(
        alpha=0.5,
        gamma=0.0,
        reduction="none",
    )
    expected = 0.5 * F.binary_cross_entropy_with_logits(
        sample_logits,
        sample_targets,
        reduction="none",
    )
    assert torch.allclose(focal(sample_logits, sample_targets), expected)


if __name__ == "__main__":
    main()
```

## 3. 学习目标

完成练习后，你应能：

- 区分 logits、sigmoid 概率和 `p_t` 的含义。
- 使用 `binary_cross_entropy_with_logits` 保持二分类交叉熵的数值稳定性。
- 理解 ((1-p_t)^gamma) 如何降低容易样本的损失贡献。
- 理解 `alpha` 与 `gamma` 分别控制类别权重和难度聚焦。
- 针对正负样本正确构造 `alpha_t`。
- 实现 `none`、`mean` 和 `sum` 三种 reduction。
- 完成一次规范的 PyTorch 训练步骤并检查参数是否更新。
- 用逐样本诊断区分容易样本、困难样本和错误分类样本。

## 4. 待完成任务

1. 完成 `ClickModel.forward`：
   - 输入必须是形状 `[batch_size, num_features]` 的二维浮点 Tensor。
   - 输出必须是原始 logits，形状严格为 `[batch_size]`。
   - 只能移除线性层输出的最后一个单例维度，不能使用无参数 `squeeze()` 导致 batch size 为 1 时丢失 batch 维。

2. 完成 `BinaryFocalLoss.forward`：
   - `logits` 和 `targets` 必须形状一致、位于同一设备，且均为浮点 Tensor。
   - `targets` 只能包含 0 和 1。
   - 使用 `F.binary_cross_entropy_with_logits(..., reduction="none")` 获得逐样本 BCE。
   - 单独计算 `sigmoid(logits)`，再构造 `p_t` 和 `alpha_t`。
   - 计算调制因子 `(1 - p_t) ** gamma`。
   - 根据 `reduction` 返回逐样本 Tensor、均值或总和。
   - 不得把 sigmoid 后的概率传给 `binary_cross_entropy_with_logits`。

3. 完成 `train_one_step`：
   - 调用 `model.train()`。
   - 按正确顺序执行 `zero_grad`、前向、损失、`backward` 和 `step`。
   - `criterion` 必须返回有限标量，否则抛出 `ValueError`。
   - 返回 `loss.detach().item()` 对应的 Python `float`。

4. 完成 `focal_diagnostics`：
   - 校验 `logits` 与 `targets` 形状一致且 `gamma >= 0`。
   - 计算正类概率、真实类别对应概率 `p_t` 和调制因子。
   - 返回新字典，键严格为 `probability`、`p_t`、`modulation`。
   - 不执行反向传播，不修改输入 Tensor。

5. 运行 `main()` 中的断言，并自行补充至少三个边界测试：
   - batch size 为 1 时输出形状仍为 `[1]`。
   - `targets` 中出现 `0.5` 或其他非法值。
   - logits 与 targets 形状不一致。
   - 可选：比较一个容易正确样本和一个困难样本的调制因子。

6. 用一句话分别解释：
   - `alpha` 增大对正样本的影响。
   - `gamma=0` 时 Focal Loss 如何退化。
   - 为什么 Focal Loss 不能代替线上概率校准。

## 在 ChatGPT 中继续练习

[打开 ChatGPT](https://chatgpt.com/)

这是普通入口：它**不会自动创建独立聊天，也不会自动加载本 GitHub 文件**。请在“编程练习教练”Project 中手动新建聊天，再复制下面的启动提示词。

```text
请先读取这篇练习的 GitHub 文件：
https://github.com/miyami/pytorch_test/blob/main/exercises/2026-12-21%EF%BD%9CFocalLoss%E8%81%9A%E7%84%A6%E9%9A%BE%E7%82%B9%E5%87%BB%E6%A0%B7%E6%9C%AC.md

只读取并依据其中第 1–4 部分开始辅导。请先让我提交自己的 Python 代码，再检查实现是否正确，重点关注：模型输出是否为原始 logits、batch size 为 1 时的 squeeze 维度、BCEWithLogits 是否被重复 sigmoid、p_t 与 alpha_t 的正负样本分支、gamma 调制因子、reduction、dtype/device、非法 targets、训练步骤顺序，以及逐样本诊断是否禁用梯度。

如果我遇到困难，请严格按一级、二级、三级逐步给提示：一级只指出问题范围，二级给出思路或伪代码，三级才给局部代码。除非我明确要求“给出参考答案”，否则不要提供完整答案，也不要提前补充第 5–8 部分。
```
