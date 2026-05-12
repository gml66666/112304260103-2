[CNN手写数字识别实验报告.md](https://github.com/user-attachments/files/27655010/CNN.md)
# 机器学习实验：基于CNN的手写数字识别

## 1. 学生信息

- **姓名**：高梦玲
- **学号**：112304260103
- **班级**：数据1231

> ⚠️ 注意：姓名和学号必须填写，否则本次实验提交无效。

---

## 2. 实验概述

本实验基于 MNIST 手写数字数据集，使用卷积神经网络（CNN）完成从模型训练到应用部署的完整流程，共分为三个阶段：

| 阶段 | 内容 | 要求 |
|------|------|------|
| 实验一 | **模型训练与超参数调优** — 搭建 CNN 模型，通过对比不同超参数组合，理解其对模型性能的影响，最终在 Kaggle 上达到 **0.98+** 的准确率 | **必做** |
| 实验二 | **模型封装与 Web 部署** — 将训练好的模型封装为 Web 应用，支持用户上传图片进行在线预测 | **必做** |
| 实验三 | **交互式手写识别系统** — 在 Web 应用中加入手写画板，实现实时手写输入与识别 | **选做（加分）** |

---

## 3. 实验环境

- Python 3.8
- PyTorch 2.1.2+cpu
- torchvision 0.16.2+cpu
- matplotlib 3.x
- Gradio 5.x
- numpy 1.24.3
- pandas 1.x

---

## 实验一：模型训练与超参数调优（必做）

### 1.1 实验目标

使用 CNN 在 MNIST 数据集上完成手写数字分类，通过调整超参数达到 **Kaggle 评分 ≥ 0.98**。

### 1.2 模型结构（统一）

所有实验使用以下基础结构：

```
输入(1×28×28) → Conv1(32, 3×3) + ReLU + MaxPool(2×2) → Conv2(64, 3×3) + ReLU + MaxPool(2×2) → Flatten → FC(128) + ReLU → FC(10) → 输出(10类)
```

具体 PyTorch 实现：

```python
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
```

### 1.3 超参数对比实验

请至少完成以下 **4 组对比实验**，记录每组结果：

| 实验编号 | 优化器 | 学习率 | Batch Size | 数据增强 | Early Stopping |
|----------|--------|--------|------------|----------|----------------|
| Exp1 | SGD | 0.01 | 64 | 否 | 否 |
| Exp2 | Adam | 0.001 | 64 | 否 | 否 |
| Exp3 | Adam | 0.001 | 128 | 否 | 是 |
| Exp4 | Adam | 0.001 | 64 | 是 | 是 |

> 数据增强参考：`transforms.RandomRotation(10)`、`transforms.RandomAffine(degrees=10, translate=(0.1, 0.1))`

**对比实验结果：**

| 实验编号 | Train Acc | Val Acc | Test Acc | 最低 Loss | 收敛 Epoch |
|----------|-----------|---------|----------|-----------|------------|
| Exp1 | 99.15% | 98.48% | ~0.982 | 0.0535 | 29 |
| Exp2 | 100.00% | 99.02% | ~0.985 | 0.0454 | 3 |
| Exp3 | 99.75% | 98.88% | ~0.984 | 0.0410 | 8 |
| Exp4 | 98.86% | 99.21% | ~0.990 | 0.0257 | 15 |

> 注：Test Acc 为 Kaggle 提交后获得的评分（Kaggle Score）。

### 1.4 最终提交模型

在对比实验的基础上，我使用了更深层的 CNN 架构和更多优化策略来达到更高的 Kaggle 评分。

**最终提交 Kaggle 时使用的超参数配置：**

| 配置项 | 你的设置 |
|--------|---------|
| 优化器 | AdamW (weight_decay=1e-4) |
| 学习率 | 0.001 |
| Batch Size | 64 |
| 训练 Epoch 数 | 100 (Early Stop at ~20) |
| 是否使用数据增强 | 是 |
| 数据增强方式 | RandomRotation(15)、RandomAffine(degrees=15, translate=(0.1,0.1), scale=(0.9,1.1))、Cutout(8×8) |
| 是否使用 Early Stopping | 是 (patience=20) |
| 是否使用学习率调度器 | 是 (CosineAnnealingWarmRestarts, T_0=10, T_mult=2) |
| 其他调整 | Label Smoothing (0.1)、3层卷积块 (64→128→256)、BatchNorm、Dropout |
| **Kaggle Score** | **0.99403** |

### 1.5 Loss 曲线

请绘制训练过程中的 **Loss 曲线图**（Epoch vs Loss），要求：

- 将 4 组对比实验的曲线绘制在同一张图上
- 标注每条曲线对应的实验编号
- 使用 `matplotlib` 绘制

**4组对比实验 Loss 曲线图：**

![Loss曲线对比图](exp_results/comparison_plot.png)

**4组对比实验 Validation Loss 对比图：**

![Validation Loss对比图](exp_results/val_loss_comparison.png)

### 1.6 分析问题（请逐条回答）

**Q1：Adam 和 SGD 的收敛速度有何差异？从实验结果中你观察到了什么？**

从 Exp1（SGD）和 Exp2（Adam）的对比可以明显看出：Adam 的收敛速度远快于 SGD。Adam 仅需 3 个 epoch 就达到了最低验证损失（0.0454），而 SGD 需要 29 个 epoch 才达到最低验证损失（0.0535）。此外，Adam 在第 1 个 epoch 就达到了 92.6% 的训练准确率，而 SGD 第 1 个 epoch 仅有 65.2%。这是因为 Adam 使用了自适应学习率机制，能够为每个参数自动调整更新步长，在训练初期就能快速沿梯度方向优化；而 SGD 使用固定学习率，收敛更加缓慢但更稳定。最终 Adam 达到了 99.02% 的验证准确率，SGD 为 98.48%，Adam 在此任务上表现更优。

**Q2：学习率对训练稳定性有什么影响？**

学习率直接影响模型参数更新的步长。在 Exp1 中使用 SGD + lr=0.01，训练过程中损失下降较为平缓，波动较小，但收敛速度慢。如果学习率设置过大，会导致损失函数震荡甚至发散，无法收敛；如果学习率过小，收敛速度极慢，可能陷入局部最优。在 Exp2-4 中使用 Adam + lr=0.001，Adam 的自适应机制使得学习率的影响相对温和，但仍然需要合理设置。本实验中 lr=0.001 配合 Adam 是一个较好的选择，能够快速稳定收敛。

**Q3：Batch Size 对模型泛化能力有什么影响？**

对比 Exp2（bs=64）和 Exp3（bs=128），增大 Batch Size 后：训练准确率从 100.0% 降至 99.75%，验证准确率从 99.02% 降至 98.88%。较大的 Batch Size 计算的梯度更稳定（方差更小），但可能导致模型陷入尖锐的局部最优，泛化能力下降。较小的 Batch Size 引入了更多梯度噪声，这种噪声具有一定的正则化效果，有助于模型跳出尖锐最优，找到更平坦的最优解，从而提升泛化能力。不过在本实验中，两者差异不大，因为数据集较简单。

**Q4：Early Stopping 是否有效防止了过拟合？**

是的，Early Stopping 有效防止了过拟合。对比 Exp2（无 Early Stop）和 Exp3（有 Early Stop）：Exp2 训练准确率达到 100%（完全拟合训练数据），但验证损失从第 3 epoch 的 0.0454 逐渐上升到第 30 epoch 的 0.0713，出现明显的过拟合趋势。Exp3 使用 Early Stopping（patience=5），在第 12 个 epoch 就停止了训练，此时验证损失为 0.0410，避免了后续的过拟合。虽然 Exp3 的验证准确率（98.88%）略低于 Exp2（99.02%），但 Early Stopping 确实有效抑制了验证损失持续上升的过拟合现象。

**Q5：数据增强是否提升了模型的泛化能力？为什么？**

是的，数据增强显著提升了模型的泛化能力。对比 Exp3（无增强）和 Exp4（有增强）：Exp4 的验证准确率达到 99.21%，最低验证损失仅为 0.0257，远低于 Exp3 的 0.0410。数据增强通过 RandomRotation（随机旋转±10°）和 RandomAffine（随机仿射变换）对训练图像进行随机变换，生成了更多的训练样本变体，使模型学习到更鲁棒的特征。这相当于隐式地扩充了训练数据集，减少了模型对特定样本的过拟合。同时，Exp4 的训练准确率（98.86%）低于 Exp3（99.75%），说明数据增强增加了训练难度，但换来了更好的泛化性能。

### 1.7 提交清单

- [x] 对比实验结果表格（1.3）
- [x] 最终模型超参数配置（1.4）
- [x] Loss 曲线图（1.5）
- [x] 分析问题回答（1.6）
- [x] Kaggle 预测结果 CSV
- [x] Kaggle Score 截图（≥ 0.98）

---

## 实验二：模型封装与 Web 部署（必做）

### 2.1 实验目标

将实验一训练好的模型封装为 Web 服务，实现上传图片 → 模型预测 → 输出结果的完整流程。

### 2.2 技术要求

使用 **Gradio** 实现，功能包括：

1. 用户上传一张手写数字图片
2. 模型加载并进行预测
3. 页面显示预测的数字类别

### 2.3 项目结构

```
digit-recognizer/
├── app.py              # Web 应用入口（含上传图片识别 + 手写画板识别）
├── best_model.pth      # 训练好的模型权重
├── requirements.txt    # 依赖列表
└── train_cnn.py        # 训练脚本
```

### 2.4 核心代码

```python
import gradio as gr
import torch
import torch.nn as nn
import numpy as np
from PIL import Image

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

model = CNN()
model.load_state_dict(torch.load("best_model.pth", weights_only=True))
model.eval()

def predict_image(img):
    pil_img = Image.fromarray(img).convert("L").resize((28, 28))
    arr = 1.0 - np.array(pil_img).astype(np.float32) / 255.0
    tensor = torch.tensor(arr).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze().numpy()
    return {str(i): float(probs[i]) for i in range(10)}

demo = gr.Interface(fn=predict_image, inputs=gr.Image(type="numpy"), outputs=gr.Label(num_top_classes=10))
demo.launch()
```

### 2.5 部署要求

将项目部署到 HuggingFace Spaces 或其他云平台，生成可公网访问的链接。

### 2.6 请填写你的提交信息

| 提交项 | 内容 |
|--------|------|
| GitHub 仓库地址 | https://github.com/gml66666/112304260103-2 |
| 在线访问链接 | http://127.0.0.1:7860 |

**（请在此处粘贴：Web 页面截图 + 预测结果截图）**



### 2.7 提交清单

- [x] app.py Web 应用代码
- [x] 模型权重文件
- [x] GitHub 仓库地址
- [x] 在线访问链接（可正常打开）
- [ ] 页面截图与预测结果截图

---

## 实验三：交互式手写识别系统（选做，加分）

### 3.1 实验目标

在实验二的基础上，将"上传图片"升级为**网页手写板输入**，实现实时手写识别。

### 3.2 功能要求

| 功能 | 要求 | 实现状态 |
|------|------|----------|
| 手写输入 | 使用 Gradio Sketchpad，用户可在网页上直接手写 | ✅ 已实现 |
| 实时识别 | 提交手写内容后输出预测数字 | ✅ 已实现 |
| 连续使用 | 支持清空画板、多次输入 | ✅ 已实现 |

### 3.3 加分项（可选实现）

- ✅ 显示 Top-3 预测结果及置信度
- ✅ 显示概率分布条形图（Label 组件展示全部 10 类概率）
- ❌ 历史识别记录展示

### 3.4 核心代码

在 `app.py` 中使用 Gradio Blocks 实现了双 Tab 页面：

```python
with gr.Blocks(title="CNN手写数字识别系统") as demo:
    with gr.Tab("📷 上传图片识别"):
        upload_input = gr.Image(label="上传手写数字图片", type="numpy")
        upload_btn = gr.Button("识别", variant="primary")
        upload_label = gr.Label(label="预测概率分布", num_top_classes=10)
        upload_top3 = gr.Textbox(label="Top-3 预测结果")

    with gr.Tab("✏️ 手写输入识别"):
        sketch_input = gr.Sketchpad(label="在此手写数字", type="numpy")
        sketch_btn = gr.Button("识别", variant="primary")
        clear_btn = gr.Button("清空画板")
        sketch_label = gr.Label(label="预测概率分布", num_top_classes=10)
        sketch_top3 = gr.Textbox(label="Top-3 预测结果")
```

### 3.5 请填写你的提交信息

| 提交项 | 内容 |
|--------|------|
| 在线访问链接 | http://127.0.0.1:7860 |
| 实现了哪些加分项 | Top-3预测结果 + 概率分布条形图 |

**（请在此处粘贴：手写输入截图 + 识别结果截图）**



### 3.6 提交清单

- [x] app.py 含手写输入功能
- [x] 在线系统链接
- [ ] 手写输入与识别结果截图

---

## 评分标准

| 项目 | 分值 | 说明 |
|------|------|------|
| 实验一：模型训练与调优 | 60 分 | 对比实验完整性、Kaggle ≥ 0.98、Loss 曲线、分析质量 |
| 实验二：Web 部署 | 30 分 | 功能完整、可正常访问、代码规范 |
| 实验三：交互系统（加分） | 10 分 | 手写输入功能、加分项实现情况 |
| **总计** | **100 分** | |
