### **计算机视觉学习计划：从 BasicBlock 到 ResNet**
目标：从零实现 ResNet-18，并深入理解残差网络的核心思想，同时探索不同优化策略，提高 CV 领域的研究能力。

---

## **🔹 第一阶段：理解 BasicBlock（1-2 周）**
### **任务 1：单独实现 BasicBlock**
- ✅ 实现 BasicBlock（3×3 卷积 + BatchNorm + ReLU + 残差连接）。
- ✅ 设计一个 `forward` 过程，并确保能正确执行：
  - 输入 `torch.randn(1, 64, 32, 32)`，输出 shape 维度是否匹配？
  - `stride=1` 和 `stride=2` 的情况下输出尺寸是否正确？
- ✅ 观察 `identity` 作用：
  - `stride=1` 时，`identity=x`，直接相加；
  - `stride=2` 时，`identity` 需要 `downsample` 进行降维。

✅ **输出：**
- `BasicBlock` 代码
- 测试输入/输出的 shape 结果

---

### **任务 2：测试 BasicBlock 的梯度流动**
- ✅ 训练一个只包含 1 个 `BasicBlock` 的小网络：
  - `x -> BasicBlock -> FC Layer`
  - 观察 loss 是否正常下降。
- ✅ 画出梯度直方图：
  - `plt.hist([p.grad.norm().item() for p in model.parameters()])`
  - 对比带残差连接和不带残差连接的梯度分布情况。

✅ **输出：**
- 梯度分布直方图
- Loss 下降曲线

---

## **🔹 第二阶段：构建 Mini-ResNet（2-4 周）**
### **任务 3：搭建 Mini-ResNet（2~4 层 BasicBlock）**
- ✅ 仅用 2-4 层 BasicBlock 构建一个 Mini-ResNet。
- ✅ 在 CIFAR-10 训练 Mini-ResNet，看 loss 是否能下降。

✅ **输出：**
- `MiniResNet` 代码
- 训练日志（loss 曲线）
- 训练结果（准确率）

---

### **任务 4：优化 BasicBlock 结构**
- ✅ 试验不同的激活函数（ReLU, LeakyReLU, Swish）。
- ✅ 试验不同的归一化方法（BatchNorm vs GroupNorm）。
- ✅ 观察不同初始化方法对训练的影响（Xavier, He Normal）。

✅ **输出：**
- 实验结果对比表
- 训练损失曲线

---

## **🔹 第三阶段：实现完整的 ResNet-18（2-4 周）**
### **任务 5：实现完整 ResNet-18**
- ✅ 搭建完整 ResNet-18：
  - 使用 `BasicBlock`
  - 设计 `make_layer` 方法
- ✅ 在 ImageNet 预训练权重基础上微调（Fine-tuning）。
- ✅ 训练自己的 ResNet-18 模型。

✅ **输出：**
- `ResNet-18` 代码
- 训练日志（loss 和 accuracy 曲线）
- 训练好的模型权重

---

### **任务 6：优化 ResNet-18 训练**
- ✅ 训练 ResNet-18，并调整优化策略：
  - 对比 `SGD` vs `Adam`。
  - 使用 `AutoAugment` 进行数据增强。
  - 试验 `Dropout` vs `DropBlock`。
- ✅ 分析不同 Batch Size、Learning Rate 的影响。

✅ **输出：**
- 训练对比实验结果
- 训练曲线

---

## **🔹 第四阶段：扩展研究（4-8 周）**
### **任务 7：优化推理速度**
- ✅ 将 ResNet-18 转换为 ONNX，进行推理优化：
  - `torch.onnx.export()` 转换为 ONNX。
  - 用 TensorRT 进行推理优化。
- ✅ 研究 MobileNet vs ResNet 结构差异。

✅ **输出：**
- ONNX 模型
- 速度对比报告

---

### **任务 8：探索 Vision Transformer（ViT）**
- ✅ 了解 ViT 结构，比较 ResNet vs ViT。
- ✅ 试着用 ResNet 预训练权重迁移到 ViT。

✅ **输出：**
- ViT 代码
- ResNet vs ViT 训练结果对比

---

## **总结**
**总时间：** 约 12-16 周  
**核心目标：**  
✅ 深入理解 ResNet 结构  
✅ 自己从零实现 ResNet-18  
✅ 研究不同优化方法，提高训练效果  
✅ 进行推理优化，并研究 Transformer 方向  

---

🚀 **你觉得这个计划怎么样？有需要调整的地方吗？**