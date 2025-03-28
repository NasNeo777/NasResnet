# 环境

- Python: 3.12.3 | packaged by Anaconda, Inc. | (main, May 6 2024, 19:46:43) [GCC 11.2.0]
- Torch: 2.5.1+cu124
- CUDA available: True
- CUDA version: 12.4
- NVIDIA GeForce RTX 4090

# work

## work5

- 在 **resnet34** 上，使用 **imagenet 1k**，从零训练模型。
- Epoch 81: Top-1 Accuracy: 75.24% | Top-5 Accuracy: 92.48% | Test Loss: 1.912741
- Epoch 84: Top-1 Accuracy: 75.31% | Top-5 Accuracy: 92.52% | Test Loss: 1.904813
- 相关训练图片
  ![top1_acc.png](img/top1_acc.png)
  ![top5_acc.png](img/top5_acc.png)
  ![t_loss.png](img/t_loss.png)
  ![train_loss.png](img/train_loss.png)

# 执行训练

```shell
python demo.py
```

# CSDN

- https://blog.csdn.net/sinat_40387150/article/details/146600489