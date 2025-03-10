import torch

if torch.backends.mps.is_available():
    device = torch.device("mps:0")  # 优先选择 MPS
elif torch.cuda.is_available():
    device = torch.device("cuda:0")  # 其次选择 CUDA
else:
    device = torch.device("cpu")  # 否则使用 CPU

print(f"Using device: {device}")

