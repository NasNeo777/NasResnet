import torch


def getDev():
    if torch.backends.mps.is_available():
        nas_device = torch.device("mps:0")  # 优先选择 MPS
    elif torch.cuda.is_available():
        nas_device = torch.device("cuda:0")  # 其次选择 CUDA
    else:
        nas_device = torch.device("cpu")  # 否则使用 CPU

    print(f"Using device: {nas_device}")
    return nas_device
