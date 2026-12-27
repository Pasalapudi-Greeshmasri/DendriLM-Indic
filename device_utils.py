import torch

def choose_device(requested="auto"):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available. Choose --device cpu or use a CUDA GPU runtime.")
    return torch.device(requested)

def report_device(device):
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("CPU mode: use tiny smoke tests locally; full 600M-model fine-tuning may be very slow or exceed RAM.")
