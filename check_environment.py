import sys, platform
import torch
print("Python:", sys.version)
print("Platform:", platform.platform())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA GPU:", torch.cuda.get_device_name(0))
else:
    print("No CUDA GPU detected. AMD Radeon does not provide CUDA; use CPU locally or a supported cloud GPU.")
try:
    import transformers
    print("Transformers:", transformers.__version__)
except Exception as e:
    print("Transformers import issue:", repr(e))
try:
    import peft
    print("PEFT:", peft.__version__)
except Exception as e:
    print("PEFT import issue:", repr(e))
