import torch

print(f"PyTorch Version: {torch.__version__}")
print(f"ROCm (HIP) Version: {torch.version.hip}")
print(f"GPU Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    device_count = torch.cuda.device_count()
    print(f"Device Count: {device_count}")
    for i in range(device_count):
        print(f"GPU [{i}]: {torch.cuda.get_device_name(i)}")
        
    x = torch.rand(3, 3, device="cuda")
    print(f"\nTest tensor successfully allocated on: {x.device}")
else:
    print("No ROCm GPU detected by PyTorch.")
