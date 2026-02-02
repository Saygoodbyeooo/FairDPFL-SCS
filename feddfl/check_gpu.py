import torch

print("=" * 50)
print("PyTorch GPU 检测")
print("=" * 50)

try:
    print(f"\nPyTorch版本: {torch.__version__}")
    print(f"CUDA是否可用: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"cuDNN版本: {torch.backends.cudnn.version()}")

        gpu_count = torch.cuda.device_count()
        print(f"\nGPU数量: {gpu_count}")

        for i in range(gpu_count):
            gpu_name = torch.cuda.get_device_name(i)
            print(f"\nGPU {i}:")
            print(f"  显卡型号: {gpu_name}")

            # 测试GPU是否可用
            x = torch.rand(100, 100).cuda()
            print(f"  GPU测试: 成功创建张量在 {x.device}")
    else:
        print("\n⚠️  CUDA不可用，将使用CPU")
        print("可能原因:")
        print("  1. 没有安装NVIDIA显卡驱动")
        print("  2. 安装的PyTorch是CPU版本")
        print("  3. CUDA版本不匹配")

except ImportError:
    print("❌ PyTorch未安装")
    print("请运行: pip install torch torchvision")

print("\n" + "=" * 50)
