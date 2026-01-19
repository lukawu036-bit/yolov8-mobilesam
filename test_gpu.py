import torch

print("=" * 60)
print("测试 GPU 支持")
print("=" * 60)

# 检查 CUDA 是否可用
print(f"\nCUDA 可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA 版本: {torch.version.cuda}")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"GPU 数量: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}:")
        print(f"  名称: {torch.cuda.get_device_name(i)}")
        capability = torch.cuda.get_device_capability(i)
        print(f"  CUDA Capability: {capability[0]}.{capability[1]} (sm_{capability[0]}{capability[1]})")
        print(f"  显存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
    
    # 尝试实际使用 GPU
    print("\n测试 GPU 计算...")
    try:
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print("✅ GPU 计算测试成功！")
        print(f"   结果形状: {z.shape}")
        del x, y, z
        torch.cuda.empty_cache()
    except RuntimeError as e:
        print(f"❌ GPU 计算测试失败: {e}")
        print("   可能需要更新 PyTorch 或使用 CPU")
else:
    print("\n❌ CUDA 不可用")