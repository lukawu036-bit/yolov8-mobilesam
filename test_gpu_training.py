from ultralytics import YOLO
import torch

print("=" * 60)
print("测试 GPU 训练")
print("=" * 60)

# 检查 GPU
if torch.cuda.is_available():
    print(f"✅ CUDA 可用")
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    capability = torch.cuda.get_device_capability(0)
    print(f"   CUDA Capability: sm_{capability[0]}{capability[1]}")
    
    # 测试 GPU
    try:
        x = torch.randn(10, 10).cuda()
        y = x * 2
        del x, y
        torch.cuda.empty_cache()
        print("✅ GPU 计算测试通过")
    except Exception as e:
        print(f"❌ GPU 测试失败: {e}")
        print("   请检查 PyTorch 版本")
        exit(1)
else:
    print("❌ CUDA 不可用")
    exit(1)

# 尝试加载模型并训练（只训练 1 个 epoch 测试）
print("\n开始测试训练（1 个 epoch）...")
try:
    model = YOLO('yolov8n.pt')
    results = model.train(
        data='data.yaml',
        epochs=1,  # 只训练 1 轮测试
        imgsz=640,
        batch=8,  # 小批次测试
        device='cuda',
        verbose=True
    )
    print("\n✅ GPU 训练测试成功！")
    print("   现在可以运行完整的训练了")
except Exception as e:
    print(f"\n❌ GPU 训练失败: {e}")
    print("   可能需要使用 CPU 或更新 PyTorch")