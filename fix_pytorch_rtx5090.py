"""
修复 PyTorch 以支持 RTX 5090 (sm_120)
"""
import subprocess
import sys

def check_cuda_version():
    """检查 CUDA 版本"""
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        if result.returncode == 0:
            print("NVIDIA 驱动信息:")
            for line in result.stdout.split('\n'):
                if 'CUDA Version' in line:
                    print(f"  {line.strip()}")
            return True
    except:
        pass
    return False

def install_pytorch_nightly():
    """安装 PyTorch Nightly 版本（可能支持 sm_120）"""
    print("=" * 60)
    print("安装 PyTorch Nightly 版本")
    print("=" * 60)
    print("\n注意: Nightly 版本可能不稳定，但可能支持 RTX 5090")
    print("这将卸载当前的 PyTorch 并安装 Nightly 版本\n")
    
    confirm = input("是否继续？(y/n): ").strip().lower()
    if confirm != 'y':
        print("已取消")
        return False
    
    print("\n正在卸载当前 PyTorch...")
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', 'torch', 'torchvision', 'torchaudio', '-y'])
    
    print("\n正在安装 PyTorch Nightly (CUDA 13.0)...")
    print("注意: RTX 5090 需要 cu130 版本")
    # 安装 Nightly 版本（支持 CUDA 13.0，RTX 5090）
    # 先安装 torch 和 torchvision
    cmd1 = [
        sys.executable, '-m', 'pip', 'install',
        '--pre', 'torch', 'torchvision',
        '--index-url', 'https://download.pytorch.org/whl/nightly/cu130'
    ]
    
    try:
        subprocess.run(cmd1, check=True)
        print("✅ torch 和 torchvision 安装成功")
        
        # 尝试安装 torchaudio（可选，可能不存在）
        cmd2 = [
            sys.executable, '-m', 'pip', 'install',
            '--pre', 'torchaudio',
            '--index-url', 'https://download.pytorch.org/whl/nightly/cu130'
        ]
        try:
            subprocess.run(cmd2, check=True)
            print("✅ torchaudio 安装成功")
        except subprocess.CalledProcessError:
            print("⚠️  torchaudio 在 Nightly cu130 仓库中不可用（可以忽略）")
            # 尝试从默认源安装 torchaudio
            try:
                subprocess.run([sys.executable, '-m', 'pip', 'install', 'torchaudio'], check=True)
                print("✅ 从默认源安装 torchaudio 成功")
            except:
                print("⚠️  无法安装 torchaudio（不影响训练）")
        
        print("\n✅ PyTorch Nightly (cu130) 安装完成！")
        print("\n请重新运行训练脚本测试 RTX 5090 GPU 支持")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 安装失败: {e}")
        print("\n建议: 使用 CPU 版本或检查网络连接")
        return False

def install_pytorch_cpu():
    """安装 CPU 版本的 PyTorch"""
    print("=" * 60)
    print("安装 PyTorch CPU 版本")
    print("=" * 60)
    print("\n这将使用 CPU 进行训练（速度较慢但稳定）\n")
    
    confirm = input("是否继续？(y/n): ").strip().lower()
    if confirm != 'y':
        print("已取消")
        return False
    
    print("\n正在卸载当前 PyTorch...")
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', 'torch', 'torchvision', 'torchaudio', '-y'])
    
    print("\n正在安装 PyTorch CPU 版本...")
    cmd = [
        sys.executable, '-m', 'pip', 'install',
        'torch', 'torchvision', 'torchaudio', '--index-url', 'https://download.pytorch.org/whl/cpu'
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("\n✅ PyTorch CPU 版本安装完成！")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 安装失败: {e}")
        return False

def main():
    print("=" * 60)
    print("RTX 5090 PyTorch 兼容性修复工具")
    print("=" * 60)
    
    print("\n问题: RTX 5090 使用 sm_120，当前 PyTorch 不支持")
    print("\n解决方案:")
    print("  1. 安装 PyTorch Nightly（可能支持 sm_120，但不稳定）")
    print("  2. 使用 CPU 训练（稳定但较慢）")
    print("  3. 等待官方发布支持版本")
    
    check_cuda_version()
    
    print("\n" + "=" * 60)
    print("请选择:")
    print("  1. 安装 PyTorch Nightly（尝试支持 RTX 5090）")
    print("  2. 安装 PyTorch CPU 版本（稳定但慢）")
    print("  3. 退出")
    
    choice = input("\n请输入选项 (1/2/3): ").strip()
    
    if choice == '1':
        install_pytorch_nightly()
    elif choice == '2':
        install_pytorch_cpu()
    else:
        print("已退出")
        print("\n提示: 你也可以直接修改 train_yolo.py，将 device='cuda' 改为 device='cpu'")

if __name__ == '__main__':
    main()

