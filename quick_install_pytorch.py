"""
快速安装 PyTorch（修复当前状态）
"""
import subprocess
import sys

def main():
    print("=" * 60)
    print("快速安装 PyTorch")
    print("=" * 60)
    
    print("\n检测到 PyTorch 已被卸载，需要重新安装")
    print("\n选项:")
    print("  1. 安装 PyTorch Nightly CUDA 13.0（支持 RTX 5090）")
    print("  2. 安装 PyTorch CPU 版本（稳定）")
    print("  3. 安装 PyTorch 稳定版 CUDA 12.4（不支持 RTX 5090）")
    
    choice = input("\n请选择 (1/2/3): ").strip()
    
    if choice == '1':
        print("\n正在安装 PyTorch Nightly (CUDA 13.0)...")
        print("注意: RTX 5090 需要 cu130 版本")
        # 先安装 torch 和 torchvision
        cmd1 = [
            sys.executable, '-m', 'pip', 'install',
            '--pre', 'torch', 'torchvision',
            '--index-url', 'https://download.pytorch.org/whl/nightly/cu130'
        ]
        
        try:
            subprocess.run(cmd1, check=True)
            print("✅ torch 和 torchvision 安装成功")
            
            # 尝试安装 torchaudio（可选）
            try:
                subprocess.run([
                    sys.executable, '-m', 'pip', 'install',
                    '--pre', 'torchaudio',
                    '--index-url', 'https://download.pytorch.org/whl/nightly/cu130'
                ], check=True)
                print("✅ torchaudio 安装成功")
            except:
                print("⚠️  torchaudio 在 cu130 仓库中不可用（可以忽略）")
                # 尝试从默认源安装
                try:
                    subprocess.run([sys.executable, '-m', 'pip', 'install', 'torchaudio'], check=True)
                    print("✅ 从默认源安装 torchaudio 成功")
                except:
                    print("⚠️  无法安装 torchaudio（不影响训练）")
            
            print("\n✅ PyTorch Nightly (cu130) 安装完成！")
            print("请运行 python train_yolo.py 测试 RTX 5090 GPU 支持")
            
        except subprocess.CalledProcessError as e:
            print(f"\n❌ 安装失败: {e}")
            print("建议选择选项 2 安装 CPU 版本")
    
    elif choice == '2':
        print("\n正在安装 PyTorch CPU 版本...")
        cmd = [
            sys.executable, '-m', 'pip', 'install',
            'torch', 'torchvision', 'torchaudio',
            '--index-url', 'https://download.pytorch.org/whl/cpu'
        ]
        
        try:
            subprocess.run(cmd, check=True)
            print("\n✅ PyTorch CPU 版本安装完成！")
        except subprocess.CalledProcessError as e:
            print(f"\n❌ 安装失败: {e}")
    
    elif choice == '3':
        print("\n正在安装 PyTorch 稳定版 (CUDA 12.4)...")
        cmd = [
            sys.executable, '-m', 'pip', 'install',
            'torch', 'torchvision', 'torchaudio',
            '--index-url', 'https://download.pytorch.org/whl/cu124'
        ]
        
        try:
            subprocess.run(cmd, check=True)
            print("\n✅ PyTorch 稳定版安装完成！")
            print("注意: 可能仍不支持 RTX 5090，如果失败请使用 CPU 版本")
        except subprocess.CalledProcessError as e:
            print(f"\n❌ 安装失败: {e}")
    else:
        print("无效选项")

if __name__ == '__main__':
    main()

