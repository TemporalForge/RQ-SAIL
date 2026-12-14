#!/usr/bin/env python3
"""Check the experiment dependencies and Python environment."""

import sys
from pathlib import Path


REQUIRED_PACKAGES = {
    'numpy': '1.24.0',
    'pandas': '2.0.0',
    'scipy': '1.10.0',
    'scikit-learn': '1.2.0',
    'torch': '2.0.0',
    'pyyaml': '6.0',
    'tqdm': '4.65.0'
}


def check_package(package_name: str, min_version: str = None) -> tuple:
    """
    检查单个包是否已安装
    
    Returns:
        (installed: bool, version: str or None)
    """
    try:
        if package_name == 'scikit-learn':
            import sklearn
            version = sklearn.__version__
        elif package_name == 'pyyaml':
            import yaml  
            version = yaml.__version__ if hasattr(yaml, '__version__') else 'installed'
        else:
            module = __import__(package_name)
            version = getattr(module, '__version__', 'unknown')
        
        return True, version
    except ImportError:
        return False, None


def main():
    print("=" * 60)
    print("电池SOH预测项目 - 环境检查")
    print("=" * 60)
    
    print(f"\nPython版本: {sys.version}")
    print(f"平台: {sys.platform}")
    
    print("\n" + "-" * 40)
    print("依赖包检查:")
    print("-" * 40)
    
    all_installed = True
    
    for pkg_name, min_ver in REQUIRED_PACKAGES.items():
        installed, version = check_package(pkg_name, min_ver)
        
        status = "✓" if installed else "✗"
        
        if installed:
            print(f"{status} {pkg_name:<20} (v{version})")
        else:
            print(f"{status} {pkg_name:<20} [未安装]")
            all_installed = False
    
    print("\n" + "-" * 40)
    print("PyTorch详细信息:")
    print("-" * 40)
    
    try:
        import torch
        
        print(f"PyTorch版本: {torch.__version__}")
        print(f"CUDA可用: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"CUDA版本: {torch.version.cuda}")
            print(f"GPU设备数: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
                print(f"     显存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
        else:
            print("将使用CPU进行训练（速度较慢）")
    except Exception as e:
        print(f"PyTorch检查失败: {e}")
        all_installed = False
    
    print("\n" + "-" * 40)
    print("项目目录结构检查:")
    print("-" * 40)
    
    project_root = Path(__file__).parent.parent
    
    required_dirs = [
        'configs/data', 'configs/model', 'configs/attack', 'configs/train',
        'data/raw/nasa', 'data/raw/other', 'data/processed',
        'src/data', 'src/features', 'src/models', 
        'src/attacks', 'src/defenses', 'src/continual',
        'src/metrics', 'src/utils',
        'scripts', 'notebooks', 'results/logs', 
        'results/ckpts', 'results/figures', 'results/tables'
    ]
    
    for dir_path in required_dirs:
        full_path = project_root / dir_path
        exists = full_path.exists()
        status = "✓" if exists else "✗"
        print(f"{status} {dir_path}/")
    
    data_dir = project_root / 'data' / 'raw' / 'nasa'
    mat_files = list(data_dir.glob('*.mat')) if data_dir.exists() else []
    
    print(f"\nNASA数据文件: {len(mat_files)} 个 .mat 文件")
    for f in sorted(mat_files)[:5]:
        print(f"  - {f.name}")
    if len(mat_files) > 5:
        print(f"  ... 还有 {len(mat_files)-5} 个文件")
    
    print("\n" + "=" * 60)
    
    if all_installed:
        print("✓ 环境检查通过！可以开始运行后续脚本。")
        print("\n建议运行顺序:")
        print("  1. python scripts/02_preprocess_nasa.py   # 数据预处理")
        print("  2. python scripts/03_train_task1_baseline.py  # Task1训练")
        print("  3. python scripts/04_build_task2_poison.py     # 构造投毒数据")
        print("  4. python scripts/05_incremental_train_naive.py  # 朴素增量训练")
        print("  5. python scripts/06_incremental_train_defense.py # 防御增量训练")
        print("  6. python scripts/07_evaluate.py               # 模型评估")
        print("  7. python scripts/08_plot_results.py           # 结果可视化")
        return 0
    else:
        print("✗ 环境检查未通过！请先安装缺失的依赖:")
        print("  pip install -r requirements.txt")
        return 1


if __name__ == '__main__':
    exit(main())
