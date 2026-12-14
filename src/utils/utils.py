"""
电池SOH项目工具函数
日志、检查点、配置等通用辅助函数
"""

import os
import re
import sys
import json
import pickle
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import yaml


def strict_determinism_enabled() -> bool:
    """Return whether publication-grade deterministic execution is requested."""

    return os.environ.get("PHSAIL_DETERMINISTIC", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def set_seed(seed: int = 42):
    """
    设置全局随机种子以确保可复现性
    
    Args:
        seed: 随机种子值
    """
    deterministic = strict_determinism_enabled()
    if deterministic:
        # Must be set before the first CUDA BLAS operation.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if deterministic:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.use_deterministic_algorithms(True)
            torch.set_float32_matmul_precision("highest")


def load_config(config_path: str) -> dict:
    """
    加载YAML配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


class _SafeFormatDict(dict):
    """字符串模板渲染的安全回退映射。"""

    def __missing__(self, key):
        return "{" + key + "}"


def resolve_config_templates(obj, context: Dict[str, object]):
    """递归格式化配置对象中的字符串模板。"""

    if isinstance(obj, dict):
        return {key: resolve_config_templates(value, context) for key, value in obj.items()}
    if isinstance(obj, list):
        return [resolve_config_templates(value, context) for value in obj]
    if isinstance(obj, tuple):
        return tuple(resolve_config_templates(value, context) for value in obj)
    if isinstance(obj, str):
        if "{" not in obj:
            return obj
        safe_context = _SafeFormatDict({key: value for key, value in context.items()})
        try:
            return obj.format_map(safe_context)
        except Exception:
            return obj
    return obj


def save_config(config: dict, save_path: str):
    """保存配置到YAML文件"""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


def get_device(prefer_gpu: bool = True) -> torch.device:
    """
    获取可用的计算设备（GPU优先）
    
    Args:
        prefer_gpu: 是否优先使用GPU（默认True）
        
    Returns:
        torch.device: 计算设备
    """
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[OK] 使用GPU: {gpu_name}")
        print(f"  显存: {gpu_memory:.1f} GB")
        print(f"  CUDA版本: {torch.version.cuda}")
        
        if strict_determinism_enabled():
            # Preserve the deterministic settings established by set_seed().
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.use_deterministic_algorithms(True)
            torch.set_float32_matmul_precision("highest")
            print("[OK] 严格确定性模式: cuDNN benchmark/TF32关闭")
        else:
            # Legacy performance mode retained for non-publication diagnostics.
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
    else:
        device = torch.device('cpu')
        if prefer_gpu and not torch.cuda.is_available():
            print("[WARN] GPU不可用，使用CPU训练（速度较慢）")
        else:
            print(f"使用设备: {device}")
    
    return device


def get_gpu_memory_info():
    """获取GPU显存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return {
            'allocated_gb': allocated,
            'reserved_gb': reserved,
            'total_gb': total,
            'free_gb': total - reserved
        }
    return None


class CheckpointManager:
    """
    模型检查点管理器
    
    功能：
    - 保存和加载模型checkpoint
    - 管理最佳模型
    - 支持断点续训
    """
    
    def __init__(
        self,
        save_dir: str,
        monitor_metric: str = 'val_loss',
        mode: str = 'min',
        save_epoch_checkpoints: bool = True,
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.monitor_metric = monitor_metric
        self.mode = mode
        self.save_epoch_checkpoints = bool(save_epoch_checkpoints)
        
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.best_checkpoint_path = None
    
    def save(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        epoch: int,
        metrics: dict,
        is_best: bool = False,
        filename: Optional[str] = None
    ):
        """
        保存模型checkpoint
        
        Args:
            model: 模型实例
            optimizer: 优化器实例（可选）
            epoch: 当前epoch
            metrics: 评估指标字典
            is_best: 是否为最佳模型
            filename: 自定义文件名
        """
        explicit_filename = filename is not None
        if filename is None:
            filename = f'checkpoint_epoch_{epoch}.pth'
        
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'epoch': epoch,
            'metrics': metrics
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        if self.save_epoch_checkpoints or explicit_filename:
            save_path = self.save_dir / filename
            torch.save(checkpoint, save_path)
        
        if is_best:
            best_path = self.save_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)

            self.best_checkpoint_path = str(best_path)
            print(f"[OK] 最佳模型已保存: {best_path}")
    
    def load(self, model: torch.nn.Module, checkpoint_path: Optional[str] = None, 
             optimizer: Optional[torch.optim.Optimizer] = None, 
             load_optimizer: bool = True) -> dict:
        """
        加载模型checkpoint
        
        Returns:
            包含epoch、metrics等信息的字典
        """
        if checkpoint_path is None:
            checkpoint_path = self.best_checkpoint_path or str(self.save_dir / 'best_model.pth')
        
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint文件不存在: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and load_optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        info = {
            'epoch': checkpoint.get('epoch', 0),
            'metrics': checkpoint.get('metrics', {})
        }
        
        print(f"已加载checkpoint: {checkpoint_path}")
        print(f"  Epoch: {info['epoch']}")
        
        return info
    
    def is_better(self, current_value: float) -> bool:
        """判断当前值是否优于之前的最佳值"""
        if self.mode == 'min':
            return current_value < self.best_value
        else:
            return current_value > self.best_value
    
    def update_best(self, value: float):
        """更新最佳值"""
        self.best_value = value


class EarlyStopping:
    """
    早停机制
    
    当验证损失连续多个epoch不再改善时停止训练
    """
    
    def __init__(self, patience: int = 10, min_delta: float = 1e-4, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        
        self.counter = 0
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.early_stop = False
    
    def step(self, current_value: float) -> bool:
        """
        更新早停状态
        
        Returns:
            是否应该停止训练
        """
        if self.mode == 'min':
            improved = current_value < (self.best_value - self.min_delta)
        else:
            improved = current_value > (self.best_value + self.min_delta)
        
        if improved:
            self.best_value = current_value
            self.counter = 0
        else:
            self.counter += 1
            
            if self.counter >= self.patience:
                self.early_stop = True
                print(f"\n早停触发! 连续{self.patience}个epoch未改善")
        
        return self.early_stop


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    统计模型参数量
    
    Returns:
        {'total': 总参数数, 'trainable': 可训练参数数}
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable
    }


def format_time(seconds: float) -> str:
    """将秒数格式化为可读时间字符串"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.0f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


class AverageMeter:
    """
    运行平均值计算器
    用于跟踪训练过程中的指标
    """
    
    def __init__(self, name: str = ''):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)
    
    def __str__(self):
        return f'{self.name}: {self.avg:.6f}'


def ensure_dir(path: str):
    """确保目录存在"""
    Path(path).mkdir(parents=True, exist_ok=True)


def get_timestamp() -> str:
    """获取当前时间戳字符串"""
    from datetime import datetime
    return datetime.now().strftime('%Y%m%d_%H%M%S')
