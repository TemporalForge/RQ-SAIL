#!/usr/bin/env python3
"""Train the source-domain SOH predictor."""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))

from src.models.modern_tcn import ModernTCN
from src.models.physics_teacher import PhysicsTeacherMLP
from src.data.dataset import BatteryDataModule, BatteryDataset
from src.continual.validation_mse import MSECheckpointSelection, evaluate_validation_mse
from src.utils.utils import (
    CheckpointManager,
    get_device,
    load_config,
    resolve_config_templates,
    set_seed,
)


def parse_args():
    """解析命令行参数，允许复用同一训练入口加载不同 Task1 配置。"""

    default_config = Path(__file__).parent.parent / 'configs' / 'train' / 'task1_baseline.yaml'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config',
        type=str,
        default=str(default_config),
        help='Path to the Task1 baseline YAML config.',
    )
    parser.add_argument(
        '--seed-override',
        type=int,
        default=None,
        help='Override experiment.seed before resolving path templates.',
    )
    return parser.parse_args()


def count_parameters(model):
    """统计模型参数量（定义在 main 前面，避免 NameError）"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable}


def _safe_battery_list(battery_ids) -> list:
    """统一将 battery_ids 转为 list（与 incremental_trainer.py 一致）"""
    if isinstance(battery_ids, torch.Tensor):
        return battery_ids.tolist()
    return list(battery_ids)


def _compute_monotonicity_loss(predictions, battery_ids, cycle_indices=None, mono_margin=0.005):
    """
    计算单调性损失（修复版：按 cycle_index 排序后计算）
    
    同一个电池的多个样本，预测值应随 cycle 递减（SOH 衰减）
    
    关键修复：
    - 必须按 cycle_index 排序后，再计算相邻样本的差值
    - 只对真实相邻的 cycle 对计算约束，而非 batch 中的随机相邻
    
    Args:
        predictions: 模型预测值 [B]
        battery_ids: 电池ID列表 [B]
        cycle_indices: 循环索引列表 [B]（可选，但强烈推荐提供）
        mono_margin: 允许的正向偏差阈值
    """
    try:
        battery_list = _safe_battery_list(battery_ids)
        
        if len(battery_list) < 2:
            return None
        
        mono_losses = []
        
        seen_batteries = set()
        for i, bid in enumerate(battery_list):
            if bid in seen_batteries:
                continue
            seen_batteries.add(bid)
            
            # 收集该电池在 batch 中的所有位置
            indices = [j for j, b in enumerate(battery_list) if b == bid]
            if len(indices) < 2:
                continue
            
            pred_battery = predictions[indices]
            
            # 关键修复：按 cycle_index 排序
            if cycle_indices is not None:
                try:
                    cycle_list = [cycle_indices[j] for j in indices]
                    # 按 cycle_index 升序排序
                    sorted_pairs = sorted(zip(cycle_list, range(len(indices))), key=lambda x: x[0])
                    sorted_local_indices = [idx for _, idx in sorted_pairs]
                    pred_battery = pred_battery[sorted_local_indices]
                except Exception as e:
                    print(f"  [警告] 单调性损失排序失败: {e}，使用原始顺序")
            
            if len(pred_battery) > 1:
                # 计算排序后相邻样本的差值（应该是负数或小的正数）
                diffs = pred_battery[1:] - pred_battery[:-1]
                mono_loss = torch.relu(diffs + mono_margin).mean()
                mono_losses.append(mono_loss)
        
        if len(mono_losses) == 0:
            return None
        
        return torch.stack(mono_losses).mean()
        
    except Exception as e:
        print(f"  [警告] 单调性损失计算异常: {e}")
        return None


def train_physics_teacher(
    teacher_model: nn.Module,
    ic_features_df,
    config: dict,
    device: torch.device
):
    """
    训练物理教师模型
    
    关键修正：
    - 接收 ic_features_df (DataFrame)，不再用切片式标签对齐
    - 显式按 vp1/hp1 成功提取的样本筛选，保证特征和标签一一对应
    """
    pt_config = config.get('physics_teacher', {})
    epochs = pt_config.get('epochs', 100)
    lr = pt_config.get('lr', 1e-3)
    
    optimizer = torch.optim.Adam(teacher_model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # 只取成功提取了IC特征的样本（vp1 和 hp1 都非空且非 (0,0) 填充）
    valid_ic = ic_features_df.dropna(subset=['vp1', 'hp1'])
    
    # 额外过滤：排除 ic_valid=False 或 extraction_failed=True 的样本
    if 'ic_valid' in valid_ic.columns:
        valid_ic = valid_ic[valid_ic['ic_valid'] == True]
    if 'extraction_failed' in valid_ic.columns:
        valid_ic = valid_ic[valid_ic['extraction_failed'] != True]
    
    # 排除明显的 (0,0) 填充值
    if len(valid_ic) > 0:
        mask_not_zero = ~((abs(valid_ic['vp1']) < 1e-10) & (abs(valid_ic['hp1']) < 1e-10))
        valid_ic = valid_ic[mask_not_zero]
    
    if len(valid_ic) == 0:
        print("  [WARN] 没有有效的IC特征样本，跳过物理教师训练")
        return teacher_model
    
    ic_feat_array = valid_ic[['vp1', 'hp1']].values.astype(np.float32)
    soh_labels = valid_ic['soh'].values.astype(np.float32)
    
    print(f"  物理教师训练样本数: {len(ic_feat_array)} (原始 {len(ic_features_df)}, 有效 {len(valid_ic)})")
    
    ic_tensor = torch.tensor(ic_feat_array).to(device)
    soh_tensor = torch.tensor(soh_labels).unsqueeze(1).to(device)
    
    dataset = torch.utils.data.TensorDataset(ic_tensor, soh_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    
    print("\n训练物理教师模型...")
    
    for epoch in range(1, epochs + 1):
        teacher_model.train()
        total_loss = 0.0
        
        for batch_ic, batch_soh in loader:
            optimizer.zero_grad()
            outputs = teacher_model(batch_ic)
            loss = criterion(outputs, batch_soh)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if epoch % 20 == 0:
            print(f"  Epoch {epoch}/{epochs}, Loss: {total_loss/len(loader):.6f}")
    
    if pt_config.get('freeze_after_training', True):
        teacher_model.freeze()
    
    return teacher_model


def train_main_model(
    model: ModernTCN,
    physics_teacher: PhysicsTeacherMLP,
    train_loader,
    val_loader,
    config: dict,
    device: torch.device,
    ckpt_manager: CheckpointManager
):
    """训练主模型（含物理一致性损失 + 单调性损失）"""
    train_config = config.get('training', {})
    epochs = train_config.get('epochs', 100)
    
    opt_config = train_config.get('optimizer', {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt_config.get('lr', 1e-3),
        weight_decay=opt_config.get('weight_decay', 1e-4)
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    
    criterion = nn.MSELoss()
    
    loss_config = train_config.get('loss', {})
    lambda_phys = loss_config.get('lambda_phys', 0.1)
    lambda_mono = loss_config.get('lambda_mono', 0.1)
    mono_margin = loss_config.get('mono_margin', 0.005)
    
    selection = MSECheckpointSelection(ckpt_manager.save_dir / "best_model.pth")
    
    print(f"\n开始训练主模型 (Epochs={epochs})...")
    print(f"  损失配置: lambda_phys={lambda_phys:.4f} | lambda_mono={lambda_mono:.4f} | mono_margin={mono_margin:.4f}")
    if lambda_mono > 0:
        print(f"  [OK] 单调性损失: 已启用（按 cycle_index 排序后计算）")
    else:
        print(f"  [WARN] 单调性损失: 已禁用（lambda_mono=0）")
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            features = batch['features'].to(device)
            labels = batch['label'].to(device).squeeze(-1)
            
            optimizer.zero_grad()
            
            outputs = model(features).squeeze(-1)
            
            loss_data = criterion(outputs, labels)
            
            loss_total = loss_data
            
            # 只对 IC 有效的样本使用物理教师（避免 (0,0) 污染）
            if 'ic_features' in batch and 'ic_valid' in batch and physics_teacher is not None:
                ic_valid_mask = batch['ic_valid'].to(device)
                
                if ic_valid_mask.any():
                    ic_feat = batch['ic_features'].to(device)
                    
                    with torch.no_grad():
                        phys_out = physics_teacher(ic_feat).squeeze(-1)
                    
                    # 只对有效样本计算物理损失
                    loss_phys = criterion(outputs[ic_valid_mask], phys_out[ic_valid_mask])
                    loss_total = loss_total + lambda_phys * loss_phys
                
                # 使用修复后的单调性损失逻辑（按 cycle_index 排序）
                loss_mono = _compute_monotonicity_loss(
                    outputs, batch['battery_id'], batch['cycle_index'], mono_margin
                )
                if loss_mono is not None:
                    loss_total = loss_total + lambda_mono * loss_mono
            
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_losses.append(loss_total.item())
        
        scheduler.step()
        
        scores = evaluate_validation_mse(model, val_loader, device)
        train_loss = np.mean(train_losses)
        val_loss = scores.record_mean
        is_best = val_loss < selection.best
        metrics = {
            "train_loss": train_loss,
            "val_loss": val_loss,
            "validation_record_mse": scores.record_mean,
            "validation_batch_mse": scores.batch_mean,
        }
        selection.update(
            epoch,
            scores,
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metrics": metrics,
            },
        )
        ckpt_manager.best_checkpoint_path = str(selection.path)
        if epoch % 10 == 0 or is_best:
            print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
                  f" {'[BEST]' if is_best else ''}")
        
        ckpt_manager.save(model, optimizer, epoch, metrics)
    
    return selection.best


def main():
    args = parse_args()
    print("=" * 60)
    print("Task1 基线模型训练 - v4.0 最终主实验协议")
    print("=" * 60)
    print(f"Config: {args.config}")

    config = load_config(args.config)
    if args.seed_override is not None:
        config.setdefault('experiment', {})
        config['experiment']['seed'] = int(args.seed_override)

    seed = int(config.get('experiment', {}).get('seed', 42))
    config = resolve_config_templates(config, {'seed': seed, 'experiment_seed': seed})
    set_seed(seed)
    
    # GPU优先
    device = get_device(prefer_gpu=True)
    
    data_module = BatteryDataModule(config)
    data_module.load_processed_data(task='task1')
    
    # v4.0: 打印 Task1 划分信息
    proto_ver = data_module.train_data.get('_protocol_version', '?') if hasattr(data_module.train_data, 'get') else '?'
    if data_module.test_old_data is not None and len(data_module.test_old_data) > 0:
        print(f"\n[协议 v{proto_ver}] Task1 数据划分:")
        print(f"  Train (B0005 前80%): {len(data_module.train_data)} 样本")
        print(f"  Val   (B0006 全量):  {len(data_module.val_data)} 样本")
        print(f"  Old-Test (B0005 后20%): {len(data_module.test_old_data)} 样本 (用于07 forgetting评估)")
        print(f"  [OK] test_old 不参与训练，仅用于后续 retention 评估")
    
    train_loader, val_loader, _ = data_module.get_dataloaders()
    
    model_config_path = config['model'].get('config_path', 
                                           str(Path(__file__).parent.parent / 'configs' / 'model' / 'modern_tcn.yaml'))
    model_config = load_config(model_config_path)
    
    model = ModernTCN(model_config).to(device)
    if hasattr(model, 'get_config_summary'):
        print("\n[ModernTCN 配置]")
        for key, value in model.get_config_summary().items():
            print(f"  {key}: {value}")
    
    param_info = count_parameters(model)
    print(f"\n主模型参数量:")
    print(f"  总计: {param_info['total']:,}")
    print(f"  可训练: {param_info['trainable']:,}")
    
    physics_teacher = PhysicsTeacherMLP(model_config).to(device)
    if hasattr(physics_teacher, 'get_config_summary'):
        print("\n[PhysicsTeacher 配置]")
        for key, value in physics_teacher.get_config_summary().items():
            print(f"  {key}: {value}")
    
    # 关键修正：直接传 DataFrame，内部做 dropna 对齐
    ic_features_df = data_module.ic_features_train
    
    if ic_features_df is not None and len(ic_features_df) > 0:
        physics_teacher = train_physics_teacher(
            physics_teacher, ic_features_df, config, device
        )
    else:
        print("\n[WARN] 无IC特征数据，跳过物理教师训练")
    
    ckpt_dir = config.get('checkpoint', {}).get('save_dir', 'results/ckpts/task1_baseline')
    checkpoint_config = config.get('checkpoint', {})
    ckpt_manager = CheckpointManager(
        ckpt_dir,
        monitor_metric=checkpoint_config.get('monitor_metric', 'val_loss'),
        mode=checkpoint_config.get('mode', 'min'),
        save_epoch_checkpoints=not bool(
            checkpoint_config.get('save_best_only', False)
        ),
    )
    
    best_val_loss = train_main_model(
        model, physics_teacher, train_loader, val_loader,
        config, device, ckpt_manager
    )
    
    pt_ckpt_path = Path(ckpt_dir) / 'best_physics_teacher.pth'
    torch.save({
        'model_state_dict': physics_teacher.state_dict(),
        'config': model_config.get('physics_teacher', {})
    }, pt_ckpt_path)
    print(f"物理教师模型已保存至: {pt_ckpt_path}")
    
    print("\n" + "=" * 60)
    print("Task1 训练完成!")
    print(f"最佳验证损失: {best_val_loss:.6f}")
    if data_module.test_old_data is not None and len(data_module.test_old_data) > 0:
        print(f"Old-Test 样本: {len(data_module.test_old_data)} (将在07中用于forgetting评估)")
    print("=" * 60)
    
    return 0


if __name__ == '__main__':
    exit(main())
