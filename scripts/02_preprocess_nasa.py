#!/usr/bin/env python3
"""Prepare the chronological NASA source, update and evaluation splits."""

import os
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.data.nasa_loader import NASABatteryLoader
from src.features.ic_extractor import ICFeatureExtractor, SequencePreprocessor
from src.utils.utils import load_config, ensure_dir


def build_sample_metadata(config: dict, battery_id: str) -> Dict:
    """构建样本级数据源标签，供跨数据集分析和物理偏移诊断使用。"""
    dataset_info = config.get('dataset_info', {})
    battery_meta = dataset_info.get('battery_metadata', {}).get(battery_id, {})
    return {
        'dataset_source': dataset_info.get('dataset_source', 'NASA'),
        'dataset_family': dataset_info.get('dataset_family', 'NASA-PCoE'),
        'chemistry': battery_meta.get('chemistry', dataset_info.get('default_chemistry', 'unknown')),
        'operating_condition': battery_meta.get(
            'operating_condition',
            dataset_info.get('default_operating_condition', 'unknown'),
        ),
        'domain_group': battery_meta.get('domain_group', battery_id),
    }


def process_single_battery(
    battery_id: str,
    loader: NASABatteryLoader,
    ic_extractor: ICFeatureExtractor,
    seq_preprocessor: SequencePreprocessor,
    config: dict
) -> Dict:
    """
    处理单个电池的完整数据
    
    统一使用 loader.build_charge_discharge_pairs() 产生样本，
    不再手动遍历 cycles + 手动找配对 discharge capacity。
    
    Returns:
        包含所有样本和元信息的字典，或 None（跳过）
    """
    print(f"\n处理电池: {battery_id}")
    
    battery_data = loader.load_battery(battery_id)
    
    initial_capacity = loader.calculate_initial_capacity(
        battery_data,
        num_cycles=config['preprocessing']['initial_capacity']['num_cycles']
    )
    
    print(f"  初始容量: {initial_capacity:.4f} Ah")
    print(f"  总cycles: {battery_data['num_cycles']}")
    
    # 核心改动：使用 loader 的标准接口生成样本对
    pairs = loader.build_charge_discharge_pairs(battery_data, initial_capacity)
    
    if len(pairs) == 0:
        print(f"  警告: {battery_id} 没有有效的 charge-discharge 配对样本")
        return None
    
    all_samples = []
    all_ic_features = []
    failed_samples = 0
    sample_metadata = build_sample_metadata(config, battery_id)
    
    for pair in pairs:
        voltage = pair['voltage']
        current = pair['current']
        time = pair['time']
        temperature = pair.get('temperature', None)
        
        # 序列预处理
        sequence = seq_preprocessor.preprocess_sequence(voltage, current, temperature)
        
        if sequence is None:
            failed_samples += 1
            continue
        
        # IC 特征提取
        ic_features = ic_extractor.extract_ic_features(voltage, current, time)
        
        # 检查 IC 提取是否真正成功（排除 fallback 的 (0,0) 填充）
        if ic_features is None:
            failed_samples += 1
            print(f"    IC失败(None): battery={pair['battery_id']} cycle={pair['charge_cycle_index']}")
            continue
        
        if ic_features.get('extraction_failed', False):
            failed_samples += 1
            print(f"    IC失败(Fallback): battery={pair['battery_id']} cycle={pair['charge_cycle_index']} | reason={ic_features.get('failure_reason', 'unknown')}")
            # 不保存 vp1/hp1，标记为无效
            sample = {
                'battery_id': pair['battery_id'],
                'cycle_index': pair['charge_cycle_index'],
                'discharge_cycle_index': pair['discharge_cycle_index'],
                'sequence': sequence,
                'soh': pair['soh'],
                'discharge_capacity': pair['discharge_capacity'],
                'initial_capacity': initial_capacity,
                'ic_valid': False  # 显式标记 IC 无效
            }
            sample.update(sample_metadata)
            all_samples.append(sample)
            continue
        
        sample = {
            'battery_id': pair['battery_id'],
            'cycle_index': pair['charge_cycle_index'],
            'discharge_cycle_index': pair['discharge_cycle_index'],
            'sequence': sequence,
            'soh': pair['soh'],
            'discharge_capacity': pair['discharge_capacity'],
            'initial_capacity': initial_capacity,
            'ic_valid': True  # 显式标记 IC 有效
        }
        
        sample.update(sample_metadata)

        if ic_features is not None:
            sample['vp1'] = ic_features['vp1']
            sample['hp1'] = ic_features['hp1']
            all_ic_features.append({
                'battery_id': pair['battery_id'],
                'cycle_index': pair['charge_cycle_index'],
                'vp1': ic_features['vp1'],
                'hp1': ic_features['hp1'],
                'soh': pair['soh'],
                'dataset_source': sample_metadata['dataset_source'],
                'chemistry': sample_metadata['chemistry'],
                'operating_condition': sample_metadata['operating_condition'],
                'domain_group': sample_metadata['domain_group'],
            })
        
        all_samples.append(sample)
    
    # 统计 IC 有效/无效样本
    ic_valid_count = sum(1 for s in all_samples if s.get('ic_valid', False))
    ic_invalid_count = len(all_samples) - ic_valid_count
    
    print(f"  配对数: {len(pairs)} | 成功处理: {len(all_samples)} | 失败: {failed_samples}")
    print(f"  IC特征: 有效={ic_valid_count} | 无效={ic_invalid_count} | 有效率={ic_valid_count/max(len(all_samples),1)*100:.1f}%")
    
    return {
        'battery_id': battery_id,
        'samples': all_samples,
        'ic_features': all_ic_features,
        'initial_capacity': initial_capacity,
        'num_samples': len(all_samples)
    }


def split_datasets_v3(
    all_batteries_data: List[Dict],
    config: dict
) -> Dict:
    """
    最终主实验协议 v4.0
    
    域分离：
    - Task1: B0005 (前80% train / 后20% old-test) + B0006 (全量 val)
    - Task2: B0007 (按 cycle_index 时间顺序 60/20/20 train/val/holdout)
    - Final Test: B0018 (独立目标域, 完全不参与训练)
    
    Returns:
        包含三个完整metadata的字典
    """
    protocol = config.get('protocol', {})
    
    # v4.0: 新的 task1_split 配置结构
    task1_cfg = protocol.get('task1_split', {})
    task2_cfg = protocol.get('task2_split', {})
    final_test_battery = protocol.get('final_test_battery', 'B0018')
    
    task1_train_battery = task1_cfg.get('train_battery', 'B0005')
    task1_train_ratio = task1_cfg.get('train_ratio', 0.8)
    task1_old_test_ratio = task1_cfg.get('old_test_ratio', 0.2)
    task1_val_battery = task1_cfg.get('val_battery', 'B0006')
    
    task2_battery = task2_cfg.get('incremental_battery', 'B0007')
    task2_split = {
        'train_ratio': task2_cfg.get('train_ratio', 0.6),
        'val_ratio': task2_cfg.get('val_ratio', 0.2),
        'holdout_ratio': task2_cfg.get('holdout_ratio', 0.2)
    }
    
    print("\n" + "=" * 60)
    print("最终主实验数据协议 v4.0")
    print("=" * 60)
    print(f"\n电池角色分配:")
    print(f"  Task1 Train:     {task1_train_battery} (前{task1_train_ratio*100:.0f}% by cycle_index)")
    print(f"  Task1 Old-Test:  {task1_train_battery} (后{task1_old_test_ratio*100:.0f}% by cycle_index)")
    print(f"  Task1 Val:       {task1_val_battery} (全量, cross-domain)")
    print(f"  Task2 Domain:    {task2_battery} (增量学习目标, 60/20/20)")
    print(f"  Final Test:      {final_test_battery} (独立目标域, 不参与训练)")
    
    # 收集所有样本并按battery_id分组
    battery_samples = {}
    battery_ic_features = {}
    
    for bat_data in all_batteries_data:
        bid = bat_data['battery_id']
        battery_samples[bid] = bat_data['samples']
        battery_ic_features[bid] = bat_data['ic_features']
    
    def filter_ic_by_dataframe(df, ic_df):
        if ic_df is None or len(ic_df) == 0 or len(df) == 0:
            return pd.DataFrame()
        keys = set(zip(df['battery_id'], df['cycle_index']))
        mask = [(row['battery_id'], row['cycle_index']) in keys 
                for _, row in ic_df.iterrows()]
        return ic_df.loc[mask].copy() if any(mask) else pd.DataFrame()
    
    # ========== Task1 数据集 (B0005 80/20 + B0006 全量 val) ==========
    task1_train_samples = []
    task1_old_test_samples = []
    task1_val_samples = []
    
    task1_train_ic_list = []
    task1_old_test_ic_list = []
    task1_val_ic_list = []
    
    for bid in [task1_train_battery]:
        if bid not in battery_samples:
            continue
        samples = battery_samples[bid]
        ic_list = battery_ic_features.get(bid, [])
        
        df = pd.DataFrame(samples)
        ic_df = pd.DataFrame(ic_list) if ic_list else pd.DataFrame()
        
        if len(df) > 0:
            sorted_df = df.sort_values('cycle_index').reset_index(drop=True)
            n_total = len(sorted_df)
            n_train = int(n_total * task1_train_ratio)
            
            train_df = sorted_df.iloc[:n_train].copy().reset_index(drop=True)
            old_test_df = sorted_df.iloc[n_train:].copy().reset_index(drop=True)
            
            task1_train_samples.extend(train_df.to_dict('records'))
            task1_old_test_samples.extend(old_test_df.to_dict('records'))
            
            task1_train_ic_list.append(filter_ic_by_dataframe(train_df, ic_df))
            task1_old_test_ic_list.append(filter_ic_by_dataframe(old_test_df, ic_df))
    
    for bid in [task1_val_battery]:
        if bid in battery_samples:
            task1_val_samples.extend(battery_samples[bid])
        if bid in battery_ic_features:
            task1_val_ic_list.append(pd.DataFrame(battery_ic_features[bid]))
    
    task1_train_df = pd.DataFrame(task1_train_samples)
    task1_old_test_df = pd.DataFrame(task1_old_test_samples)
    task1_val_df = pd.DataFrame(task1_val_samples)
    
    task1_train_ic = pd.concat(task1_train_ic_list, ignore_index=True) if task1_train_ic_list else pd.DataFrame()
    task1_old_test_ic = pd.concat(task1_old_test_ic_list, ignore_index=True) if task1_old_test_ic_list else pd.DataFrame()
    task1_val_ic = pd.concat(task1_val_ic_list, ignore_index=True) if task1_val_ic_list else pd.DataFrame()
    
    # ========== Task2 数据集 (B0007 时间顺序切分) ==========
    task2_samples = battery_samples.get(task2_battery, [])
    task2_ic_list = battery_ic_features.get(task2_battery, [])
    
    task2_df = pd.DataFrame(task2_samples)
    task2_ic_df = pd.DataFrame(task2_ic_list) if task2_ic_list else pd.DataFrame()
    
    if len(task2_df) > 0:
        task2_sorted = task2_df.sort_values('cycle_index').reset_index(drop=True)
        n_total = len(task2_sorted)
        
        n_train = int(n_total * task2_split['train_ratio'])
        n_val = int(n_total * task2_split['val_ratio'])
        n_holdout = n_total - n_train - n_val
        
        if n_holdout <= 0:
            print(f"  [WARN] {task2_battery} 样本数不足 ({n_total})，调整划分比例")
            n_train = max(1, n_total // 2)
            n_val = max(0, (n_total - n_train) // 2)
            n_holdout = n_total - n_train - n_val
        
        task2_train_df = task2_sorted.iloc[:n_train].copy().reset_index(drop=True)
        task2_val_df = task2_sorted.iloc[n_train:n_train+n_val].copy().reset_index(drop=True)
        task2_holdout_df = task2_sorted.iloc[n_train+n_val:].copy().reset_index(drop=True)
        
        task2_train_ic = filter_ic_by_dataframe(task2_train_df, task2_ic_df)
        task2_val_ic = filter_ic_by_dataframe(task2_val_df, task2_ic_df)
        task2_holdout_ic = filter_ic_by_dataframe(task2_holdout_df, task2_ic_df)
    else:
        print(f"  [WARN] {task2_battery} 无有效样本！")
        task2_train_df = pd.DataFrame()
        task2_val_df = pd.DataFrame()
        task2_holdout_df = pd.DataFrame()
        task2_train_ic = pd.DataFrame()
        task2_val_ic = pd.DataFrame()
        task2_holdout_ic = pd.DataFrame()
    
    # ========== Final Test 数据集 (B0018 全量) ==========
    final_test_samples = battery_samples.get(final_test_battery, [])
    final_test_ic_list = battery_ic_features.get(final_test_battery, [])
    
    final_test_df = pd.DataFrame(final_test_samples)
    final_test_ic_df = pd.DataFrame(final_test_ic_list) if final_test_ic_list else pd.DataFrame()
    
    # ========== 统计输出 ==========
    print(f"\n" + "-" * 60)
    print("数据集统计:")
    print("-" * 60)
    print(f"\n[Task1 基础域]")
    print(f"  Train ({task1_train_battery} 前{task1_train_ratio*100:.0f}%): {len(task1_train_df)} 样本 | IC有效: {sum(task1_train_df['ic_valid']) if len(task1_train_df) > 0 else 0}")
    print(f"  Old-Test ({task1_train_battery} 后{task1_old_test_ratio*100:.0f}%): {len(task1_old_test_df)} 样本 | IC有效: {sum(task1_old_test_df['ic_valid']) if len(task1_old_test_df) > 0 else 0}")
    print(f"  Val   ({task1_val_battery} 全量): {len(task1_val_df)} 样本 | IC有效: {sum(task1_val_df['ic_valid']) if len(task1_val_df) > 0 else 0}")
    
    print(f"\n[Task2 增量域 - {task2_battery}]")
    print(f"  总样本数: {len(task2_df)}")
    print(f"  Incremental Train (前{task2_split['train_ratio']*100:.0f}%): {len(task2_train_df)} 样本")
    print(f"  Clean Val       (中{task2_split['val_ratio']*100:.0f}%):  {len(task2_val_df)} 样本")
    print(f"  Holdout         (后{task2_split['holdout_ratio']*100:.0f}%): {len(task2_holdout_df)} 样本")
    
    print(f"\n[Final Test 独立目标域 - {final_test_battery}]")
    print(f"  Total: {len(final_test_df)} 样本 | IC有效: {sum(final_test_df['ic_valid']) if len(final_test_df) > 0 else 0}")
    print(f"  [OK] {final_test_battery} 将完全不参与任何训练过程")
    
    return {
        'task1': {
            'train': task1_train_df,
            'val': task1_val_df,
            'test_old': task1_old_test_df,
            'ic_features': {
                'train': task1_train_ic,
                'val': task1_val_ic,
                'test_old': task1_old_test_ic
            }
        },
        'task2': {
            'train': task2_train_df,
            'val': task2_val_df,
            'holdout': task2_holdout_df,
            'ic_features': {
                'train': task2_train_ic,
                'val': task2_val_ic,
                'holdout': task2_holdout_ic
            }
        },
        'final_test': {
            'test_clean': final_test_df,
            'ic_features': {
                'test_clean': final_test_ic_df
            }
        }
    }


def main():
    print("=" * 60)
    print("NASA数据预处理 - 最终主实验协议 v4.0")
    print("=" * 60)
    
    config_path = Path(__file__).parent.parent / 'configs' / 'data' / 'nasa_preprocess.yaml'
    config = load_config(str(config_path))
    
    processed_dir = Path(config['data']['processed_data_dir'])
    ensure_dir(str(processed_dir))
    
    loader = NASABatteryLoader(config)
    ic_extractor = ICFeatureExtractor(config)
    seq_preprocessor = SequencePreprocessor(config)
    
    all_batteries_data = []
    
    for battery_id in config['data']['battery_ids']:
        result = process_single_battery(
            battery_id, loader, ic_extractor, seq_preprocessor, config
        )
        
        if result is not None:
            all_batteries_data.append(result)
    
    total_samples = sum(bd['num_samples'] for bd in all_batteries_data)
    total_ic = sum(len(bd['ic_features']) for bd in all_batteries_data)
    
    if total_samples == 0:
        print("\n错误: 没有成功处理任何样本！")
        return 1
    
    print(f"\n总计处理: {total_samples} 个样本 | IC特征: {total_ic} 条")
    
    # 使用新的 v3.0 协议进行数据集划分
    datasets = split_datasets_v3(all_batteries_data, config)
    
    # 记录归一化参数
    preprocess_cfg = config.get('preprocessing', {})
    norm_cfg = preprocess_cfg.get('normalization', {})
    seq_preprocess_cfg = preprocess_cfg.get('sequence', preprocess_cfg)
    
    norm_params = {
        'sequence_length': seq_preprocess_cfg.get('sequence_length', 100),
        'voltage_window': seq_preprocess_cfg.get('voltage_window', {'min': 3.6, 'max': 4.0}),
        'voltage_range': norm_cfg.get('voltage_range', {'min': 3.6, 'max': 4.0}),
        'current_range': norm_cfg.get('current_range', {'min': -2.0, 'max': 2.0}),
        'temperature_fill_value': norm_cfg.get('temperature_fill_value', 0.5)
    }
    
    # ========== 保存 Task1 元数据 (v4.0: 含 test_old) ==========
    task1_metadata = {
        'train': datasets['task1']['train'],
        'val': datasets['task1']['val'],
        'test_old': datasets['task1']['test_old'],
        'test': pd.DataFrame(),
        'ic_features': {
            'train': datasets['task1']['ic_features']['train'],
            'val': datasets['task1']['ic_features']['val'],
            'test_old': datasets['task1']['ic_features']['test_old'],
            'test': pd.DataFrame()
        },
        'feature_columns': ['sequence'],
        'norm_params': norm_params,
        'config': config,
        'dataset_source': config.get('dataset_info', {}).get('dataset_source', 'NASA'),
        'dataset_family': config.get('dataset_info', {}).get('dataset_family', 'NASA-PCoE'),
        'battery_metadata': config.get('dataset_info', {}).get('battery_metadata', {}),
        '_protocol_version': '4.0',
        '_domain': 'task1_base',
        '_task1_train_battery': config.get('protocol', {}).get('task1_split', {}).get('train_battery', 'B0005'),
        '_task1_val_battery': config.get('protocol', {}).get('task1_split', {}).get('val_battery', 'B0006')
    }
    
    task1_path = processed_dir / 'metadata_task1.pkl'
    with open(task1_path, 'wb') as f:
        pickle.dump(task1_metadata, f)
    print(f"\n[OK] Task1元数据已保存至: {task1_path}")
    
    # ========== 保存 Task2 Clean 元数据 ==========
    task2_metadata = {
        'train': datasets['task2']['train'],
        'val': datasets['task2']['val'],
        'holdout': datasets['task2']['holdout'],
        'test': pd.DataFrame(),
        'ic_features': {
            'train': datasets['task2']['ic_features']['train'],
            'val': datasets['task2']['ic_features']['val'],
            'holdout': datasets['task2']['ic_features']['holdout'],
            'test': pd.DataFrame()
        },
        'feature_columns': ['sequence'],
        'norm_params': norm_params,
        'config': config,
        'dataset_source': config.get('dataset_info', {}).get('dataset_source', 'NASA'),
        'dataset_family': config.get('dataset_info', {}).get('dataset_family', 'NASA-PCoE'),
        'battery_metadata': config.get('dataset_info', {}).get('battery_metadata', {}),
        '_protocol_version': '4.0',
        '_domain': 'task2_incremental',
        '_incremental_battery': config.get('protocol', {}).get('task2_split', {}).get('incremental_battery', 'B0007')
    }
    
    task2_path = processed_dir / 'metadata_task2_clean.pkl'
    with open(task2_path, 'wb') as f:
        pickle.dump(task2_metadata, f)
    print(f"[OK] Task2 Clean元数据已保存至: {task2_path}")
    
    # ========== 保存 Final Test 元数据 ==========
    final_test_metadata = {
        'test_clean': datasets['final_test']['test_clean'],
        'train': pd.DataFrame(),
        'val': pd.DataFrame(),
        'test': pd.DataFrame(),
        'ic_features': {
            'test_clean': datasets['final_test']['ic_features']['test_clean'],
            'train': pd.DataFrame(),
            'val': pd.DataFrame(),
            'test': pd.DataFrame()
        },
        'feature_columns': ['sequence'],
        'norm_params': norm_params,
        'config': config,
        'dataset_source': config.get('dataset_info', {}).get('dataset_source', 'NASA'),
        'dataset_family': config.get('dataset_info', {}).get('dataset_family', 'NASA-PCoE'),
        'battery_metadata': config.get('dataset_info', {}).get('battery_metadata', {}),
        '_protocol_version': '4.0',
        '_domain': 'final_test_independent',
        '_final_test_battery': config.get('protocol', {}).get('final_test_battery', 'B0018')
    }
    
    final_test_path = processed_dir / 'metadata_final_test.pkl'
    with open(final_test_path, 'wb') as f:
        pickle.dump(final_test_metadata, f)
    print(f"[OK] Final Test元数据已保存至: {final_test_path}")
    
    # ========== 输出最终总结 ==========
    print("\n" + "=" * 60)
    print("预处理完成！最终主实验协议 v4.0")
    print("=" * 60)
    print(f"\n生成的元数据文件:")
    print(f"  1. metadata_task1.pkl      - Task1 基础域 (B0005前80% train + B0006 val + B0005后20% old-test)")
    print(f"  2. metadata_task2_clean.pkl - Task2 增量域 (B0007 按 60/20/20 切分)")
    print(f"  3. metadata_final_test.pkl  - Final Test 独立域 (B0018 全量)")
    print(f"\n下游脚本使用说明:")
    print(f"  03_train_task1_baseline.py => 使用 metadata_task1.pkl (train + val)")
    print(f"  04_build_task2_poison.py   => 使用 metadata_task2_clean.pkl + metadata_final_test.pkl")
    print(f"  05/06_incremental_*.py     => 使用 04 生成的 poisoned metadata")
    print(f"  07_evaluate.py             => 使用 metadata_final_test.pkl (final test) + metadata_task1.pkl (old-task retention)")
    
    return 0


if __name__ == '__main__':
    exit(main())
