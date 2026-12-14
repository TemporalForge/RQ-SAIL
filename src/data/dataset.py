"""
电池SOH预测数据集
PyTorch数据集，包含预处理、归一化和训练/验证/测试划分

核心设计：
- ic_features 必须按 (battery_id, cycle_index) 主键 join，禁止按行号对齐
- sequence 特征直接取 ndarray，不走通用 .values 路径
- get_ic_features_for_training() 只返回 vp1/hp1 数值列
"""

import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class BatteryDataset(Dataset):
    """
    电池SOH预测数据集
    
    功能：
    - 加载预处理后的数据
    - 提供归一化的时序特征和SOH标签
    - IC特征按 (battery_id, cycle_index) 主键严格对齐
    
    关键约束：
    - all_samples（主表）和 ic_features（副表）长度可能不一致
    - 禁止用 idx 行号做跨表关联，必须用主键
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        feature_columns: List[str],
        label_column: str = 'soh',
        transform: Optional[callable] = None,
        ic_features: Optional[pd.DataFrame] = None
    ):
        """
        Args:
            data: 包含特征和标签的DataFrame（主表，每行一个样本）
            feature_columns: 特征列名列表
            label_column: 标签列名
            transform: 可选的数据变换函数
            ic_features: IC特征DataFrame（副表，含 battery_id/cycle_index/vp1/hp1）
        """
        self.data = data.reset_index(drop=True)
        self.feature_columns = feature_columns
        self.label_column = label_column
        self.transform = transform
        
        # 核心：构建 (battery_id, cycle_index) -> [vp1, hp1] 的索引映射
        # 这样每个样本按自己的主键去查IC特征，不依赖行号
        self.ic_feature_map = None
        if ic_features is not None and len(ic_features) > 0:
            self.ic_feature_map = {}
            for _, row in ic_features.iterrows():
                bid = str(row.get('battery_id', ''))
                cidx = int(row.get('cycle_index', -1))
                if cidx < 0:
                    continue
                
                # 检查 IC 是否有效（排除 (0,0) 填充）
                ic_valid = row.get('ic_valid', True)
                extraction_failed = row.get('extraction_failed', False)
                
                if not ic_valid or extraction_failed:
                    continue
                
                vp1 = row.get('vp1')
                hp1 = row.get('hp1')
                
                # 额外检查：排除明显的 (0,0) 填充值
                if pd.notna(vp1) and pd.notna(hp1):
                    vp1_val = float(vp1)
                    hp1_val = float(hp1)
                    
                    # 如果 vp1 和 hp1 同时为 0，视为无效
                    if abs(vp1_val) < 1e-10 and abs(hp1_val) < 1e-10:
                        continue
                    
                    key = (bid, cidx)
                    self.ic_feature_map[key] = np.array(
                        [vp1_val, hp1_val], dtype=np.float32
                    )
            
            print(f"  BatteryDataset: 已构建IC特征映射 {len(self.ic_feature_map)} 条 (过滤了无效IC)")
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # 显式取 sequence（它是预处理好的二维 ndarray，形状 (T, C)）
        sequence = row['sequence']
        
        if not isinstance(sequence, np.ndarray):
            raise TypeError(
                f"sample[{idx}] 的 'sequence' 不是 ndarray，而是 {type(sequence)}。"
                "请检查预处理脚本是否正确保存了序列数据。"
            )
        if sequence.ndim != 2:
            raise ValueError(
                f"sample[{idx}] 的 'sequence' 形状为 {sequence.shape}，期望二维 (T, C)。"
                "请检查预处理脚本的 SequencePreprocessor 输出。"
            )
        
        features_tensor = torch.tensor(sequence, dtype=torch.float32)
        
        label = torch.tensor([row[self.label_column]], dtype=torch.float32)
        
        sample = {
            'features': features_tensor,
            'label': label,
            'soh': label,
            'battery_id': str(row.get('battery_id', 'unknown')),
            'cycle_index': int(row.get('cycle_index', 0))
        }

        if 'repaired_sequence' in self.data.columns:
            repaired_sequence = row.get('repaired_sequence')
            if not isinstance(repaired_sequence, np.ndarray):
                raise TypeError(
                    f"sample[{idx}] repaired_sequence must be ndarray, "
                    f"got {type(repaired_sequence)}"
                )
            if repaired_sequence.shape != sequence.shape:
                raise ValueError(
                    f"sample[{idx}] repaired_sequence shape "
                    f"{repaired_sequence.shape} != sequence shape {sequence.shape}"
                )
            sample['repaired_features'] = torch.tensor(
                repaired_sequence, dtype=torch.float32
            )
            sample['repair_valid'] = torch.tensor(
                bool(row.get('repair_valid', False)), dtype=torch.bool
            )
        
        if 'poison_mask' in self.data.columns:
            pm = row.get('poison_mask', 0)
            sample['poison_mask'] = torch.tensor(int(pm), dtype=torch.int64)

        if 'trusted_support' in self.data.columns:
            sample['trusted_support'] = torch.tensor(
                bool(row.get('trusted_support', False)), dtype=torch.bool
            )
        if 'counterfactual_support' in self.data.columns:
            sample['counterfactual_support'] = torch.tensor(
                bool(row.get('counterfactual_support', False)), dtype=torch.bool
            )
        
        # 按 (battery_id, cycle_index) 主键查找IC特征
        if self.ic_feature_map is not None:
            key = (sample['battery_id'], sample['cycle_index'])
            if key in self.ic_feature_map:
                ic_array = self.ic_feature_map[key]
                sample['ic_valid'] = torch.tensor(True, dtype=torch.bool)
            else:
                # 始终返回同形状占位向量，避免 DataLoader 因 key 缺失而无法拼 batch
                ic_array = np.zeros(2, dtype=np.float32)
                sample['ic_valid'] = torch.tensor(False, dtype=torch.bool)
            sample['ic_features'] = torch.tensor(ic_array, dtype=torch.float32)

        if 'ic_valid' not in sample:
            # 如果没有IC特征映射，默认标记为无效
            sample['ic_valid'] = torch.tensor(False, dtype=torch.bool)
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample


class BatteryDataModule:
    """
    数据管理模块
    
    功能：
    - 管理数据的加载、划分、归一化
    - 提供训练/验证/测试DataLoader
    - 保存和加载数据元信息
    """
    
    def __init__(self, config: dict):
        self.config = config
        data_config = config.get('data', {})
        
        # 兼容两种键名：processed_data_dir（标准）和 processed_dir（旧版/简化版）
        self.processed_dir = Path(
            data_config.get('processed_data_dir') or data_config.get('processed_dir', 'data/processed')
        )
        
        self.batch_size = data_config.get('batch_size', 32)
        self.val_ratio = config.get('train_val_test_split', {}).get('val_ratio', 0.1)
        self.test_ratio = config.get('train_val_test_split', {}).get('test_ratio', 0.2)
        
        self.train_data = None
        self.val_data = None
        self.test_data = None
        self.test_old_data = None
        self.ic_features_train = None
        self.ic_features_val = None
        self.ic_features_test = None
        self.ic_features_test_old = None
        self.attack_info = {}
        
        self.norm_params = {}

    @staticmethod
    def _ensure_dataframe(data):
        """Return an empty DataFrame when metadata omits an optional split."""
        if data is None:
            return pd.DataFrame()
        if isinstance(data, pd.DataFrame):
            return data
        return pd.DataFrame(data)
        
    def load_processed_data(self, task: str = None):
        """加载预处理后的数据"""
        metadata_path = self.processed_dir / f'metadata_{task}.pkl' if task else self.processed_dir / 'metadata.pkl'
        
        if not metadata_path.exists():
            raise FileNotFoundError(f"未找到元数据文件，请先运行预处理脚本: {metadata_path}")
        
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        # `metadata_final_test.pkl` 只有 test_clean，不应强依赖 train/val。
        self.train_data = self._ensure_dataframe(metadata.get('train'))
        self.val_data = self._ensure_dataframe(metadata.get('val'))
        
        # v4.0: 优先使用 test_old (Task1 old-task for forgetting evaluation)
        self.test_old_data = self._ensure_dataframe(metadata.get('test_old'))
        
        # 兼容: test_clean (final_test metadata) > test (旧格式)
        self.test_data = self._ensure_dataframe(
            metadata.get('test_clean', metadata.get('test'))
        )
        
        self.norm_params = metadata.get('norm_params', {})
        self.feature_columns = metadata.get('feature_columns', [])
        self.attack_info = metadata.get('attack_info', {}) or {}
        
        if 'ic_features' in metadata:
            ic_feat = metadata['ic_features']
            self.ic_features_train = ic_feat.get('train')
            self.ic_features_val = ic_feat.get('val')
            
            # v4.0: test_old IC特征
            self.ic_features_test_old = ic_feat.get('test_old')
            
            # 兼容: test_clean > test
            self.ic_features_test = ic_feat.get('test_clean', ic_feat.get('test'))
        else:
            self.ic_features_train = None
            self.ic_features_val = None
            self.ic_features_test_old = None
            self.ic_features_test = None
            
        print(f"已加载数据:")
        print(f"  训练集: {len(self.train_data)} 样本")
        print(f"  验证集: {len(self.val_data)} 样本")
        print(f"  测试集: {len(self.test_data)} 样本")
        if len(self.test_old_data) > 0:
            print(f"  Old-Test (Task1): {len(self.test_old_data)} 样本")
    
    def load_poisoned_data(self, metadata_path: str):
        """
        加载论文级投毒metadata v3.0（由脚本04生成）
        
        新协议结构 (v3.0):
        {
            'train': B0007 poisoned train,       # 投毒训练集
            'val': B0007 clean val,              # 干净验证集
            'holdout': B0007 clean holdout,      # 干净保留集
            'test_clean': B0018 clean test,      # 干净最终测试
            'test_poisoned': B0018 poisoned test,# 投毒最终测试
            'ic_features': {...},
            'norm_params': ...,
            'attack_info': {...},
            '_protocol_version': '3.0',
            '_domain_separation': {...}
        }
        """
        path = Path(metadata_path)
        
        if not path.exists():
            raise FileNotFoundError(f"未找到投毒元数据文件: {path}")
        
        with open(path, 'rb') as f:
            metadata = pickle.load(f)
        
        # 检测协议版本
        protocol_version = metadata.get('_protocol_version', '1.0')
        domain_sep = metadata.get('_domain_separation', {})
        
        # 加载训练数据
        self.train_data = metadata['train']
        self.val_data = metadata['val']
        
        # ✅ v3.0: 测试数据优先使用 test_clean
        self.test_data = metadata.get('test_clean', metadata.get('test'))
        
        # ✅ 保存独立引用供07使用
        self.test_data_clean = metadata.get('test_clean', self.test_data)
        self.test_data_poisoned = metadata.get('test_poisoned')
        
        # 可选：holdout 数据
        self.holdout_data = metadata.get('holdout', pd.DataFrame())
        
        self.norm_params = metadata.get('norm_params', {})
        self.feature_columns = metadata.get('feature_columns', ['sequence'])
        self.attack_info = metadata.get('attack_info', {})
        
        # 加载IC特征
        if 'ic_features' in metadata:
            ic_feat = metadata['ic_features']
            self.ic_features_train = ic_feat.get('train')
            self.ic_features_val = ic_feat.get('val')
            
            # ✅ v3.0: 测试IC特征优先使用 test_clean
            test_clean_ic = ic_feat.get('test_clean', None)
            if test_clean_ic is not None and len(test_clean_ic) > 0:
                self.ic_features_test = test_clean_ic
            else:
                self.ic_features_test = ic_feat.get('test')
            
            # 保存poisoned测试IC特征供07使用
            self.ic_features_test_poisoned = ic_feat.get('test_poisoned')
        
        atk_type = self.attack_info.get('attack_type', '?')
        ratio = self.attack_info.get('poison_ratio', '?')
        n_poi = int(self.train_data['poison_mask'].sum()) if 'poison_mask' in self.train_data.columns else '?'
        
        inc_domain = domain_sep.get('incremental_domain', '?')
        final_domain = domain_sep.get('final_test_domain', '?')
        
        print(f"已加载投毒数据 v{protocol_version} ({atk_type} @ ratio={ratio}):")
        print(f"  Incremental Domain: {inc_domain}")
        print(f"    训练集 (含投毒): {len(self.train_data)} 样本 | 投毒数={n_poi}")
        print(f"    验证集 (干净):   {len(self.val_data)} 样本")
        print(f"    Holdout (干净):  {len(self.holdout_data)} 样本")
        print(f"  Final Test Domain: {final_domain}")
        print(f"    Clean Test:      {len(self.test_data_clean)} 样本")
        if self.test_data_poisoned is not None:
            n_poi_test = int(self.test_data_poisoned['poison_mask'].sum()) if 'poison_mask' in self.test_data_poisoned.columns else '?'
            print(f"    Poisoned Test:  {len(self.test_data_poisoned)} 样本 | 投毒数={n_poi_test}")
        
    def get_dataloaders(
        self,
        num_workers: int = 0,
        pin_memory: bool = False
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        获取训练、验证、测试DataLoader
        
        Returns:
            (train_loader, val_loader, test_loader)
        """
        if self.train_data is None:
            raise ValueError("请先调用 load_processed_data() 加载数据")
        
        train_dataset = BatteryDataset(
            self.train_data,
            self.feature_columns,
            ic_features=self.ic_features_train
        )
        
        val_dataset = BatteryDataset(
            self.val_data,
            self.feature_columns,
            ic_features=self.ic_features_val
        )
        
        test_dataset = BatteryDataset(
            self.test_data,
            self.feature_columns,
            ic_features=self.ic_features_test
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
        return train_loader, val_loader, test_loader
    
    def get_ic_features_for_training(self) -> Optional[pd.DataFrame]:
        """
        获取训练集的IC特征（用于 physics teacher 训练 + Mahalanobis 拟合）
        
        返回完整的 DataFrame（包含 ic_valid 标记），由调用方决定如何过滤。
        自动过滤 NaN 行和 (0,0) 填充值，保证特征质量。
        """
        if self.ic_features_train is None or len(self.ic_features_train) == 0:
            return None
        
        valid_ic = self.ic_features_train.dropna(subset=['vp1', 'hp1']).copy()
        
        if len(valid_ic) == 0:
            return None
        
        # 过滤 ic_valid=False 的样本
        if 'ic_valid' in valid_ic.columns:
            valid_ic = valid_ic[valid_ic['ic_valid'] == True]
        
        # 过滤 extraction_failed=True 的样本
        if 'extraction_failed' in valid_ic.columns:
            valid_ic = valid_ic[valid_ic['extraction_failed'] != True]
        
        # 排除 (0,0) 填充值
        if len(valid_ic) > 0:
            mask_not_zero = ~((abs(valid_ic['vp1']) < 1e-10) & (abs(valid_ic['hp1']) < 1e-10))
            valid_ic = valid_ic[mask_not_zero]
        
        if len(valid_ic) == 0:
            return None
        
        print(f"  [get_ic_features_for_training] 返回 {len(valid_ic)} 条有效IC特征 (原始 {len(self.ic_features_train)})")
        
        return valid_ic
    
    def get_old_task_test_loader(
        self,
        num_workers: int = 0,
        pin_memory: bool = False
    ) -> DataLoader:
        """
        获取 Task1 old-test 的 DataLoader (用于 forgetting / retention 评估)
        
        v4.0 新增:
          - test_old 来自 B0005 后 20% 样本（按 cycle_index 时间顺序切分）
          - 用于评估增量学习后的旧任务遗忘程度
        
        Returns:
            old_test_data 的 DataLoader，如果无数据则返回空 DataLoader
        """
        if self.test_old_data is None or len(self.test_old_data) == 0:
            print("  [WARN] 无 Task1 old-test 数据")
            return DataLoader(
                BatteryDataset(pd.DataFrame(), ['sequence']),
                batch_size=1, shuffle=False
            )
        
        dataset = BatteryDataset(
            self.test_old_data,
            self.feature_columns,
            ic_features=self.ic_features_test_old
        )
        
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
        print(f"  [Old-Task Test] 已构建 DataLoader: {len(dataset)} 样本")
        return loader
    
    def save_metadata(self, save_path: Path, metadata: dict):
        """保存数据元信息"""
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump(metadata, f)
        print(f"元数据已保存至: {save_path}")
