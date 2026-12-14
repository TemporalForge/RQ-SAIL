"""
Continual Learning Module for Battery SOH Prediction

提供增量学习训练器：
- NaiveIncrementalTrainer: 朴素增量训练（基线）
- DefenseIncrementalTrainer: V7防御增量训练
"""

from .incremental_trainer import NaiveIncrementalTrainer, DefenseIncrementalTrainer

__all__ = ['NaiveIncrementalTrainer', 'DefenseIncrementalTrainer']
