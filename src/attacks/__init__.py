"""
攻击模块

提供后门攻击实现：
- BackdoorAttack: 三种攻击类型 (Attack-A/B/C)
- PoisonDataGenerator: 投毒数据生成器
"""

from .backdoor_attacks import BackdoorAttack, PoisonDataGenerator

__all__ = ['BackdoorAttack', 'PoisonDataGenerator']
