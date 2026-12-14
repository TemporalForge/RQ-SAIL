"""
模型模块

提供模型定义：
- ModernTCN: 主预测模型 (时序卷积网络)
- PhysicsTeacherMLP: 物理教师模型 (冻结MLP)
"""

from .modern_tcn import ModernTCN
from .physics_teacher import PhysicsTeacherMLP

__all__ = ['ModernTCN', 'PhysicsTeacherMLP']
