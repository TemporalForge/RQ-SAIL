"""
特征提取模块

提供IC特征提取功能：
- ICFeatureExtractor: IC曲线特征提取器
- SequencePreprocessor: 序列预处理器
"""

from .ic_extractor import ICFeatureExtractor, SequencePreprocessor

__all__ = ['ICFeatureExtractor', 'SequencePreprocessor']
