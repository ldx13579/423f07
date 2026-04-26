"""
特征工程模块
包含时间窗口统计、序列行为编码和用户画像特征提取
"""

from .feature_engineering import (
    TimeWindowFeatures,
    SequenceFeatures,
    UserProfileFeatures,
    FeatureEngineer
)

__all__ = [
    'TimeWindowFeatures',
    'SequenceFeatures',
    'UserProfileFeatures',
    'FeatureEngineer'
]
