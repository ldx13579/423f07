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

# 增强特征
from .enhanced_features import (
    DecayConfig,
    LearnableDecayWeighter,
    EnhancedTimeWindowFeatures,
    UserLifecycleFeatures,
    TimeBasedDataSplitter
)

__all__ = [
    # 基础特征
    'TimeWindowFeatures',
    'SequenceFeatures',
    'UserProfileFeatures',
    'FeatureEngineer',
    # 增强特征
    'DecayConfig',
    'LearnableDecayWeighter',
    'EnhancedTimeWindowFeatures',
    'UserLifecycleFeatures',
    'TimeBasedDataSplitter'
]
