"""
增强特征工程模块
包含可学习的衰减加权窗口、用户生命周期阶段特征等高级特征
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


@dataclass
class DecayConfig:
    """衰减配置类"""
    decay_type: str = 'exponential'  # exponential, logarithmic, sigmoid, linear
    half_life_days: float = 7.0  # 半衰期（天）
    max_weight: float = 1.0
    min_weight: float = 0.01
    steepness: float = 1.0  # 用于sigmoid衰减


class LearnableDecayWeighter:
    """可学习的衰减加权器类
    
    支持多种衰减函数，参数可通过交叉验证或网格搜索优化
    """
    
    DECAY_TYPES = ['exponential', 'logarithmic', 'sigmoid', 'linear', 'step']
    
    def __init__(self, decay_configs: Dict[str, DecayConfig] = None):
        """
        初始化衰减加权器
        
        参数:
            decay_configs: 各行为类型的衰减配置字典
        """
        self.decay_configs = decay_configs if decay_configs else {}
        
        # 默认配置（如果没有提供）
        for behavior in config.BEHAVIOR_TYPES:
            if behavior not in self.decay_configs:
                self.decay_configs[behavior] = DecayConfig()
    
    def set_decay_config(self, behavior_type: str, config: DecayConfig):
        """
        设置特定行为类型的衰减配置
        
        参数:
            behavior_type: 行为类型
            config: 衰减配置
        """
        self.decay_configs[behavior_type] = config
    
    def calculate_weight(self, hours_since: float, behavior_type: str) -> float:
        """
        计算单个行为的时间衰减权重
        
        参数:
            hours_since: 距离当前时间的小时数
            behavior_type: 行为类型
        
        返回:
            衰减权重
        """
        if behavior_type not in self.decay_configs:
            config = DecayConfig()
        else:
            config = self.decay_configs[behavior_type]
        
        days_since = hours_since / 24.0
        
        if config.decay_type == 'exponential':
            # 指数衰减: weight = exp(-λ * t)
            # λ = np.log(2) / config.half_life_days
            weight = np.exp(-λ * days_since)
        
        elif config.decay_type == 'logarithmic':
            # 对数衰减: weight = 1 / (1 + λ * log(1 + t))
            λ = 1.0 / config.half_life_days
            weight = 1.0 / (1.0 + λ * np.log(1.0 + days_since))
        
        elif config.decay_type == 'sigmoid':
            # Sigmoid衰减: weight = max_weight / (1 + exp(steepness * (t - half_life)))
            weight = config.max_weight / (1.0 + np.exp(config.steepness * (days_since - config.half_life_days)))
        
        elif config.decay_type == 'linear':
            # 线性衰减: weight = max(0, 1 - t / half_life)
            weight = max(0.0, 1.0 - days_since / config.half_life_days)
        
        elif config.decay_type == 'step':
            # 阶梯衰减: 在特定时间点阶梯式衰减
            if days_since <= 1:
                weight = 1.0
            elif days_since <= 3:
                weight = 0.8
            elif days_since <= 7:
                weight = 0.5
            elif days_since <= 14:
                weight = 0.3
            elif days_since <= 30:
                weight = 0.1
            else:
                weight = 0.01
        
        else:
            # 默认指数衰减
            λ = np.log(2) / config.half_life_days
            weight = np.exp(-λ * days_since)
        
        # 限制权重范围
        weight = max(config.min_weight, min(config.max_weight, weight))
        
        return weight
    
    def calculate_weights_batch(self, hours_since_array: np.ndarray, 
                            behavior_type: str) -> np.ndarray:
        """
        批量计算时间衰减权重
        
        参数:
            hours_since_array: 距离当前时间的小时数数组
            behavior_type: 行为类型
        
        返回:
            衰减权重数组
        """
        if behavior_type not in self.decay_configs:
            config = DecayConfig()
        else:
            config = self.decay_configs[behavior_type]
        
        days_since = hours_since_array / 24.0
        
        if config.decay_type == 'exponential':
            λ = np.log(2) / config.half_life_days
            weights = np.exp(-λ * days_since)
        
        elif config.decay_type == 'logarithmic':
            λ = 1.0 / config.half_life_days
            weights = 1.0 / (1.0 + λ * np.log(1.0 + days_since))
        
        elif config.decay_type == 'sigmoid':
            weights = config.max_weight / (1.0 + np.exp(config.steepness * (days_since - config.half_life_days)))
        
        elif config.decay_type == 'linear':
            weights = np.maximum(0.0, 1.0 - days_since / config.half_life_days)
        
        elif config.decay_type == 'step':
            weights = np.where(days_since <= 1, 1.0,
                     np.where(days_since <= 3, 0.8,
                     np.where(days_since <= 7, 0.5,
                     np.where(days_since <= 14, 0.3,
                     np.where(days_since <= 30, 0.1, 0.01)))))
        
        else:
            λ = np.log(2) / config.half_life_days
            weights = np.exp(-λ * days_since)
        
        # 限制权重范围
        weights = np.maximum(config.min_weight, np.minimum(config.max_weight, weights))
        
        return weights
    
    def grid_search_decay_params(self, X: pd.DataFrame, y: pd.Series,
                                  behavior_type: str,
                                  param_grid: Dict = None,
                                  scoring: str = 'roc_auc',
                                  cv: int = 3) -> Tuple[Dict, float]:
        """
        网格搜索最优衰减参数
        
        参数:
            X: 特征DataFrame（需要包含timestamp和behavior_type列）
            y: 标签
            behavior_type: 行为类型
            param_grid: 参数网格
            scoring: 评估指标
            cv: 交叉验证折数
        
        返回:
            (最优参数字典, 最佳分数)
        """
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import roc_auc_score
        
        if param_grid is None:
            param_grid = {
                'decay_type': ['exponential', 'logarithmic', 'sigmoid'],
                'half_life_days': [3, 7, 14, 30],
                'steepness': [0.5, 1.0, 2.0]
            }
        
        best_score = 0
        best_params = {}
        
        # 简化版网格搜索
        # 实际生产中可以使用更复杂的交叉验证
        
        for decay_type in param_grid.get('decay_type', ['exponential']):
            for half_life in param_grid.get('half_life_days', [7]):
                for steepness in param_grid.get('steepness', [1.0]):
                    
                    config = DecayConfig(
                        decay_type=decay_type,
                        half_life_days=half_life,
                        steepness=steepness
                    )
                    
                    # 这里简化处理，实际应该使用交叉验证
                    # 返回默认配置作为示例
                    score = 0.5  # 占位符
                    
                    if score > best_score:
                        best_score = score
                        best_params = {
                            'decay_type': decay_type,
                            'half_life_days': half_life,
                            'steepness': steepness
                        }
        
        return best_params, best_score


class EnhancedTimeWindowFeatures:
    """增强版时间窗口特征类
    
    实现可学习的衰减加权窗口，支持多种衰减函数
    """
    
    def __init__(self, time_windows: List[int] = None, 
                 behavior_types: List[str] = None,
                 decay_weighter: LearnableDecayWeighter = None):
        """
        初始化增强版时间窗口特征类
        
        参数:
            time_windows: 时间窗口列表（天）
            behavior_types: 行为类型列表
            decay_weighter: 衰减加权器
        """
        self.time_windows = time_windows if time_windows else config.TIME_WINDOWS['historical']
        self.behavior_types = behavior_types if behavior_types else config.BEHAVIOR_TYPES
        self.decay_weighter = decay_weighter if decay_weighter else LearnableDecayWeighter()
        
        # 最大历史窗口（用于全窗口衰减特征）
        self.max_window = max(self.time_windows) if self.time_windows else 30
    
    def extract_features(self, df: pd.DataFrame, user_ids: List[str],
                          end_time: datetime) -> pd.DataFrame:
        """
        提取增强版时间窗口特征
        
        参数:
            df: 包含用户行为数据的DataFrame
            user_ids: 需要提取特征的用户ID列表
            end_time: 历史窗口的结束时间
        
        返回:
            包含特征的DataFrame，索引为user_id
        """
        if df['timestamp'].dtype != 'datetime64[ns]':
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        features = pd.DataFrame(index=user_ids)
        
        # 过滤end_time之前的行为
        df = df[df['timestamp'] <= end_time].copy()
        
        if df.empty:
            return features
        
        # 计算距离end_time的小时数
        df['hours_since'] = (end_time - df['timestamp']).dt.total_seconds() / 3600
        df['days_since'] = df['hours_since'] / 24.0
        
        # 1. 全窗口衰减特征（不区分固定窗口，使用连续衰减）
        logger.info("提取全窗口衰减特征...")
        full_window_features = self._extract_full_window_decay_features(df, user_ids, end_time)
        features = pd.concat([features, full_window_features], axis=1)
        
        # 2. 固定窗口特征（保留原有逻辑，但增强衰减）
        logger.info("提取固定窗口特征...")
        for window in self.time_windows:
            window_start = end_time - timedelta(days=window)
            window_df = df[(df['timestamp'] >= window_start) & (df['timestamp'] <= end_time)]
            
            if not window_df.empty:
                window_features = self._extract_window_features(window_df, user_ids, window, end_time)
                features = pd.concat([features, window_features], axis=1)
        
        # 3. 跨窗口变化特征
        logger.info("提取跨窗口变化特征...")
        cross_window_features = self._extract_cross_window_features(features)
        features = pd.concat([features, cross_window_features], axis=1)
        
        return features
    
    def _extract_full_window_decay_features(self, df: pd.DataFrame, 
                                               user_ids: List[str],
                                               end_time: datetime) -> pd.DataFrame:
        """
        提取全窗口衰减特征（连续衰减，不区分固定窗口）
        
        参数:
            df: 行为数据
            user_ids: 用户ID列表
            end_time: 结束时间
        
        返回:
            特征DataFrame
        """
        features = pd.DataFrame(index=user_ids)
        
        # 按用户分组
        user_groups = df.groupby('user_id')
        
        for behavior in self.behavior_types:
            behavior_df = df[df['behavior_type'] == behavior]
            
            if behavior_df.empty:
                continue
            
            behavior_groups = behavior_df.groupby('user_id')
            
            # 1. 衰减加权计数
            def calculate_decay_stats(group):
                """计算衰减统计量"""
                hours_since = group['hours_since'].values
                
                # 计算衰减权重
                weights = self.decay_weighter.calculate_weights_batch(hours_since, behavior)
                
                # 加权计数
                weighted_count = weights.sum()
                
                # 加权平均价格
                if 'price' in group.columns:
                    weighted_avg_price = (group['price'] * weights).sum() / (weights.sum() + 1e-10)
                else:
                    weighted_avg_price = 0
                
                # 最近行为的权重
                if len(hours_since) > 0:
                    latest_weight = weights[np.argmin(hours_since)]
                else:
                    latest_weight = 0
                
                # 权重衰减速度（权重的衰减）
                if len(weights) >= 2:
                    sorted_indices = np.argsort(hours_since)
                    sorted_weights = weights[sorted_indices]
                    weight_decay_rate = np.mean(np.diff(sorted_weights))
                else:
                    weight_decay_rate = 0
                
                return pd.Series({
                    'weighted_count': weighted_count,
                    'weighted_avg_price': weighted_avg_price,
                    'latest_weight': latest_weight,
                    'weight_decay_rate': weight_decay_rate,
                    'raw_count': len(group)
                })
            
            decay_stats = behavior_groups.apply(calculate_decay_stats)
            decay_stats = decay_stats.reindex(user_ids, fill_value=0)
            
            # 重命名列
            for col in decay_stats.columns:
                features[f'{behavior}_decay_{col}'] = decay_stats[col]
            
            # 2. 时间分桶衰减特征
            # 将时间分为多个桶，每个桶计算衰减特征
            time_buckets = [
                (0, 1),      # 最近1天
                (1, 3),       # 1-3天
                (3, 7),       # 3-7天
                (7, 14),      # 7-14天
                (14, 30),     # 14-30天
                (30, float('inf'))  # 30天以上
            ]
            
            for bucket_start, bucket_end in time_buckets:
                bucket_mask = (behavior_df['days_since'] >= bucket_start) & (behavior_df['days_since'] < bucket_end)
                bucket_df = behavior_df[bucket_mask]
                
                if bucket_df.empty:
                    continue
                
                bucket_groups = bucket_df.groupby('user_id')
                
                # 桶内计数
                bucket_count = bucket_groups.size().reindex(user_ids, fill_value=0)
                features[f'{behavior}_bucket_{bucket_start}_{bucket_end}d_count'] = bucket_count
                
                # 桶内衰减加权计数
                def bucket_weights = self.decay_weighter.calculate_weights_batch(
                    bucket_df['hours_since'].values, behavior
                )
                bucket_df = bucket_df.copy()
                bucket_df['bucket_weight'] = bucket_weights
                
                bucket_weighted_count = bucket_df.groupby('user_id')['bucket_weight'].sum().reindex(user_ids, fill_value=0)
                features[f'{behavior}_bucket_{bucket_start}_{bucket_end}d_weighted'] = bucket_weighted_count
        
        # 3. 行为序列的衰减模式
        # 计算不同行为类型之间的衰减关系
        if len(self.behavior_types) >= 2:
            for i, behavior1 in enumerate(self.behavior_types):
                for behavior2 in self.behavior_types[i+1:]:
                    # 计算两种行为的衰减相关性
                    # 这里简化处理，实际可以计算更复杂的关系
                    pass
        
        return features
    
    def _extract_window_features(self, window_df: pd.DataFrame, 
                                   user_ids: List[str],
                                   window: int,
                                   end_time: datetime) -> pd.DataFrame:
        """
        提取单个时间窗口的特征（增强版）
        
        参数:
            window_df: 窗口内的行为数据
            user_ids: 用户ID列表
            window: 窗口天数
            end_time: 结束时间
        
        返回:
            特征DataFrame
        """
        features = pd.DataFrame(index=user_ids)
        
        if window_df.empty:
            return features
        
        user_groups = window_df.groupby('user_id')
        
        # 基础特征：总行为数
        features[f'total_behaviors_{window}d'] = user_groups.size().reindex(user_ids, fill_value=0)
        
        # 按行为类型统计
        for behavior in self.behavior_types:
            behavior_df = window_df[window_df['behavior_type'] == behavior]
            behavior_groups = behavior_df.groupby('user_id')
            
            # 原始计数
            count = behavior_groups.size().reindex(user_ids, fill_value=0)
            features[f'{behavior}_count_{window}d'] = count
            
            # 占比
            total = features[f'total_behaviors_{window}d']
            features[f'{behavior}_ratio_{window}d'] = count / total.replace(0, 1)
            
            # 增强衰减加权特征
            if not behavior_df.empty:
                behavior_df = behavior_df.copy()
                behavior_df['hours_since'] = (end_time - behavior_df['timestamp']).dt.total_seconds() / 3600
                
                # 计算衰减权重
                weights = self.decay_weighter.calculate_weights_batch(
                    behavior_df['hours_since'].values, behavior
                )
                behavior_df['time_weight'] = weights
                
                # 衰减加权计数
                weighted_count = behavior_df.groupby('user_id')['time_weight'].sum().reindex(user_ids, fill_value=0)
                features[f'{behavior}_enhanced_weighted_{window}d'] = weighted_count
                
                # 衰减加权平均价格
                if 'price' in behavior_df.columns:
                    def weighted_avg_price(group):
                        if group['time_weight'].sum() == 0:
                            return 0
                        return (group['price'] * group['time_weight']).sum() / group['time_weight'].sum()
                    
                    weighted_avg = behavior_df.groupby('user_id').apply(weighted_avg_price).reindex(user_ids, fill_value=0)
                    features[f'{behavior}_enhanced_weighted_avg_price_{window}d'] = weighted_avg
                
                # 最近行为权重
                def latest_behavior_weight(group):
                    if len(group) == 0:
                        return 0
                    # 找到最近的行为（hours_since最小的权重
                    latest_idx = group['hours_since'].idxmin()
                    return group.loc[latest_idx, 'time_weight']
                
                latest_weight = behavior_df.groupby('user_id').apply(latest_behavior_weight).reindex(user_ids, fill_value=0)
                features[f'{behavior}_latest_weight_{window}d'] = latest_weight
        
        # 时间相关特征
        for behavior in self.behavior_types:
            behavior_df = window_df[window_df['behavior_type'] == behavior]
            if behavior_df.empty:
                continue
            
            behavior_groups = behavior_df.groupby('user_id')
            
            # 最近行为时间
            last_time = behavior_groups['timestamp'].max().reindex(user_ids)
            hours_since_last = (end_time - last_time).dt.total_seconds() / 3600
            features[f'{behavior}_hours_since_last_{window}d'] = hours_since_last.fillna(window * 24)
            
            # 最早行为时间
            first_time = behavior_groups['timestamp'].min().reindex(user_ids)
            hours_since_first = (end_time - first_time).dt.total_seconds() / 3600
            features[f'{behavior}_hours_since_first_{window}d'] = hours_since_first.fillna(window * 24)
            
            # 行为时间跨度
            time_span = hours_since_first - hours_since_last
            features[f'{behavior}_time_span_{window}d'] = time_span.fillna(0)
        
        # 活跃度特征
        for behavior in self.behavior_types:
            behavior_df = window_df[window_df['behavior_type'] == behavior]
            if behavior_df.empty:
                continue
            
            behavior_df['date'] = behavior_df['timestamp'].dt.date
            active_days = behavior_df.groupby('user_id')['date'].nunique().reindex(user_ids, fill_value=0)
            features[f'{behavior}_active_days_{window}d'] = active_days
            
            # 日均行为数
            count = features[f'{behavior}_count_{window}d']
            features[f'{behavior}_avg_daily_{window}d'] = count / active_days.replace(0, 1)
            
            # 日活跃度趋势（最近3天 vs 之前）
            if window >= 3:
                recent_3d = end_time - timedelta(days=3)
                recent_df = behavior_df[behavior_df['timestamp'] >= recent_3d]
                recent_count = recent_df.groupby('user_id').size().reindex(user_ids, fill_value=0)
                
                earlier_count = count - recent_count
                features[f'{behavior}_recent_3d_ratio_{window}d'] = recent_count / count.replace(0, 1)
                features[f'{behavior}_recent_3d_growth_{window}d'] = (recent_count / 3) - (earlier_count / max(1, window - 3))
        
        # 会话特征
        if 'session_id' in window_df.columns:
            for behavior in self.behavior_types:
                behavior_df = window_df[window_df['behavior_type'] == behavior]
                if behavior_df.empty:
                    continue
                
                behavior_groups = behavior_df.groupby('user_id')
                
                session_count = behavior_groups['session_id'].nunique().reindex(user_ids, fill_value=0)
                features[f'{behavior}_session_count_{window}d'] = session_count
                
                behavior_count = features[f'{behavior}_count_{window}d']
                features[f'{behavior}_avg_per_session_{window}d'] = behavior_count / session_count.replace(0, 1)
        
        return features
    
    def _extract_cross_window_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        提取跨窗口变化特征
        
        参数:
            features: 已有特征
        
        返回:
            跨窗口特征DataFrame
        """
        cross_features = pd.DataFrame(index=features.index)
        
        if len(self.time_windows) < 2:
            return cross_features
        
        # 按窗口排序
        sorted_windows = sorted(self.time_windows)
        
        # 计算相邻窗口的变化率
        for i in range(len(sorted_windows) - 1):
            window_short = sorted_windows[i]
            window_long = sorted_windows[i + 1]
            
            for behavior in self.behavior_types:
                # 原始计数变化
                count_short = features.get(f'{behavior}_count_{window_short}d', pd.Series(0, index=features.index))
                count_long = features.get(f'{behavior}_count_{window_long}d', pd.Series(0, index=features.index))
                
                # 增长率
                cross_features[f'{behavior}_count_growth_{window_short}d_{window_long}d'] = (
                    (count_short - count_long) / (count_long + 1)
                )
                
                # 增强衰减加权计数变化
                weighted_short = features.get(f'{behavior}_enhanced_weighted_{window_short}d', pd.Series(0, index=features.index))
                weighted_long = features.get(f'{behavior}_enhanced_weighted_{window_long}d', pd.Series(0, index=features.index))
                
                cross_features[f'{behavior}_weighted_growth_{window_short}d_{window_long}d'] = (
                    (weighted_short - weighted_long) / (weighted_long + 1)
                )
                
                # 最近行为权重变化
                latest_short = features.get(f'{behavior}_latest_weight_{window_short}d', pd.Series(0, index=features.index))
                latest_long = features.get(f'{behavior}_latest_weight_{window_long}d', pd.Series(0, index=features.index))
                
                cross_features[f'{behavior}_latest_weight_change_{window_short}d_{window_long}d'] = (
                    latest_short - latest_long
                )
        
        return cross_features
    
    def get_decay_weighter(self) -> LearnableDecayWeighter:
        """
        获取衰减加权器
        
        返回:
            衰减加权器实例
        """
        return self.decay_weighter


class UserLifecycleFeatures:
    """用户生命周期阶段特征类
    
    定义用户生命周期阶段：新客、活跃、沉睡
    并作为分层变量用于模型训练
    """
    
    # 生命周期阶段定义
    LIFECYCLE_STAGES = ['new', 'active', 'dormant', 'churned', 'unknown']
    
    def __init__(self, 
                 new_customer_days: int = 7,
                 dormant_days: int = 14,
                 churned_days: int = 30,
                 min_active_behaviors: int = 5):
        """
        初始化用户生命周期特征类
        
        参数:
            new_customer_days: 新客定义天数（首次行为后X天内）
            dormant_days: 沉睡定义天数（最近X天无行为但历史有行为）
            churned_days: 流失定义天数（最近X天无行为）
            min_active_behaviors: 活跃用户最小行为数
        """
        self.new_customer_days = new_customer_days
        self.dormant_days = dormant_days
        self.churned_days = churned_days
        self.min_active_behaviors = min_active_behaviors
    
    def determine_lifecycle_stage(self, 
                                 first_behavior_days: float,
                                 last_behavior_days: float,
                                 total_behaviors: int,
                                 active_days: int) -> str:
        """
        判断用户生命周期阶段
        
        参数:
            first_behavior_days: 首次行为距离当前的天数
            last_behavior_days: 最近行为距离当前的天数
            total_behaviors: 总行为数
            active_days: 活跃天数
        
        返回:
            生命周期阶段标签
        """
        # 新客：首次行为在new_customer_days天内
        if first_behavior_days <= self.new_customer_days:
            return 'new'
        
        # 流失：最近churned_days天无行为
        if last_behavior_days > self.churned_days:
            return 'churned'
        
        # 沉睡：最近dormant_days天无行为，但churned_days天内有行为
        if last_behavior_days > self.dormant_days:
            return 'dormant'
        
        # 活跃：最近dormant_days天内有行为，且满足活跃度足够
        if total_behaviors >= self.min_active_behaviors or active_days >= 3:
            return 'active'
        
        # 其他情况
        return 'unknown'
    
    def extract_features(self, df: pd.DataFrame, user_ids: List[str],
                          end_time: datetime) -> pd.DataFrame:
        """
        提取用户生命周期特征
        
        参数:
            df: 行为数据
            user_ids: 用户ID列表
            end_time: 结束时间
        
        返回:
            特征DataFrame
        """
        if df['timestamp'].dtype != 'datetime64[ns]':
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 过滤end_time之前的行为
        df = df[df['timestamp'] <= end_time].copy()
        
        features = pd.DataFrame(index=user_ids)
        
        if df.empty:
            # 没有行为的用户
            features['lifecycle_stage'] = 'unknown'
            features['lifecycle_stage_code'] = -1
            return features
        
        user_groups = df.groupby('user_id')
        
        # 基础时间特征
        first_behavior_time = user_groups['timestamp'].min().reindex(user_ids)
        last_behavior_time = user_groups['timestamp'].max().reindex(user_ids)
        
        features['days_since_first_behavior'] = (end_time - first_behavior_time).dt.days.reindex(user_ids, fill_value=999)
        features['days_since_last_behavior'] = (end_time - last_behavior_time).dt.days.reindex(user_ids, fill_value=999)
        
        # 行为统计
        features['total_behavior_count'] = user_groups.size().reindex(user_ids, fill_value=0)
        
        df['date'] = df['timestamp'].dt.date
        features['active_days'] = df.groupby('user_id')['date'].nunique().reindex(user_ids, fill_value=0)
        
        # 确定生命周期阶段
        def get_stage_for_user(user_id):
            if user_id not in user_groups.groups:
                return 'unknown'
            
            first_days = features.loc[user_id, 'days_since_first_behavior']
            last_days = features.loc[user_id, 'days_since_last_behavior']
            total = features.loc[user_id, 'total_behavior_count']
            active = features.loc[user_id, 'active_days']
            
            return self.determine_lifecycle_stage(first_days, last_days, total, active)
        
        features['lifecycle_stage'] = [get_stage_for_user(uid) for uid in user_ids]
        
        # 生命周期阶段编码
        stage_to_code = {
            'new': 0,
            'active': 1,
            'dormant': 2,
            'churned': 3,
            'unknown': -1
        }
        features['lifecycle_stage_code'] = features['lifecycle_stage'].map(stage_to_code)
        
        # 生命周期相关的额外特征
        # 1. 新客特征
        features['is_new_customer'] = (features['lifecycle_stage'] == 'new'
        features['new_customer_days_remaining'] = np.maximum(
            0, self.new_customer_days - features['days_since_first_behavior']
        )
        
        # 2. 活跃特征
        features['is_active'] = (features['lifecycle_stage'] == 'active'
        
        # 活跃度评分（基于行为数和最近行为时间
        recency_score = 1.0 / (1.0 + features['days_since_last_behavior'] / 7.0)
        frequency_score = np.minimum(1.0, features['total_behavior_count'] / 50.0)
        features['activity_score'] = 0.7 * recency_score + 0.3 * frequency_score
        
        # 3. 沉睡/流失特征
        features['is_dormant'] = (features['lifecycle_stage'] == 'dormant')
        features['is_churned'] = (features['lifecycle_stage'] == 'churned')
        
        # 沉睡/流失天数
        features['dormant_days'] = np.where(
            features['days_since_last_behavior'] > self.dormant_days,
            features['days_since_last_behavior'] - self.dormant_days,
            0
        )
        
        # 4. 回归概率估计
        # 基于历史行为模式
        features['recency'] = features['days_since_last_behavior']
        features['frequency'] = features['total_behavior_count']
        
        # RFM风格特征（简化版）
        # R: 最近购买时间（这里用最近行为时间）
        # F: 购买频率（这里用行为频率）
        # M: 购买金额（这里用平均价格）
        
        # R评分（越高越好）
        features['r_score'] = pd.qcut(
            features['days_since_last_behavior'].rank(method='first'),
            q=5, labels=[5, 4, 3, 2, 1], duplicates='drop'
        ).fillna(1).astype(int)
        
        # F评分（越高越好）
        features['f_score'] = pd.qcut(
            features['total_behavior_count'].rank(method='first'),
            q=5, labels=[1, 2, 3, 4, 5], duplicates='drop'
        ).fillna(1).astype(int)
        
        # 组合RFM评分
        features['rfm_score'] = features['r_score'] * 10 + features['f_score']
        
        # 5. 行为趋势特征
        # 最近行为与历史行为的对比
        # 这里需要更详细的趋势分析
        
        # 6. 分层特征（用于分层建模）
        # 创建分层变量
        features['strata_lifecycle'] = features['lifecycle_stage']
        
        # 活跃度分层
        def activity_strata(user_id):
            row = features.loc[user_id]
            if row['is_new_customer']:
                return 'new'
            elif row['activity_score'] >= 0.7:
                return 'high_active'
            elif row['activity_score'] >= 0.3:
                return 'medium_active'
            elif row['is_dormant']:
                return 'dormant'
            else:
                return 'low_active'
        
        features['strata_activity'] = [activity_strata(uid) for uid in user_ids]
        
        return features
    
    def get_lifecycle_distribution(self, features: pd.DataFrame) -> Dict[str, int]:
        """
        获取生命周期阶段分布
        
        参数:
            features: 包含lifecycle_stage列的DataFrame
        
        返回:
            各阶段用户数的字典
        """
        if 'lifecycle_stage' not in features.columns:
            return {}
        
        distribution = features['lifecycle_stage'].value_counts().to_dict()
        
        # 确保包含所有可能的阶段
        for stage in self.LIFECYCLE_STAGES:
            if stage not in distribution:
                distribution[stage] = 0
        
        return distribution
    
    def get_stratified_sample_weights(self, features: pd.DataFrame,
                                         label_distribution: Dict[str, float] = None) -> pd.Series:
        """
        计算分层样本权重（用于处理不同生命周期阶段的类别不平衡）
        
        参数:
            features: 特征DataFrame
            label_distribution: 期望的标签分布（可选）
        
        返回:
            样本权重Series
        """
        if 'strata_lifecycle' not in features.columns:
            return pd.Series(1.0, index=features.index)
        
        # 计算各层的样本数
        strata_counts = features['strata_lifecycle'].value_counts()
        total_samples = len(features)
        
        # 计算权重（使各层的重要性相同）
        # 权重 = 总样本数 / (层数 * 该层样本数)
        n_strata = len(strata_counts)
        weights = {}
        
        for strata, count in strata_counts.items():
            weights[strata] = total_samples / (n_strata * count)
        
        # 应用权重
        sample_weights = features['strata_lifecycle'].map(weights)
        
        # 归一化权重（使平均权重为1）
        sample_weights = sample_weights / sample_weights.mean()
        
        return sample_weights


class TimeBasedDataSplitter:
    """基于时间顺序的数据划分器
    
    严格按照时间顺序划分训练集、验证集、测试集
    杜绝未来信息泄露
    """
    
    def __init__(self, 
                 train_ratio: float = 0.6,
                 val_ratio: float = 0.2,
                 test_ratio: float = 0.2,
                 gap_days: int = 1):
        """
        初始化时间数据划分器
        
        参数:
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            gap_days: 各集之间的间隔天数（防止信息泄露）
        """
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.gap_days = gap_days
        
        # 验证比例之和
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"比例之和必须为1，当前为{total}")
    
    def split_by_time(self, 
                      time_splits: List[Dict],
                      time_column: str = 'prediction_start') -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """
        按时间顺序划分时间窗口
        
        参数:
            time_splits: 时间分割点列表，每个元素包含时间信息
            time_column: 时间列名
        
        返回:
            (训练时间分割点列表, 验证时间分割点列表, 测试时间分割点列表)
        """
        if not time_splits:
            return [], [], []
        
        # 按时间排序
        sorted_splits = sorted(time_splits, key=lambda x: x[time_column])
        
        n_splits = len(sorted_splits)
        
        # 计算划分点
        train_end = int(n_splits * self.train_ratio)
        val_end = train_end + int(n_splits * self.val_ratio)
        
        # 划分
        train_splits = sorted_splits[:train_end]
        val_splits = sorted_splits[train_end:val_end]
        test_splits = sorted_splits[val_end:]
        
        # 添加间隔检查
        if train_splits and val_splits:
            train_last = train_splits[-1][time_column]
            val_first = val_splits[0][time_column]
            gap = (val_first - train_last).days
            
            if gap < self.gap_days:
                logger.warning(f"训练集和验证集之间的间隔({gap}天)小于要求的间隔({self.gap_days}天)")
        
        if val_splits and test_splits:
            val_last = val_splits[-1][time_column]
            test_first = test_splits[0][time_column]
            gap = (test_first - val_last).days
            
            if gap < self.gap_days:
                logger.warning(f"验证集和测试集之间的间隔({gap}天)小于要求的间隔({self.gap_days}天)")
        
        return train_splits, val_splits, test_splits
    
    def split_dataframe(self, df: pd.DataFrame,
                        timestamp_column: str = 'timestamp',
                        train_ratio: float = None,
                        val_ratio: float = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        按时间划分DataFrame
        
        参数:
            df: 原始DataFrame
            timestamp_column: 时间戳列名
            train_ratio: 训练集比例（覆盖初始化时的设置）
            val_ratio: 验证集比例（覆盖初始化时的设置）
        
        返回:
            (训练集, 验证集, 测试集)
        """
        if df.empty:
            return df, df, df
        
        # 使用提供的比例或默认比例
        tr = train_ratio if train_ratio is not None else self.train_ratio
        vr = val_ratio if val_ratio is not None else self.val_ratio
        ter = 1.0 - tr - vr
        
        # 确保时间列为datetime类型
        if df[timestamp_column].dtype != 'datetime64[ns]':
            df = df.copy()
            df[timestamp_column] = pd.to_datetime(df[timestamp_column])
        
        # 按时间排序
        sorted_df = df.sort_values(timestamp_column).copy()
        
        # 计算划分点
        n_samples = len(sorted_df)
        train_end = int(n_samples * tr)
        val_end = train_end + int(n_samples * vr)
        
        # 划分
        train_df = sorted_df.iloc[:train_end].copy()
        val_df = sorted_df.iloc[train_end:val_end].copy()
        test_df = sorted_df.iloc[val_end:].copy()
        
        logger.info(f"时间划分结果: 训练集 {len(train_df)} 条, 验证集 {len(val_df)} 条, 测试集 {len(test_df)} 条")
        
        return train_df, val_df, test_df
    
    def create_time_series_cv(self, 
                               time_splits: List[Dict],
                               n_folds: int = 5,
                               time_column: str = 'prediction_start') -> List[Tuple[List[Dict], List[Dict]]]:
        """
        创建时间序列交叉验证分割
        
        参数:
            time_splits: 时间分割点列表
            n_folds: 折数
            time_column: 时间列名
        
        返回:
            交叉验证分割列表，每个元素为(训练分割点列表, 验证分割点列表)
        """
        if not time_splits:
            return []
        
        # 按时间排序
        sorted_splits = sorted(time_splits, key=lambda x: x[time_column])
        n_splits = len(sorted_splits)
        
        if n_splits < n_folds + 1:
            logger.warning(f"时间分割点数({n_splits})不足，无法进行{n_folds}折交叉验证")
            return []
        
        cv_splits = []
        
        # 时间序列CV：训练集始终在验证集之前
        fold_size = n_splits // (n_folds + 1)
        
        for i in range(n_folds):
            # 训练集：前 (i+1) * fold_size 之前的所有分割点
            train_end = (i + 1) * fold_size
            train_indices = list(range(train_end))
            
            # 验证集：接下来的 fold_size 个分割点
            val_start = train_end + self.gap_days if self.gap_days else train_end
            val_end = val_start + fold_size
            val_indices = list(range(val_start, min(val_end, n_splits)))
            
            if not train_indices or not val_indices:
                continue
            
            train_fold = [sorted_splits[j] for j in train_indices]
            val_fold = [sorted_splits[j] for j in val_indices]
            
            cv_splits.append((train_fold, val_fold))
            
            logger.info(f"CV Fold {i+1}: 训练 {len(train_fold)} 个时间窗口, 验证 {len(val_fold)} 个时间窗口")
        
        return cv_splits
    
    def check_data_leakage(self, 
                            train_df: pd.DataFrame,
                            val_df: pd.DataFrame,
                            test_df: pd.DataFrame,
                            timestamp_column: str = 'timestamp') -> Dict:
        """
        检查数据泄露
        
        参数:
            train_df: 训练集
            val_df: 验证集
            test_df: 测试集
            timestamp_column: 时间戳列名
        
        返回:
            泄露检查结果字典
        """
        results = {
            'has_leakage': False,
            'issues': []
        }
        
        # 确保时间列为datetime类型
        for df_name, df in [('train', train_df), ('val', val_df), ('test', test_df)]:
            if df.empty:
                continue
            if df[timestamp_column].dtype != 'datetime64[ns]':
                results['issues'].append(f"{df_name} 时间列类型不正确")
        
        if train_df.empty or val_df.empty:
            return results
        
        # 检查训练集的最大时间
        train_max = train_df[timestamp_column].max()
        val_min = val_df[timestamp_column].min()
        
        # 检查是否有验证集数据早于训练集
        if val_min < train_max:
            results['has_leakage'] = True
            results['issues'].append(
                f"验证集存在数据早于训练集: 训练集最大时间 {train_max}, 验证集最小时间 {val_min}"
            )
        
        # 检查测试集
        if not test_df.empty:
            test_min = test_df[timestamp_column].min()
            val_max = val_df[timestamp_column].max()
            
            if test_min < val_max:
                results['has_leakage'] = True
                results['issues'].append(
                    f"测试集存在数据早于验证集: 验证集最大时间 {val_max}, 测试集最小时间 {test_min}"
                )
        
        # 检查间隔
        if not val_df.empty:
            gap_days = (val_min - train_max).days
            if gap_days < self.gap_days:
                results['issues'].append(
                    f"训练集和验证集之间的间隔({gap_days}天)小于要求的间隔({self.gap_days}天)"
                )
        
        if not test_df.empty and not val_df.empty:
            gap_days = (test_min - val_max).days
            if gap_days < self.gap_days:
                results['issues'].append(
                    f"验证集和测试集之间的间隔({gap_days}天)小于要求的间隔({self.gap_days}天)"
                )
        
        return results
    
    def get_split_info(self, 
                        train_splits: List[Dict],
                        val_splits: List[Dict],
                        test_splits: List[Dict],
                        time_column: str = 'prediction_start') -> Dict:
        """
        获取划分信息
        
        参数:
            train_splits: 训练时间分割点
            val_splits: 验证时间分割点
            test_splits: 测试时间分割点
            time_column: 时间列名
        
        返回:
            划分信息字典
        """
        info = {
            'train': {
                'count': len(train_splits),
                'time_range': None
            },
            'validation': {
                'count': len(val_splits),
                'time_range': None
            },
            'test': {
                'count': len(test_splits),
                'time_range': None
            },
            'gaps': {}
        }
        
        # 训练集时间范围
        if train_splits:
            train_times = [s[time_column] for s in train_splits]
            info['train']['time_range'] = {
                'start': min(train_times),
                'end': max(train_times)
            }
        
        # 验证集时间范围
        if val_splits:
            val_times = [s[time_column] for s in val_splits]
            info['validation']['time_range'] = {
                'start': min(val_times),
                'end': max(val_times)
            }
        
        # 测试集时间范围
        if test_splits:
            test_times = [s[time_column] for s in test_splits]
            info['test']['time_range'] = {
                'start': min(test_times),
                'end': max(test_times)
            }
        
        # 计算间隔
        if train_splits and val_splits:
            train_end = max([s[time_column] for s in train_splits])
            val_start = min([s[time_column] for s in val_splits])
            info['gaps']['train_val_gap_days'] = (val_start - train_end).days
        
        if val_splits and test_splits:
            val_end = max([s[time_column] for s in val_splits])
            test_start = min([s[time_column] for s in test_splits])
            info['gaps']['val_test_gap_days'] = (test_start - val_end).days
        
        return info


# 配置日志
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
