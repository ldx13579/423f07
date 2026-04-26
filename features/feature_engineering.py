"""
特征工程模块
包含时间窗口统计、序列行为编码等特征提取方法
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class TimeWindowFeatures:
    """时间窗口统计特征类"""
    
    def __init__(self, time_windows: List[int] = None, behavior_types: List[str] = None):
        """
        初始化时间窗口特征类
        
        参数:
            time_windows: 时间窗口列表（天），默认使用配置文件中的设置
            behavior_types: 行为类型列表，默认使用配置文件中的设置
        """
        self.time_windows = time_windows if time_windows else config.TIME_WINDOWS['historical']
        self.behavior_types = behavior_types if behavior_types else config.BEHAVIOR_TYPES
        self.time_decay = config.FEATURE_PARAMS['time_decay']
    
    def extract_features(self, df: pd.DataFrame, user_ids: List[str], 
                          end_time: datetime) -> pd.DataFrame:
        """
        提取时间窗口统计特征
        
        参数:
            df: 包含用户行为数据的DataFrame
            user_ids: 需要提取特征的用户ID列表
            end_time: 历史窗口的结束时间
        
        返回:
            包含特征的DataFrame，索引为user_id
        """
        # 确保timestamp列为datetime类型
        if df['timestamp'].dtype != 'datetime64[ns]':
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        features = pd.DataFrame(index=user_ids)
        
        # 对每个时间窗口提取特征
        for window in self.time_windows:
            window_start = end_time - timedelta(days=window)
            window_df = df[(df['timestamp'] >= window_start) & (df['timestamp'] <= end_time)]
            
            # 按用户ID分组
            user_groups = window_df.groupby('user_id')
            
            # 基础统计特征
            window_features = pd.DataFrame(index=user_ids)
            
            # 总行为数
            window_features[f'total_behaviors_{window}d'] = user_groups.size().reindex(user_ids, fill_value=0)
            
            # 每种行为的统计
            for behavior in self.behavior_types:
                behavior_df = window_df[window_df['behavior_type'] == behavior]
                behavior_groups = behavior_df.groupby('user_id')
                
                # 行为数量
                window_features[f'{behavior}_count_{window}d'] = behavior_groups.size().reindex(user_ids, fill_value=0)
                
                # 行为占比
                total = window_features[f'total_behaviors_{window}d']
                window_features[f'{behavior}_ratio_{window}d'] = (
                    window_features[f'{behavior}_count_{window}d'] / total.replace(0, 1)
                )
                
                # 平均价格
                if 'price' in behavior_df.columns:
                    window_features[f'{behavior}_avg_price_{window}d'] = (
                        behavior_groups['price'].mean().reindex(user_ids, fill_value=0)
                    )
                
                # 价格统计
                if 'price' in behavior_df.columns:
                    window_features[f'{behavior}_price_std_{window}d'] = (
                        behavior_groups['price'].std().reindex(user_ids, fill_value=0)
                    )
                    window_features[f'{behavior}_price_max_{window}d'] = (
                        behavior_groups['price'].max().reindex(user_ids, fill_value=0)
                    )
                    window_features[f'{behavior}_price_min_{window}d'] = (
                        behavior_groups['price'].min().reindex(user_ids, fill_value=0)
                    )
            
            # 时间相关特征
            # 最近一次行为距离end_time的时间（小时）
            for behavior in self.behavior_types:
                behavior_df = window_df[window_df['behavior_type'] == behavior]
                behavior_groups = behavior_df.groupby('user_id')
                
                # 最近行为时间
                last_behavior_time = behavior_groups['timestamp'].max().reindex(user_ids)
                hours_since_last = (end_time - last_behavior_time).dt.total_seconds() / 3600
                window_features[f'{behavior}_hours_since_last_{window}d'] = hours_since_last.fillna(window * 24)
                
                # 最早行为时间
                first_behavior_time = behavior_groups['timestamp'].min().reindex(user_ids)
                hours_since_first = (end_time - first_behavior_time).dt.total_seconds() / 3600
                window_features[f'{behavior}_hours_since_first_{window}d'] = hours_since_first.fillna(window * 24)
            
            # 时间衰减统计
            # 计算每个行为的时间衰减权重
            if not window_df.empty:
                window_df = window_df.copy()
                window_df['hours_since'] = (end_time - window_df['timestamp']).dt.total_seconds() / 3600
                window_df['time_weight'] = self.time_decay ** (window_df['hours_since'] / 24)  # 按天衰减
                
                for behavior in self.behavior_types:
                    behavior_df = window_df[window_df['behavior_type'] == behavior]
                    behavior_groups = behavior_df.groupby('user_id')
                    
                    # 加权行为数
                    window_features[f'{behavior}_weighted_count_{window}d'] = (
                        behavior_groups['time_weight'].sum().reindex(user_ids, fill_value=0)
                    )
                    
                    # 加权平均价格
                    if 'price' in behavior_df.columns:
                        def weighted_avg(group):
                            if group['time_weight'].sum() == 0:
                                return 0
                            return (group['price'] * group['time_weight']).sum() / group['time_weight'].sum()
                        
                        window_features[f'{behavior}_weighted_avg_price_{window}d'] = (
                            behavior_groups.apply(weighted_avg).reindex(user_ids, fill_value=0)
                        )
            
            # 活跃度特征
            # 活跃天数
            for behavior in self.behavior_types:
                behavior_df = window_df[window_df['behavior_type'] == behavior]
                if not behavior_df.empty:
                    behavior_df['date'] = behavior_df['timestamp'].dt.date
                    active_days = behavior_df.groupby('user_id')['date'].nunique().reindex(user_ids, fill_value=0)
                    window_features[f'{behavior}_active_days_{window}d'] = active_days
                    
                    # 日均行为数
                    window_features[f'{behavior}_avg_daily_{window}d'] = (
                        window_features[f'{behavior}_count_{window}d'] / active_days.replace(0, 1)
                    )
            
            # 会话特征
            if 'session_id' in window_df.columns:
                for behavior in self.behavior_types:
                    behavior_df = window_df[window_df['behavior_type'] == behavior]
                    behavior_groups = behavior_df.groupby('user_id')
                    
                    # 会话数
                    session_count = behavior_groups['session_id'].nunique().reindex(user_ids, fill_value=0)
                    window_features[f'{behavior}_session_count_{window}d'] = session_count
                    
                    # 每会话平均行为数
                    behavior_count = window_features[f'{behavior}_count_{window}d']
                    window_features[f'{behavior}_avg_per_session_{window}d'] = (
                        behavior_count / session_count.replace(0, 1)
                    )
            
            # 设备和渠道特征
            if 'device_type' in window_df.columns:
                for behavior in self.behavior_types:
                    behavior_df = window_df[window_df['behavior_type'] == behavior]
                    if not behavior_df.empty:
                        # 主要设备类型
                        def get_main_device(group):
                            if group.empty:
                                return 'unknown'
                            return group['device_type'].value_counts().index[0]
                        
                        main_device = behavior_df.groupby('user_id').apply(get_main_device).reindex(user_ids, fill_value='unknown')
                        window_features[f'{behavior}_main_device_{window}d'] = main_device
            
            if 'channel' in window_df.columns:
                for behavior in self.behavior_types:
                    behavior_df = window_df[window_df['behavior_type'] == behavior]
                    if not behavior_df.empty:
                        # 主要渠道
                        def get_main_channel(group):
                            if group.empty:
                                return 'unknown'
                            return group['channel'].value_counts().index[0]
                        
                        main_channel = behavior_df.groupby('user_id').apply(get_main_channel).reindex(user_ids, fill_value='unknown')
                        window_features[f'{behavior}_main_channel_{window}d'] = main_channel
            
            # 商品和分类特征
            if 'item_id' in window_df.columns:
                for behavior in self.behavior_types:
                    behavior_df = window_df[window_df['behavior_type'] == behavior]
                    behavior_groups = behavior_df.groupby('user_id')
                    
                    # 不同商品数
                    unique_items = behavior_groups['item_id'].nunique().reindex(user_ids, fill_value=0)
                    window_features[f'{behavior}_unique_items_{window}d'] = unique_items
                    
                    # 商品重复率（行为数/不同商品数）
                    behavior_count = window_features[f'{behavior}_count_{window}d']
                    window_features[f'{behavior}_item_repeat_ratio_{window}d'] = (
                        behavior_count / unique_items.replace(0, 1)
                    )
            
            if 'category_id' in window_df.columns:
                for behavior in self.behavior_types:
                    behavior_df = window_df[window_df['behavior_type'] == behavior]
                    behavior_groups = behavior_df.groupby('user_id')
                    
                    # 不同分类数
                    unique_categories = behavior_groups['category_id'].nunique().reindex(user_ids, fill_value=0)
                    window_features[f'{behavior}_unique_categories_{window}d'] = unique_categories
                    
                    # 主要分类
                    def get_main_category(group):
                        if group.empty:
                            return 'unknown'
                        return group['category_id'].value_counts().index[0]
                    
                    if not behavior_df.empty:
                        main_category = behavior_df.groupby('user_id').apply(get_main_category).reindex(user_ids, fill_value='unknown')
                        window_features[f'{behavior}_main_category_{window}d'] = main_category
            
            # 时间模式特征
            # 小时分布
            if not window_df.empty:
                window_df = window_df.copy()
                window_df['hour'] = window_df['timestamp'].dt.hour
                
                for behavior in self.behavior_types:
                    behavior_df = window_df[window_df['behavior_type'] == behavior]
                    if not behavior_df.empty:
                        # 高峰小时（行为最多的小时）
                        def get_peak_hour(group):
                            if group.empty:
                                return -1
                            return group['hour'].value_counts().index[0]
                        
                        peak_hour = behavior_df.groupby('user_id').apply(get_peak_hour).reindex(user_ids, fill_value=-1)
                        window_features[f'{behavior}_peak_hour_{window}d'] = peak_hour
                        
                        # 夜间行为比例（22:00-06:00）
                        def night_ratio(group):
                            if len(group) == 0:
                                return 0
                            night_behaviors = group[(group['hour'] >= 22) | (group['hour'] < 6)]
                            return len(night_behaviors) / len(group)
                        
                        night_ratio_df = behavior_df.groupby('user_id').apply(night_ratio).reindex(user_ids, fill_value=0)
                        window_features[f'{behavior}_night_ratio_{window}d'] = night_ratio_df
            
            # 合并到总特征
            features = pd.concat([features, window_features], axis=1)
        
        # 跨窗口特征
        # 计算不同窗口之间的变化率
        for i in range(len(self.time_windows) - 1):
            window1 = self.time_windows[i]
            window2 = self.time_windows[i + 1]
            
            for behavior in self.behavior_types:
                # 行为数变化率
                count1 = features[f'{behavior}_count_{window1}d']
                count2 = features[f'{behavior}_count_{window2}d']
                features[f'{behavior}_count_growth_{window1}d_{window2}d'] = (
                    (count1 - count2) / (count2 + 1)
                )
                
                # 加权行为数变化率
                weighted_count1 = features.get(f'{behavior}_weighted_count_{window1}d', pd.Series(0, index=features.index))
                weighted_count2 = features.get(f'{behavior}_weighted_count_{window2}d', pd.Series(0, index=features.index))
                features[f'{behavior}_weighted_count_growth_{window1}d_{window2}d'] = (
                    (weighted_count1 - weighted_count2) / (weighted_count2 + 1)
                )
        
        return features


class SequenceFeatures:
    """序列行为编码特征类"""
    
    def __init__(self, sequence_length: int = None, behavior_types: List[str] = None):
        """
        初始化序列特征类
        
        参数:
            sequence_length: 序列最大长度，默认使用配置文件中的设置
            behavior_types: 行为类型列表，默认使用配置文件中的设置
        """
        self.sequence_length = sequence_length if sequence_length else config.FEATURE_PARAMS['sequence_length']
        self.behavior_types = behavior_types if behavior_types else config.BEHAVIOR_TYPES
        
        # 行为类型到索引的映射
        self.behavior_to_idx = {b: i for i, b in enumerate(behavior_types)}
        self.idx_to_behavior = {i: b for b, i in self.behavior_to_idx.items()}
    
    def extract_features(self, df: pd.DataFrame, user_ids: List[str],
                          end_time: datetime) -> pd.DataFrame:
        """
        提取序列行为编码特征
        
        参数:
            df: 包含用户行为数据的DataFrame
            user_ids: 需要提取特征的用户ID列表
            end_time: 历史窗口的结束时间
        
        返回:
            包含特征的DataFrame，索引为user_id
        """
        # 确保timestamp列为datetime类型
        if df['timestamp'].dtype != 'datetime64[ns]':
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 过滤end_time之前的行为
        df = df[df['timestamp'] <= end_time].copy()
        
        # 按用户分组
        user_groups = df.groupby('user_id')
        
        features = pd.DataFrame(index=user_ids)
        
        # 序列特征
        for user_id in user_ids:
            if user_id not in user_groups.groups:
                # 没有行为的用户，填充默认值
                self._fill_default_sequence_features(features, user_id)
                continue
            
            user_df = user_groups.get_group(user_id).sort_values('timestamp', ascending=False)
            
            # 取最近的N个行为
            recent_df = user_df.head(self.sequence_length)
            
            # 序列特征
            features.loc[user_id, 'sequence_length'] = len(recent_df)
            
            # 行为类型序列
            behavior_sequence = recent_df['behavior_type'].tolist()
            
            # 最近的K个行为类型（独热编码）
            for i in range(min(self.sequence_length, len(behavior_sequence))):
                behavior = behavior_sequence[i]
                for b in self.behavior_types:
                    features.loc[user_id, f'behavior_{i}_{b}'] = 1 if behavior == b else 0
            
            # 行为转换模式
            # 计算相邻行为的转换
            if len(behavior_sequence) >= 2:
                transitions = []
                for i in range(len(behavior_sequence) - 1):
                    transitions.append(f"{behavior_sequence[i]}->{behavior_sequence[i+1]}")
                
                # 统计常见转换
                transition_counts = pd.Series(transitions).value_counts()
                for transition in transition_counts.index[:5]:  # 取前5个常见转换
                    features.loc[user_id, f'transition_{transition}'] = transition_counts[transition]
            
            # 行为间隔特征
            if len(recent_df) >= 2:
                # 计算相邻行为的时间间隔（秒）
                time_diffs = recent_df['timestamp'].diff().dropna().dt.total_seconds()
                
                features.loc[user_id, 'avg_time_interval'] = time_diffs.mean()
                features.loc[user_id, 'std_time_interval'] = time_diffs.std()
                features.loc[user_id, 'min_time_interval'] = time_diffs.min()
                features.loc[user_id, 'max_time_interval'] = time_diffs.max()
                
                # 最近的时间间隔
                if len(time_diffs) > 0:
                    features.loc[user_id, 'last_time_interval'] = time_diffs.iloc[0]
            
            # 行为模式特征
            # 连续相同行为的次数
            if len(behavior_sequence) >= 2:
                consecutive_counts = []
                current_count = 1
                for i in range(1, len(behavior_sequence)):
                    if behavior_sequence[i] == behavior_sequence[i-1]:
                        current_count += 1
                    else:
                        consecutive_counts.append(current_count)
                        current_count = 1
                consecutive_counts.append(current_count)
                
                if consecutive_counts:
                    features.loc[user_id, 'max_consecutive_behaviors'] = max(consecutive_counts)
                    features.loc[user_id, 'avg_consecutive_behaviors'] = np.mean(consecutive_counts)
            
            # 价格序列特征
            if 'price' in recent_df.columns:
                price_sequence = recent_df['price'].tolist()
                
                # 价格趋势（是否递增/递减）
                if len(price_sequence) >= 2:
                    price_diffs = np.diff(price_sequence)
                    features.loc[user_id, 'price_trend'] = np.sum(price_diffs)
                    features.loc[user_id, 'price_increasing_ratio'] = np.sum(price_diffs > 0) / len(price_diffs)
                    features.loc[user_id, 'price_decreasing_ratio'] = np.sum(price_diffs < 0) / len(price_diffs)
                
                # 价格变化幅度
                if len(price_sequence) >= 2:
                    features.loc[user_id, 'price_volatility'] = np.std(price_sequence) / (np.mean(price_sequence) + 1)
                
                # 最近价格与历史价格的比较
                if len(price_sequence) >= 2:
                    last_price = price_sequence[0]
                    avg_price = np.mean(price_sequence[1:])
                    features.loc[user_id, 'last_price_vs_avg'] = (last_price - avg_price) / (avg_price + 1)
            
            # 会话序列特征
            if 'session_id' in recent_df.columns:
                session_sequence = recent_df['session_id'].tolist()
                
                # 会话变化次数
                session_changes = 0
                for i in range(1, len(session_sequence)):
                    if session_sequence[i] != session_sequence[i-1]:
                        session_changes += 1
                
                features.loc[user_id, 'session_changes'] = session_changes
                
                # 当前会话长度（最近的会话中有多少个行为）
                if len(session_sequence) > 0:
                    current_session = session_sequence[0]
                    current_session_length = 0
                    for s in session_sequence:
                        if s == current_session:
                            current_session_length += 1
                        else:
                            break
                    
                    features.loc[user_id, 'current_session_length'] = current_session_length
        
        # 填充缺失值
        features = self._fill_missing_values(features, user_ids)
        
        return features
    
    def _fill_default_sequence_features(self, features: pd.DataFrame, user_id: str):
        """
        为没有行为的用户填充默认序列特征
        """
        features.loc[user_id, 'sequence_length'] = 0
        
        # 行为类型序列
        for i in range(self.sequence_length):
            for b in self.behavior_types:
                features.loc[user_id, f'behavior_{i}_{b}'] = 0
        
        # 其他特征
        default_features = [
            'avg_time_interval', 'std_time_interval', 'min_time_interval',
            'max_time_interval', 'last_time_interval', 'max_consecutive_behaviors',
            'avg_consecutive_behaviors', 'price_trend', 'price_increasing_ratio',
            'price_decreasing_ratio', 'price_volatility', 'last_price_vs_avg',
            'session_changes', 'current_session_length'
        ]
        
        for feature in default_features:
            features.loc[user_id, feature] = 0
    
    def _fill_missing_values(self, features: pd.DataFrame, user_ids: List[str]) -> pd.DataFrame:
        """
        填充缺失值
        """
        # 对于数值特征，用0填充
        numeric_columns = features.select_dtypes(include=[np.number]).columns
        features[numeric_columns] = features[numeric_columns].fillna(0)
        
        # 对于类别特征，用'unknown'填充
        categorical_columns = features.select_dtypes(include=['object']).columns
        features[categorical_columns] = features[categorical_columns].fillna('unknown')
        
        return features


class UserProfileFeatures:
    """用户画像特征类"""
    
    def __init__(self):
        """初始化用户画像特征类"""
        pass
    
    def extract_features(self, df: pd.DataFrame, user_ids: List[str],
                         end_time: datetime) -> pd.DataFrame:
        """
        提取用户画像特征
        
        参数:
            df: 包含用户行为数据的DataFrame
            user_ids: 需要提取特征的用户ID列表
            end_time: 历史窗口的结束时间
        
        返回:
            包含特征的DataFrame，索引为user_id
        """
        # 确保timestamp列为datetime类型
        if df['timestamp'].dtype != 'datetime64[ns]':
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 过滤end_time之前的行为
        df = df[df['timestamp'] <= end_time].copy()
        
        features = pd.DataFrame(index=user_ids)
        
        if df.empty:
            return features
        
        # 按用户分组
        user_groups = df.groupby('user_id')
        
        # 活跃度特征
        # 总行为数
        features['total_behavior_count'] = user_groups.size().reindex(user_ids, fill_value=0)
        
        # 活跃天数
        df['date'] = df['timestamp'].dt.date
        active_days = df.groupby('user_id')['date'].nunique().reindex(user_ids, fill_value=0)
        features['active_days'] = active_days
        
        # 活跃度评分（行为数/活跃天数）
        features['activity_score'] = features['total_behavior_count'] / active_days.replace(0, 1)
        
        # 首次行为时间距离end_time的天数
        first_behavior_time = user_groups['timestamp'].min().reindex(user_ids)
        features['days_since_first_behavior'] = (end_time - first_behavior_time).dt.days.reindex(user_ids, fill_value=0)
        
        # 最近行为时间距离end_time的天数
        last_behavior_time = user_groups['timestamp'].max().reindex(user_ids)
        features['days_since_last_behavior'] = (end_time - last_behavior_time).dt.days.reindex(user_ids, fill_value=0)
        
        # 用户生命周期（首次行为到最近行为的天数）
        features['user_lifetime_days'] = (last_behavior_time - first_behavior_time).dt.days.reindex(user_ids, fill_value=0)
        
        # 行为偏好特征
        # 各行为类型的占比
        behavior_counts = df.groupby(['user_id', 'behavior_type']).size().unstack(fill_value=0)
        behavior_counts = behavior_counts.reindex(user_ids, fill_value=0)
        
        for behavior in config.BEHAVIOR_TYPES:
            if behavior in behavior_counts.columns:
                features[f'{behavior}_preference'] = behavior_counts[behavior] / features['total_behavior_count'].replace(0, 1)
            else:
                features[f'{behavior}_preference'] = 0
        
        # 价格偏好特征
        if 'price' in df.columns:
            # 平均价格
            features['avg_price'] = user_groups['price'].mean().reindex(user_ids, fill_value=0)
            
            # 价格标准差
            features['price_std'] = user_groups['price'].std().reindex(user_ids, fill_value=0)
            
            # 价格区间偏好
            # 定义价格区间
            df['price_bin'] = pd.cut(df['price'], bins=[0, 50, 100, 200, 500, 1000, float('inf')],
                                     labels=['0-50', '50-100', '100-200', '200-500', '500-1000', '1000+'])
            
            # 主要价格区间
            def get_main_price_bin(group):
                if group.empty:
                    return 'unknown'
                return group['price_bin'].value_counts().index[0]
            
            main_price_bin = df.groupby('user_id').apply(get_main_price_bin).reindex(user_ids, fill_value='unknown')
            features['main_price_bin'] = main_price_bin
        
        # 设备偏好特征
        if 'device_type' in df.columns:
            # 主要设备
            def get_main_device(group):
                if group.empty:
                    return 'unknown'
                return group['device_type'].value_counts().index[0]
            
            main_device = df.groupby('user_id').apply(get_main_device).reindex(user_ids, fill_value='unknown')
            features['main_device'] = main_device
            
            # 设备多样性
            device_diversity = df.groupby('user_id')['device_type'].nunique().reindex(user_ids, fill_value=0)
            features['device_diversity'] = device_diversity
        
        # 渠道偏好特征
        if 'channel' in df.columns:
            # 主要渠道
            def get_main_channel(group):
                if group.empty:
                    return 'unknown'
                return group['channel'].value_counts().index[0]
            
            main_channel = df.groupby('user_id').apply(get_main_channel).reindex(user_ids, fill_value='unknown')
            features['main_channel'] = main_channel
            
            # 渠道多样性
            channel_diversity = df.groupby('user_id')['channel'].nunique().reindex(user_ids, fill_value=0)
            features['channel_diversity'] = channel_diversity
        
        # 时间偏好特征
        # 小时偏好
        df['hour'] = df['timestamp'].dt.hour
        
        def get_preferred_hour(group):
            if group.empty:
                return -1
            return group['hour'].value_counts().index[0]
        
        preferred_hour = df.groupby('user_id').apply(get_preferred_hour).reindex(user_ids, fill_value=-1)
        features['preferred_hour'] = preferred_hour
        
        # 星期偏好
        df['dayofweek'] = df['timestamp'].dt.dayofweek
        
        def get_preferred_dayofweek(group):
            if group.empty:
                return -1
            return group['dayofweek'].value_counts().index[0]
        
        preferred_dayofweek = df.groupby('user_id').apply(get_preferred_dayofweek).reindex(user_ids, fill_value=-1)
        features['preferred_dayofweek'] = preferred_dayofweek
        
        # 商品偏好特征
        if 'category_id' in df.columns:
            # 主要分类
            def get_main_category(group):
                if group.empty:
                    return 'unknown'
                return group['category_id'].value_counts().index[0]
            
            main_category = df.groupby('user_id').apply(get_main_category).reindex(user_ids, fill_value='unknown')
            features['main_category'] = main_category
            
            # 分类多样性
            category_diversity = df.groupby('user_id')['category_id'].nunique().reindex(user_ids, fill_value=0)
            features['category_diversity'] = category_diversity
            
            # 分类集中度（熵值）
            def category_entropy(group):
                if len(group) == 0:
                    return 0
                category_counts = group['category_id'].value_counts()
                proportions = category_counts / category_counts.sum()
                entropy = -np.sum(proportions * np.log2(proportions + 1e-10))
                return entropy
            
            category_entropy_df = df.groupby('user_id').apply(category_entropy).reindex(user_ids, fill_value=0)
            features['category_entropy'] = category_entropy_df
        
        # 会话特征
        if 'session_id' in df.columns:
            # 总会话数
            session_count = user_groups['session_id'].nunique().reindex(user_ids, fill_value=0)
            features['total_session_count'] = session_count
            
            # 平均会话长度
            features['avg_session_length'] = features['total_behavior_count'] / session_count.replace(0, 1)
            
            # 会话间隔（平均会话之间的时间间隔）
            def avg_session_interval(group):
                if len(group) <= 1:
                    return 0
                
                # 获取每个会话的开始时间
                session_start_times = group.groupby('session_id')['timestamp'].min()
                session_start_times = session_start_times.sort_values()
                
                # 计算会话间隔
                if len(session_start_times) <= 1:
                    return 0
                
                intervals = session_start_times.diff().dropna().dt.total_seconds()
                return intervals.mean()
            
            avg_session_interval_df = df.groupby('user_id').apply(avg_session_interval).reindex(user_ids, fill_value=0)
            features['avg_session_interval_seconds'] = avg_session_interval_df
        
        return features


class FeatureEngineer:
    """特征工程主类"""
    
    def __init__(self):
        """初始化特征工程主类"""
        self.time_window_features = TimeWindowFeatures()
        self.sequence_features = SequenceFeatures()
        self.user_profile_features = UserProfileFeatures()
        
        # 用于存储特征名称和类型
        self.feature_info = {
            'numeric': [],
            'categorical': [],
            'binary': []
        }
    
    def extract_all_features(self, df: pd.DataFrame, user_ids: List[str],
                              end_time: datetime) -> pd.DataFrame:
        """
        提取所有特征
        
        参数:
            df: 包含用户行为数据的DataFrame
            user_ids: 需要提取特征的用户ID列表
            end_time: 历史窗口的结束时间
        
        返回:
            包含所有特征的DataFrame，索引为user_id
        """
        # 提取各类特征
        time_window_df = self.time_window_features.extract_features(df, user_ids, end_time)
        sequence_df = self.sequence_features.extract_features(df, user_ids, end_time)
        user_profile_df = self.user_profile_features.extract_features(df, user_ids, end_time)
        
        # 合并所有特征
        all_features = pd.concat([time_window_df, sequence_df, user_profile_df], axis=1)
        
        # 记录特征信息
        self._record_feature_info(all_features)
        
        return all_features
    
    def _record_feature_info(self, features: pd.DataFrame):
        """
        记录特征信息
        """
        # 重置特征信息
        self.feature_info = {
            'numeric': [],
            'categorical': [],
            'binary': []
        }
        
        for column in features.columns:
            # 判断特征类型
            if features[column].dtype in ['int64', 'float64']:
                # 检查是否为二元特征
                unique_values = features[column].dropna().unique()
                if len(unique_values) == 2 and set(unique_values) == {0, 1}:
                    self.feature_info['binary'].append(column)
                else:
                    self.feature_info['numeric'].append(column)
            else:
                self.feature_info['categorical'].append(column)
    
    def get_feature_info(self) -> Dict[str, List[str]]:
        """
        获取特征信息
        
        返回:
            包含各类特征名称的字典
        """
        return self.feature_info
    
    def preprocess_features(self, features: pd.DataFrame, 
                            encoding_method: str = 'target') -> Tuple[pd.DataFrame, Dict]:
        """
        预处理特征（编码、填充缺失值等）
        
        参数:
            features: 原始特征DataFrame
            encoding_method: 类别特征编码方法（'one-hot', 'target', 'label'）
        
        返回:
            预处理后的特征DataFrame和编码器信息
        """
        processed_features = features.copy()
        encoders = {}
        
        # 填充数值特征缺失值
        numeric_columns = self.feature_info['numeric'] + self.feature_info['binary']
        for col in numeric_columns:
            if col in processed_features.columns:
                processed_features[col] = processed_features[col].fillna(0)
        
        # 处理类别特征
        categorical_columns = self.feature_info['categorical']
        for col in categorical_columns:
            if col in processed_features.columns:
                # 填充缺失值
                processed_features[col] = processed_features[col].fillna('unknown')
                
                # 编码
                if encoding_method == 'label':
                    # 标签编码
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    processed_features[col] = le.fit_transform(processed_features[col].astype(str))
                    encoders[col] = {'type': 'label', 'encoder': le}
                
                elif encoding_method == 'one-hot':
                    # 独热编码
                    dummies = pd.get_dummies(processed_features[col], prefix=col, drop_first=True)
                    processed_features = pd.concat([processed_features.drop(col, axis=1), dummies], axis=1)
                    encoders[col] = {'type': 'one-hot', 'columns': list(dummies.columns)}
                
                elif encoding_method == 'target':
                    # 目标编码（这里只记录，需要在训练时结合标签）
                    encoders[col] = {'type': 'target', 'mean_values': {}}
        
        return processed_features, encoders
