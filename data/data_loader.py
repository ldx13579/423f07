"""
数据加载器模块
用于加载和预处理用户行为日志数据
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List, Optional
from datetime import datetime, timedelta
import os
import sys
import logging

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataLoader:
    """数据加载器类"""
    
    def __init__(self, data_path: str = None):
        """
        初始化数据加载器
        
        参数:
            data_path: 数据路径
        """
        self.data_path = data_path if data_path else config.DATA_PATH.get('raw', 'data/raw/')
        self.behavior_df = None
        self.labels_df = None
    
    def load_behavior_data(self, filepath: str = None,
                            start_date: datetime = None,
                            end_date: datetime = None) -> pd.DataFrame:
        """
        加载用户行为数据
        
        参数:
            filepath: 文件路径（可选）
            start_date: 开始日期（可选，用于过滤）
            end_date: 结束日期（可选，用于过滤）
        
        返回:
            行为数据DataFrame
        """
        if filepath is None:
            # 尝试从默认路径加载
            filepath = os.path.join(self.data_path, 'behavior_data.csv')
        
        logger.info(f"加载行为数据: {filepath}")
        
        try:
            # 根据文件扩展名选择加载方式
            if filepath.endswith('.parquet'):
                df = pd.read_parquet(filepath)
            elif filepath.endswith('.csv'):
                df = pd.read_csv(filepath)
            else:
                # 默认使用CSV
                df = pd.read_csv(filepath)
            
            # 预处理
            df = self._preprocess_behavior_data(df)
            
            # 日期过滤
            if start_date and 'timestamp' in df.columns:
                df = df[df['timestamp'] >= start_date]
            
            if end_date and 'timestamp' in df.columns:
                df = df[df['timestamp'] <= end_date]
            
            self.behavior_df = df
            logger.info(f"行为数据加载完成: {len(df)} 条记录")
            
            return df
        
        except Exception as e:
            logger.error(f"加载行为数据失败: {e}")
            raise
    
    def load_labels_data(self, filepath: str = None) -> pd.DataFrame:
        """
        加载标签数据
        
        参数:
            filepath: 文件路径（可选）
        
        返回:
            标签数据DataFrame
        """
        if filepath is None:
            filepath = os.path.join(self.data_path, 'labels_data.csv')
        
        logger.info(f"加载标签数据: {filepath}")
        
        try:
            if filepath.endswith('.parquet'):
                df = pd.read_parquet(filepath)
            elif filepath.endswith('.csv'):
                df = pd.read_csv(filepath)
            else:
                df = pd.read_csv(filepath)
            
            # 预处理
            df = self._preprocess_labels_data(df)
            
            self.labels_df = df
            logger.info(f"标签数据加载完成: {len(df)} 条记录")
            
            return df
        
        except Exception as e:
            logger.error(f"加载标签数据失败: {e}")
            raise
    
    def _preprocess_behavior_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        预处理行为数据
        
        参数:
            df: 原始行为数据
        
        返回:
            预处理后的数据
        """
        df = df.copy()
        
        # 转换时间戳
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 处理行为类型
        if 'behavior_type' in df.columns:
            # 确保行为类型是字符串
            df['behavior_type'] = df['behavior_type'].astype(str).str.lower()
            
            # 验证行为类型
            valid_behaviors = set(config.BEHAVIOR_TYPES)
            invalid_behaviors = set(df['behavior_type'].unique()) - valid_behaviors
            if invalid_behaviors:
                logger.warning(f"发现无效的行为类型: {invalid_behaviors}")
        
        # 处理价格
        if 'price' in df.columns:
            # 确保价格是数值类型
            df['price'] = pd.to_numeric(df['price'], errors='coerce')
            
            # 填充缺失值
            df['price'] = df['price'].fillna(df['price'].median())
        
        return df
    
    def _preprocess_labels_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        预处理标签数据
        
        参数:
            df: 原始标签数据
        
        返回:
            预处理后的数据
        """
        df = df.copy()
        
        # 转换时间戳
        for col in ['prediction_window_start', 'prediction_window_end']:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        
        # 确保标签是整数
        if 'label' in df.columns:
            df['label'] = df['label'].astype(int)
        
        return df
    
    def generate_sample_data(self, num_users: int = 1000,
                              days: int = 30,
                              seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        生成示例数据（用于测试和演示）
        
        参数:
            num_users: 用户数量
            days: 数据天数
            seed: 随机种子
        
        返回:
            (行为数据, 标签数据)
        """
        np.random.seed(seed)
        
        logger.info(f"生成示例数据: {num_users} 用户, {days} 天")
        
        # 生成用户ID
        user_ids = [f'u{10000 + i:05d}' for i in range(num_users)]
        
        # 生成商品和分类
        num_items = 500
        num_categories = 20
        item_ids = [f'i{1000 + i:04d}' for i in range(num_items)]
        category_ids = [f'c{100 + i:03d}' for i in range(num_categories)]
        
        # 商品到分类的映射
        item_to_category = {item: np.random.choice(category_ids) for item in item_ids}
        
        # 生成行为数据
        behaviors = []
        start_date = datetime.now() - timedelta(days=days)
        
        # 行为类型分布
        behavior_distribution = {
            'click': 0.6,
            'view': 0.2,
            'cart': 0.12,
            'favorite': 0.08
        }
        
        # 设备类型分布
        device_distribution = {
            'mobile': 0.6,
            'desktop': 0.3,
            'tablet': 0.1
        }
        
        # 渠道分布
        channel_distribution = {
            'direct': 0.3,
            'search': 0.35,
            'social': 0.2,
            'ads': 0.15
        }
        
        # 为每个用户生成行为
        for user_id in user_ids:
            # 用户活跃度（决定行为数量）
            activity_level = np.random.exponential(scale=50)
            
            # 用户偏好
            preferred_category = np.random.choice(category_ids)
            price_sensitivity = np.random.uniform(0, 1)  # 0: 不敏感, 1: 敏感
            
            # 生成行为
            num_behaviors = int(max(1, np.random.poisson(activity_level)))
            
            for _ in range(num_behaviors):
                # 随机时间
                days_offset = np.random.randint(0, days)
                hours_offset = np.random.randint(0, 24)
                minutes_offset = np.random.randint(0, 60)
                
                behavior_time = start_date + timedelta(
                    days=days_offset,
                    hours=hours_offset,
                    minutes=minutes_offset
                )
                
                # 行为类型
                behavior_type = np.random.choice(
                    list(behavior_distribution.keys()),
                    p=list(behavior_distribution.values())
                )
                
                # 商品选择（有偏好）
                if np.random.random() < 0.7 and preferred_category:
                    # 70%的概率选择偏好分类的商品
                    preferred_items = [item for item, cat in item_to_category.items() 
                                     if cat == preferred_category]
                    if preferred_items:
                        item_id = np.random.choice(preferred_items)
                    else:
                        item_id = np.random.choice(item_ids)
                else:
                    item_id = np.random.choice(item_ids)
                
                category_id = item_to_category[item_id]
                
                # 价格（根据价格敏感度调整）
                base_price = np.random.uniform(10, 500)
                if price_sensitivity > 0.5:
                    # 价格敏感用户更可能选择低价商品
                    price = base_price * (1 - price_sensitivity * 0.5)
                else:
                    price = base_price
                
                # 设备类型
                device_type = np.random.choice(
                    list(device_distribution.keys()),
                    p=list(device_distribution.values())
                )
                
                # 渠道
                channel = np.random.choice(
                    list(channel_distribution.keys()),
                    p=list(channel_distribution.values())
                )
                
                # 会话ID
                session_id = f's{np.random.randint(10000, 99999)}'
                
                behaviors.append({
                    'user_id': user_id,
                    'item_id': item_id,
                    'behavior_type': behavior_type,
                    'timestamp': behavior_time,
                    'session_id': session_id,
                    'device_type': device_type,
                    'channel': channel,
                    'price': round(price, 2),
                    'category_id': category_id
                })
        
        # 创建行为DataFrame
        behavior_df = pd.DataFrame(behaviors)
        
        # 生成标签数据
        labels = []
        
        # 预测窗口设置
        prediction_window_days = config.TIME_WINDOWS['prediction']
        historical_days = 30  # 历史数据天数
        
        # 找到行为数据的时间范围
        if not behavior_df.empty:
            min_time = behavior_df['timestamp'].min()
            max_time = behavior_df['timestamp'].max()
            
            # 生成多个时间点的标签
            num_time_points = 5
            
            for time_point_idx in range(num_time_points):
                # 计算时间点
                window_end = max_time - timedelta(days=time_point_idx * 7)
                window_start = window_end - timedelta(days=prediction_window_days)
                
                # 确保窗口有效
                if window_start < min_time:
                    continue
                
                for user_id in user_ids:
                    # 获取用户在历史窗口的行为
                    user_history = behavior_df[
                        (behavior_df['user_id'] == user_id) &
                        (behavior_df['timestamp'] < window_start)
                    ]
                    
                    if len(user_history) == 0:
                        continue  # 没有历史行为的用户跳过
                    
                    # 计算用户的转化概率（基于历史行为）
                    # 简单规则：有加购或收藏行为的用户转化概率更高
                    has_cart = len(user_history[user_history['behavior_type'] == 'cart']) > 0
                    has_favorite = len(user_history[user_history['behavior_type'] == 'favorite']) > 0
                    
                    # 基础转化率
                    base_conversion_rate = 0.02  # 2%基础转化率
                    
                    # 调整转化率
                    if has_cart:
                        base_conversion_rate *= 3  # 有加购，转化率x3
                    if has_favorite:
                        base_conversion_rate *= 1.5  # 有收藏，转化率x1.5
                    
                    # 行为数量影响
                    behavior_count = len(user_history)
                    if behavior_count > 50:
                        base_conversion_rate *= 1.2
                    
                    # 限制最大转化率
                    conversion_rate = min(0.8, base_conversion_rate)
                    
                    # 生成标签
                    label = 1 if np.random.random() < conversion_rate else 0
                    
                    # 下单金额（仅当label=1时）
                    order_value = 0
                    if label == 1:
                        # 基于历史价格的平均值
                        avg_price = user_history['price'].mean()
                        order_value = np.random.normal(avg_price * 1.5, avg_price * 0.3)
                        order_value = max(10, order_value)  # 最小订单金额
                    
                    labels.append({
                        'user_id': user_id,
                        'prediction_window_start': window_start,
                        'prediction_window_end': window_end,
                        'label': label,
                        'order_value': round(order_value, 2) if label == 1 else 0
                    })
        
        # 创建标签DataFrame
        labels_df = pd.DataFrame(labels)
        
        # 存储数据
        self.behavior_df = behavior_df
        self.labels_df = labels_df
        
        logger.info(f"示例数据生成完成: 行为数据 {len(behavior_df)} 条, 标签数据 {len(labels_df)} 条")
        
        return behavior_df, labels_df
    
    def save_sample_data(self, output_dir: str = None):
        """
        保存示例数据
        
        参数:
            output_dir: 输出目录
        """
        if output_dir is None:
            output_dir = self.data_path
        
        os.makedirs(output_dir, exist_ok=True)
        
        if self.behavior_df is not None:
            filepath = os.path.join(output_dir, 'behavior_data.csv')
            self.behavior_df.to_csv(filepath, index=False)
            logger.info(f"行为数据已保存到: {filepath}")
        
        if self.labels_df is not None:
            filepath = os.path.join(output_dir, 'labels_data.csv')
            self.labels_df.to_csv(filepath, index=False)
            logger.info(f"标签数据已保存到: {filepath}")
    
    def get_behavior_data(self) -> pd.DataFrame:
        """
        获取行为数据
        
        返回:
            行为数据DataFrame
        """
        return self.behavior_df
    
    def get_labels_data(self) -> pd.DataFrame:
        """
        获取标签数据
        
        返回:
            标签数据DataFrame
        """
        return self.labels_df


class TimeWindowSampler:
    """时间窗口采样器类"""
    
    def __init__(self, historical_days: int = None,
                 prediction_days: int = None,
                 gap_days: int = None):
        """
        初始化时间窗口采样器
        
        参数:
            historical_days: 历史窗口天数
            prediction_days: 预测窗口天数
            gap_days: 间隔天数
        """
        self.historical_days = historical_days if historical_days else max(config.TIME_WINDOWS['historical'])
        self.prediction_days = prediction_days if prediction_days else config.TIME_WINDOWS['prediction']
        self.gap_days = gap_days if gap_days else config.TIME_WINDOWS.get('gap', 1)
    
    def generate_time_splits(self, start_date: datetime,
                              end_date: datetime,
                              step_days: int = 7) -> List[Dict]:
        """
        生成时间分割点
        
        参数:
            start_date: 数据开始日期
            end_date: 数据结束日期
            step_days: 步长（天）
        
        返回:
            时间分割点列表
        """
        splits = []
        
        # 第一个预测窗口的开始时间
        current_prediction_start = start_date + timedelta(days=self.historical_days + self.gap_days)
        
        # 最后一个预测窗口的结束时间
        last_prediction_end = end_date - timedelta(days=self.prediction_days)
        
        while current_prediction_start + timedelta(days=self.prediction_days) <= last_prediction_end:
            # 计算各窗口时间
            prediction_end = current_prediction_start + timedelta(days=self.prediction_days)
            historical_end = current_prediction_start - timedelta(days=self.gap_days)
            historical_start = historical_end - timedelta(days=self.historical_days)
            
            splits.append({
                'historical_start': historical_start,
                'historical_end': historical_end,
                'prediction_start': current_prediction_start,
                'prediction_end': prediction_end
            })
            
            # 移动到下一个时间点
            current_prediction_start += timedelta(days=step_days)
        
        logger.info(f"生成 {len(splits)} 个时间分割点")
        return splits
    
    def prepare_sample_for_split(self, behavior_df: pd.DataFrame,
                                   labels_df: pd.DataFrame,
                                   time_split: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """
        为单个时间分割点准备样本
        
        参数:
            behavior_df: 行为数据
            labels_df: 标签数据
            time_split: 时间分割点
        
        返回:
            (历史行为数据, 特征索引（用户ID）, 标签)
        """
        historical_start = time_split['historical_start']
        historical_end = time_split['historical_end']
        prediction_start = time_split['prediction_start']
        prediction_end = time_split['prediction_end']
        
        # 过滤历史行为数据
        historical_df = behavior_df[
            (behavior_df['timestamp'] >= historical_start) &
            (behavior_df['timestamp'] <= historical_end)
        ].copy()
        
        # 过滤标签数据
        split_labels = labels_df[
            (labels_df['prediction_window_start'] == prediction_start) &
            (labels_df['prediction_window_end'] == prediction_end)
        ].copy()
        
        # 确保标签中有历史行为
        valid_users = set(historical_df['user_id'].unique()) & set(split_labels['user_id'].unique())
        
        historical_df = historical_df[historical_df['user_id'].isin(valid_users)]
        split_labels = split_labels[split_labels['user_id'].isin(valid_users)]
        
        # 获取用户ID列表
        user_ids = sorted(list(valid_users))
        
        # 提取标签
        labels = split_labels.set_index('user_id')['label'].reindex(user_ids)
        
        logger.info(f"时间分割点样本准备完成: {len(user_ids)} 个用户, {len(historical_df)} 条行为记录")
        
        return historical_df, user_ids, labels
