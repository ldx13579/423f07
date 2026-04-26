"""
反哺机制模块
实现预测结果追踪、实际结果收集、模型更新策略和性能监控
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from datetime import datetime, timedelta
import os
import sys
import json
import logging
from collections import defaultdict

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PredictionStore:
    """预测结果存储类"""
    
    def __init__(self, storage_path: str = None):
        """
        初始化预测结果存储
        
        参数:
            storage_path: 存储路径
        """
        self.storage_path = storage_path if storage_path else os.path.join(
            config.DATA_PATH.get('results', 'results/'),
            'predictions'
        )
        os.makedirs(self.storage_path, exist_ok=True)
        
        # 内存中的预测缓存
        self.prediction_cache = {}
    
    def store_prediction(self, user_id: str, prediction_time: datetime,
                          prediction_proba: float, prediction_label: int,
                          features: Dict = None, model_version: str = 'v1.0') -> bool:
        """
        存储单个预测结果
        
        参数:
            user_id: 用户ID
            prediction_time: 预测时间
            prediction_proba: 预测概率
            prediction_label: 预测标签
            features: 用于预测的特征（可选）
            model_version: 模型版本
        
        返回:
            是否成功存储
        """
        try:
            prediction_record = {
                'user_id': user_id,
                'prediction_time': prediction_time.isoformat(),
                'prediction_proba': float(prediction_proba),
                'prediction_label': int(prediction_label),
                'model_version': model_version,
                'features': features if features else {},
                'actual_outcome': None,
                'actual_time': None,
                'feedback_status': 'pending'  # pending, matched, mismatched, no_outcome
            }
            
            # 生成唯一ID
            prediction_id = f"{user_id}_{prediction_time.strftime('%Y%m%d%H%M%S')}"
            prediction_record['prediction_id'] = prediction_id
            
            # 存储到内存缓存
            self.prediction_cache[prediction_id] = prediction_record
            
            # 持久化存储（按日期分区）
            date_str = prediction_time.strftime('%Y-%m-%d')
            date_path = os.path.join(self.storage_path, date_str)
            os.makedirs(date_path, exist_ok=True)
            
            # 追加到文件
            file_path = os.path.join(date_path, f'predictions_{user_id}.json')
            with open(file_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(prediction_record, ensure_ascii=False) + '\n')
            
            logger.info(f"预测结果已存储: prediction_id={prediction_id}")
            return True
        
        except Exception as e:
            logger.error(f"存储预测结果失败: {e}")
            return False
    
    def store_batch_predictions(self, predictions_df: pd.DataFrame,
                                  prediction_time: datetime,
                                  model_version: str = 'v1.0') -> int:
        """
        批量存储预测结果
        
        参数:
            predictions_df: 包含预测结果的DataFrame，需要包含user_id列
            prediction_time: 预测时间
            model_version: 模型版本
        
        返回:
            成功存储的数量
        """
        success_count = 0
        
        for idx, row in predictions_df.iterrows():
            user_id = row.get('user_id', f'unknown_{idx}')
            prediction_proba = row.get('prediction_proba', 0.5)
            prediction_label = row.get('prediction_label', int(prediction_proba >= 0.5))
            
            # 提取特征（除了预测相关列）
            features = row.drop(['user_id', 'prediction_proba', 'prediction_label'], errors='ignore').to_dict()
            
            success = self.store_prediction(
                user_id=user_id,
                prediction_time=prediction_time,
                prediction_proba=prediction_proba,
                prediction_label=prediction_label,
                features=features,
                model_version=model_version
            )
            
            if success:
                success_count += 1
        
        logger.info(f"批量存储预测结果完成: 成功{success_count}条")
        return success_count
    
    def get_pending_predictions(self, start_time: datetime = None,
                                  end_time: datetime = None) -> List[Dict]:
        """
        获取待反馈的预测结果
        
        参数:
            start_time: 开始时间（可选）
            end_time: 结束时间（可选）
        
        返回:
            待反馈的预测记录列表
        """
        pending_predictions = []
        
        for pred_id, record in self.prediction_cache.items():
            if record['feedback_status'] == 'pending':
                pred_time = datetime.fromisoformat(record['prediction_time'])
                
                # 检查时间范围
                time_in_range = True
                if start_time and pred_time < start_time:
                    time_in_range = False
                if end_time and pred_time > end_time:
                    time_in_range = False
                
                if time_in_range:
                    pending_predictions.append(record)
        
        return pending_predictions
    
    def update_feedback(self, prediction_id: str, actual_outcome: int,
                        actual_time: datetime = None) -> bool:
        """
        更新预测结果的实际反馈
        
        参数:
            prediction_id: 预测ID
            actual_outcome: 实际结果（1：下单，0：未下单）
            actual_time: 实际发生时间（可选）
        
        返回:
            是否成功更新
        """
        try:
            if prediction_id not in self.prediction_cache:
                logger.warning(f"预测ID不存在: {prediction_id}")
                return False
            
            record = self.prediction_cache[prediction_id]
            
            # 更新实际结果
            record['actual_outcome'] = int(actual_outcome)
            record['actual_time'] = actual_time.isoformat() if actual_time else None
            
            # 判断预测是否正确
            prediction_label = record['prediction_label']
            if actual_outcome == prediction_label:
                record['feedback_status'] = 'matched'
            else:
                record['feedback_status'] = 'mismatched'
            
            # 更新缓存
            self.prediction_cache[prediction_id] = record
            
            # 持久化更新（重新写入整个文件，实际生产中可能需要数据库）
            # 这里简化处理，实际生产建议使用数据库
            logger.info(f"反馈已更新: prediction_id={prediction_id}, status={record['feedback_status']}")
            return True
        
        except Exception as e:
            logger.error(f"更新反馈失败: {e}")
            return False
    
    def get_feedback_data(self, start_time: datetime = None,
                          end_time: datetime = None,
                          status: List[str] = None) -> pd.DataFrame:
        """
        获取反馈数据
        
        参数:
            start_time: 开始时间（可选）
            end_time: 结束时间（可选）
            status: 反馈状态列表（可选）
        
        返回:
            包含反馈数据的DataFrame
        """
        feedback_records = []
        
        for pred_id, record in self.prediction_cache.items():
            # 检查状态
            if status and record['feedback_status'] not in status:
                continue
            
            # 检查时间范围
            pred_time = datetime.fromisoformat(record['prediction_time'])
            time_in_range = True
            if start_time and pred_time < start_time:
                time_in_range = False
            if end_time and pred_time > end_time:
                time_in_range = False
            
            if time_in_range:
                feedback_records.append(record)
        
        if feedback_records:
            return pd.DataFrame(feedback_records)
        else:
            return pd.DataFrame()


class OutcomeCollector:
    """实际结果收集器类"""
    
    def __init__(self, prediction_store: PredictionStore = None):
        """
        初始化实际结果收集器
        
        参数:
            prediction_store: 预测结果存储实例
        """
        self.prediction_store = prediction_store if prediction_store else PredictionStore()
    
    def collect_from_order_data(self, orders_df: pd.DataFrame,
                                 prediction_window: int = 7) -> int:
        """
        从订单数据收集实际结果
        
        参数:
            orders_df: 订单数据DataFrame，需要包含user_id, order_time列
            prediction_window: 预测窗口（天）
        
        返回:
            成功匹配的数量
        """
        matched_count = 0
        
        # 获取待反馈的预测
        pending_predictions = self.prediction_store.get_pending_predictions()
        
        if not pending_predictions:
            logger.info("没有待反馈的预测")
            return 0
        
        # 按用户ID分组订单
        user_orders = defaultdict(list)
        for idx, row in orders_df.iterrows():
            user_id = row['user_id']
            order_time = pd.to_datetime(row['order_time'])
            user_orders[user_id].append(order_time)
        
        # 检查每个预测
        for record in pending_predictions:
            user_id = record['user_id']
            prediction_time = datetime.fromisoformat(record['prediction_time'])
            prediction_id = record['prediction_id']
            
            # 计算预测窗口结束时间
            window_end = prediction_time + timedelta(days=prediction_window)
            
            # 检查该用户是否有订单在预测窗口内
            actual_outcome = 0
            actual_time = None
            
            if user_id in user_orders:
                for order_time in user_orders[user_id]:
                    if prediction_time < order_time <= window_end:
                        actual_outcome = 1
                        actual_time = order_time
                        break
            
            # 更新反馈
            if actual_outcome == 1 or (datetime.now() > window_end):
                # 只有当有订单或窗口已过期时才更新
                success = self.prediction_store.update_feedback(
                    prediction_id=prediction_id,
                    actual_outcome=actual_outcome,
                    actual_time=actual_time
                )
                
                if success:
                    matched_count += 1
        
        logger.info(f"从订单数据收集反馈完成: 匹配{matched_count}条")
        return matched_count
    
    def collect_from_behavior_data(self, behavior_df: pd.DataFrame,
                                     prediction_window: int = 7) -> int:
        """
        从行为数据收集实际结果（检查是否有购买行为）
        
        参数:
            behavior_df: 行为数据DataFrame，需要包含user_id, timestamp, behavior_type列
            prediction_window: 预测窗口（天）
        
        返回:
            成功匹配的数量
        """
        matched_count = 0
        
        # 获取待反馈的预测
        pending_predictions = self.prediction_store.get_pending_predictions()
        
        if not pending_predictions:
            logger.info("没有待反馈的预测")
            return 0
        
        # 按用户ID分组购买行为
        user_purchases = defaultdict(list)
        purchase_behaviors = behavior_df[behavior_df['behavior_type'] == 'purchase']
        
        for idx, row in purchase_behaviors.iterrows():
            user_id = row['user_id']
            purchase_time = pd.to_datetime(row['timestamp'])
            user_purchases[user_id].append(purchase_time)
        
        # 检查每个预测
        for record in pending_predictions:
            user_id = record['user_id']
            prediction_time = datetime.fromisoformat(record['prediction_time'])
            prediction_id = record['prediction_id']
            
            # 计算预测窗口结束时间
            window_end = prediction_time + timedelta(days=prediction_window)
            
            # 检查该用户是否有购买行为在预测窗口内
            actual_outcome = 0
            actual_time = None
            
            if user_id in user_purchases:
                for purchase_time in user_purchases[user_id]:
                    if prediction_time < purchase_time <= window_end:
                        actual_outcome = 1
                        actual_time = purchase_time
                        break
            
            # 更新反馈
            if actual_outcome == 1 or (datetime.now() > window_end):
                success = self.prediction_store.update_feedback(
                    prediction_id=prediction_id,
                    actual_outcome=actual_outcome,
                    actual_time=actual_time
                )
                
                if success:
                    matched_count += 1
        
        logger.info(f"从行为数据收集反馈完成: 匹配{matched_count}条")
        return matched_count
    
    def simulate_outcomes(self, accuracy: float = 0.8,
                          prediction_window: int = 7) -> int:
        """
        模拟实际结果（用于测试）
        
        参数:
            accuracy: 模拟的准确率
            prediction_window: 预测窗口（天）
        
        返回:
            模拟的数量
        """
        matched_count = 0
        
        # 获取待反馈的预测
        pending_predictions = self.prediction_store.get_pending_predictions()
        
        if not pending_predictions:
            logger.info("没有待反馈的预测")
            return 0
        
        for record in pending_predictions:
            prediction_id = record['prediction_id']
            prediction_label = record['prediction_label']
            
            # 模拟实际结果
            if np.random.random() < accuracy:
                # 预测正确
                actual_outcome = prediction_label
            else:
                # 预测错误
                actual_outcome = 1 - prediction_label
            
            # 模拟实际时间
            prediction_time = datetime.fromisoformat(record['prediction_time'])
            actual_time = prediction_time + timedelta(
                days=np.random.randint(1, prediction_window + 1),
                hours=np.random.randint(0, 24)
            )
            
            # 更新反馈
            success = self.prediction_store.update_feedback(
                prediction_id=prediction_id,
                actual_outcome=actual_outcome,
                actual_time=actual_time
            )
            
            if success:
                matched_count += 1
        
        logger.info(f"模拟反馈完成: 模拟{matched_count}条")
        return matched_count


class ModelUpdater:
    """模型更新器类"""
    
    def __init__(self, update_frequency: int = None,
                 min_feedback_samples: int = None,
                 performance_threshold: float = None):
        """
        初始化模型更新器
        
        参数:
            update_frequency: 更新频率（天）
            min_feedback_samples: 最小反馈样本数
            performance_threshold: 性能提升阈值
        """
        self.update_frequency = update_frequency if update_frequency else config.FEEDBACK_PARAMS['update_frequency']
        self.min_feedback_samples = min_feedback_samples if min_feedback_samples else config.FEEDBACK_PARAMS['min_feedback_samples']
        self.performance_threshold = performance_threshold if performance_threshold else config.FEEDBACK_PARAMS['performance_threshold']
        
        self.last_update_time = None
        self.update_history = []
    
    def should_update(self, feedback_data: pd.DataFrame,
                       current_performance: Dict = None,
                       new_performance: Dict = None) -> Tuple[bool, str]:
        """
        判断是否应该更新模型
        
        参数:
            feedback_data: 反馈数据
            current_performance: 当前模型性能（可选）
            new_performance: 新模型性能（可选）
        
        返回:
            (是否应该更新, 原因)
        """
        reasons = []
        
        # 检查时间频率
        if self.last_update_time:
            days_since_update = (datetime.now() - self.last_update_time).days
            if days_since_update < self.update_frequency:
                reasons.append(f"距离上次更新不足{self.update_frequency}天")
        
        # 检查反馈样本数量
        if len(feedback_data) < self.min_feedback_samples:
            reasons.append(f"反馈样本数({len(feedback_data)})不足最小要求({self.min_feedback_samples})")
        
        # 检查性能提升（如果提供了性能数据）
        if current_performance and new_performance:
            current_auc = current_performance.get('auc', 0)
            new_auc = new_performance.get('auc', 0)
            improvement = new_auc - current_auc
            
            if improvement < self.performance_threshold:
                reasons.append(f"性能提升({improvement:.4f})未达到阈值({self.performance_threshold})")
        
        # 判断结果
        if reasons:
            return False, "; ".join(reasons)
        else:
            return True, "满足所有更新条件"
    
    def prepare_training_data(self, feedback_data: pd.DataFrame,
                               original_features: Dict = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        准备训练数据
        
        参数:
            feedback_data: 反馈数据
            original_features: 原始特征（可选，用于补充）
        
        返回:
            (特征DataFrame, 标签Series)
        """
        # 筛选已获取反馈的数据
        valid_feedback = feedback_data[
            feedback_data['feedback_status'].isin(['matched', 'mismatched'])
        ].copy()
        
        if valid_feedback.empty:
            logger.warning("没有有效的反馈数据")
            return pd.DataFrame(), pd.Series()
        
        # 提取特征和标签
        # 从features列提取特征
        features_list = []
        labels = []
        
        for idx, row in valid_feedback.iterrows():
            features = row.get('features', {})
            
            # 如果有原始特征，合并
            if original_features and row['user_id'] in original_features:
                features.update(original_features[row['user_id']])
            
            features_list.append(features)
            labels.append(row['actual_outcome'])
        
        # 转换为DataFrame
        X = pd.DataFrame(features_list)
        y = pd.Series(labels, name='label')
        
        logger.info(f"准备训练数据完成: {len(X)}条样本")
        return X, y
    
    def update_model(self, current_model, feedback_data: pd.DataFrame,
                     original_features: Dict = None,
                     online_learning: bool = False) -> Tuple[object, Dict]:
        """
        更新模型
        
        参数:
            current_model: 当前模型
            feedback_data: 反馈数据
            original_features: 原始特征（可选）
            online_learning: 是否使用在线学习
        
        返回:
            (更新后的模型, 更新信息)
        """
        update_info = {
            'update_time': datetime.now().isoformat(),
            'feedback_samples': len(feedback_data),
            'online_learning': online_learning,
            'success': False,
            'message': ''
        }
        
        try:
            # 准备训练数据
            X_new, y_new = self.prepare_training_data(feedback_data, original_features)
            
            if X_new.empty:
                update_info['message'] = "没有有效的训练数据"
                return current_model, update_info
            
            # 检查是否应该更新
            should_update, reason = self.should_update(feedback_data)
            if not should_update:
                update_info['message'] = f"不满足更新条件: {reason}"
                return current_model, update_info
            
            # 更新模型
            if online_learning:
                # 在线学习：使用新数据增量更新模型
                updated_model = self._online_update(current_model, X_new, y_new)
                update_info['message'] = "在线学习更新完成"
            else:
                # 全量更新：重新训练（需要原始训练数据，这里简化处理）
                # 实际生产中应该合并历史数据和新数据
                updated_model = current_model  # 简化：返回原模型
                update_info['message'] = "全量更新需要原始训练数据，已跳过"
            
            # 更新状态
            self.last_update_time = datetime.now()
            self.update_history.append({
                'update_time': datetime.now().isoformat(),
                'samples_used': len(X_new),
                'online_learning': online_learning
            })
            
            update_info['success'] = True
            logger.info(f"模型更新完成: {update_info['message']}")
            
            return updated_model, update_info
        
        except Exception as e:
            update_info['message'] = f"更新失败: {e}"
            logger.error(f"模型更新失败: {e}")
            return current_model, update_info
    
    def _online_update(self, model, X_new: pd.DataFrame, y_new: pd.Series):
        """
        在线学习更新模型
        
        参数:
            model: 当前模型
            X_new: 新特征
            y_new: 新标签
        
        返回:
            更新后的模型
        """
        # 注意：XGBoost和LightGBM的在线学习支持有限
        # 这里提供一个简化的实现框架
        
        # 检查模型类型
        if hasattr(model, 'model_type'):
            model_type = model.model_type
            
            if model_type == 'lightgbm':
                # LightGBM支持继续训练
                try:
                    import lightgbm as lgb
                    
                    # 创建新的数据集
                    dtrain = lgb.Dataset(X_new, label=y_new, free_raw_data=False)
                    
                    # 继续训练
                    # 注意：这里需要使用model.model对象（底层的LightGBM模型）
                    if hasattr(model, 'model') and model.model is not None:
                        # 使用init_model继续训练
                        updated_booster = lgb.train(
                            model.params,
                            dtrain,
                            num_boost_round=50,  # 增量训练的轮数
                            init_model=model.model
                        )
                        model.model = updated_booster
                    
                    return model
                
                except Exception as e:
                    logger.warning(f"LightGBM在线更新失败: {e}")
                    return model
            
            elif model_type == 'xgboost':
                # XGBoost的在线更新支持较复杂
                # 这里简化处理，实际生产中可能需要使用其他方法
                logger.warning("XGBoost在线更新功能有限，建议使用全量更新")
                return model
        
        # 默认返回原模型
        return model
    
    def get_update_history(self) -> List[Dict]:
        """
        获取更新历史
        
        返回:
            更新历史列表
        """
        return self.update_history


class PerformanceMonitor:
    """性能监控器类"""
    
    def __init__(self, alert_thresholds: Dict = None):
        """
        初始化性能监控器
        
        参数:
            alert_thresholds: 告警阈值字典
        """
        self.alert_thresholds = alert_thresholds if alert_thresholds else {
            'auc_drop': 0.05,  # AUC下降超过5%告警
            'recall_drop': 0.1,  # 召回率下降超过10%告警
            'precision_drop': 0.1,  # 精确率下降超过10%告警
            'prediction_drift': 0.1  # 预测分布漂移超过10%告警
        }
        
        self.performance_history = []
        self.alerts = []
    
    def track_performance(self, model_name: str, metrics: Dict,
                          timestamp: datetime = None) -> Dict:
        """
        跟踪模型性能
        
        参数:
            model_name: 模型名称
            metrics: 性能指标字典
            timestamp: 时间戳（可选）
        
        返回:
            性能记录
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        performance_record = {
            'model_name': model_name,
            'timestamp': timestamp.isoformat(),
            'metrics': metrics
        }
        
        self.performance_history.append(performance_record)
        logger.info(f"性能已记录: model={model_name}, auc={metrics.get('auc', 'N/A')}")
        
        return performance_record
    
    def check_drift(self, current_predictions: np.ndarray,
                    baseline_predictions: np.ndarray = None) -> Dict:
        """
        检查预测分布漂移
        
        参数:
            current_predictions: 当前预测概率
            baseline_predictions: 基线预测概率（可选，使用历史数据）
        
        返回:
            漂移检测结果
        """
        drift_result = {
            'drift_detected': False,
            'metrics': {},
            'alerts': []
        }
        
        try:
            # 如果没有提供基线，使用历史数据
            if baseline_predictions is None and len(self.performance_history) > 0:
                # 从历史记录中提取基线（简化处理）
                # 实际生产中应该保存历史预测分布
                baseline_mean = 0.5
                baseline_std = 0.2
            else:
                baseline_mean = np.mean(baseline_predictions) if baseline_predictions is not None else 0.5
                baseline_std = np.std(baseline_predictions) if baseline_predictions is not None else 0.2
            
            # 计算当前统计量
            current_mean = np.mean(current_predictions)
            current_std = np.std(current_predictions)
            
            # 计算漂移指标
            mean_shift = abs(current_mean - baseline_mean)
            std_shift = abs(current_std - baseline_std)
            
            drift_result['metrics'] = {
                'baseline_mean': baseline_mean,
                'baseline_std': baseline_std,
                'current_mean': current_mean,
                'current_std': current_std,
                'mean_shift': mean_shift,
                'std_shift': std_shift
            }
            
            # 检查是否超过阈值
            threshold = self.alert_thresholds.get('prediction_drift', 0.1)
            
            if mean_shift > threshold:
                drift_result['drift_detected'] = True
                drift_result['alerts'].append({
                    'type': 'mean_shift',
                    'message': f"预测均值漂移: {mean_shift:.4f} > 阈值 {threshold}",
                    'severity': 'warning' if mean_shift < threshold * 2 else 'critical'
                })
            
            if std_shift > threshold:
                drift_result['drift_detected'] = True
                drift_result['alerts'].append({
                    'type': 'std_shift',
                    'message': f"预测标准差漂移: {std_shift:.4f} > 阈值 {threshold}",
                    'severity': 'warning' if std_shift < threshold * 2 else 'critical'
                })
            
            if drift_result['drift_detected']:
                for alert in drift_result['alerts']:
                    self.alerts.append({
                        'timestamp': datetime.now().isoformat(),
                        **alert
                    })
                    logger.warning(f"漂移告警: {alert['message']}")
        
        except Exception as e:
            logger.error(f"漂移检测失败: {e}")
        
        return drift_result
    
    def compare_with_baseline(self, current_metrics: Dict,
                               baseline_metrics: Dict = None) -> Dict:
        """
        与基线性能比较
        
        参数:
            current_metrics: 当前性能指标
            baseline_metrics: 基线性能指标（可选，使用历史最佳）
        
        返回:
            比较结果
        """
        comparison_result = {
            'performance_drop': False,
            'metrics_comparison': {},
            'alerts': []
        }
        
        try:
            # 如果没有提供基线，使用历史最佳
            if baseline_metrics is None and len(self.performance_history) > 0:
                # 找到历史最佳AUC
                best_auc = 0
                baseline_metrics = {}
                for record in self.performance_history:
                    auc = record['metrics'].get('auc', 0)
                    if auc > best_auc:
                        best_auc = auc
                        baseline_metrics = record['metrics']
            
            if not baseline_metrics:
                comparison_result['message'] = "没有基线数据进行比较"
                return comparison_result
            
            # 比较关键指标
            key_metrics = ['auc', 'pr_auc']
            
            for metric in key_metrics:
                current = current_metrics.get(metric, 0)
                baseline = baseline_metrics.get(metric, 0)
                
                if baseline > 0:
                    drop = (baseline - current) / baseline
                else:
                    drop = 0
                
                comparison_result['metrics_comparison'][metric] = {
                    'current': current,
                    'baseline': baseline,
                    'drop': drop
                }
                
                # 检查是否超过阈值
                threshold = self.alert_thresholds.get(f'{metric}_drop', 0.05)
                
                if drop > threshold:
                    comparison_result['performance_drop'] = True
                    comparison_result['alerts'].append({
                        'type': f'{metric}_drop',
                        'message': f"{metric.upper()}下降: {drop:.2%} > 阈值 {threshold:.0%}",
                        'severity': 'warning' if drop < threshold * 2 else 'critical'
                    })
            
            # 记录告警
            if comparison_result['performance_drop']:
                for alert in comparison_result['alerts']:
                    self.alerts.append({
                        'timestamp': datetime.now().isoformat(),
                        **alert
                    })
                    logger.warning(f"性能下降告警: {alert['message']}")
        
        except Exception as e:
            logger.error(f"性能比较失败: {e}")
        
        return comparison_result
    
    def get_alerts(self, severity: str = None) -> List[Dict]:
        """
        获取告警
        
        参数:
            severity: 告警级别（可选）
        
        返回:
            告警列表
        """
        if severity:
            return [alert for alert in self.alerts if alert.get('severity') == severity]
        else:
            return self.alerts
    
    def get_performance_history(self, model_name: str = None) -> pd.DataFrame:
        """
        获取性能历史
        
        参数:
            model_name: 模型名称（可选）
        
        返回:
            性能历史DataFrame
        """
        records = self.performance_history
        
        if model_name:
            records = [r for r in records if r.get('model_name') == model_name]
        
        if not records:
            return pd.DataFrame()
        
        # 转换为DataFrame
        rows = []
        for record in records:
            row = {
                'model_name': record['model_name'],
                'timestamp': record['timestamp']
            }
            # 展开metrics
            for key, value in record['metrics'].items():
                if isinstance(value, (int, float)):
                    row[key] = value
            rows.append(row)
        
        return pd.DataFrame(rows)


class FeedbackLoop:
    """反哺循环主类"""
    
    def __init__(self, prediction_store: PredictionStore = None,
                 outcome_collector: OutcomeCollector = None,
                 model_updater: ModelUpdater = None,
                 performance_monitor: PerformanceMonitor = None):
        """
        初始化反哺循环
        
        参数:
            prediction_store: 预测结果存储
            outcome_collector: 实际结果收集器
            model_updater: 模型更新器
            performance_monitor: 性能监控器
        """
        self.prediction_store = prediction_store if prediction_store else PredictionStore()
        self.outcome_collector = outcome_collector if outcome_collector else OutcomeCollector(self.prediction_store)
        self.model_updater = model_updater if model_updater else ModelUpdater()
        self.performance_monitor = performance_monitor if performance_monitor else PerformanceMonitor()
        
        self.is_running = False
    
    def run_cycle(self, current_model, orders_df: pd.DataFrame = None,
                  behavior_df: pd.DataFrame = None,
                  original_features: Dict = None,
                  simulate: bool = False) -> Dict:
        """
        运行一次反哺循环
        
        参数:
            current_model: 当前模型
            orders_df: 订单数据（可选）
            behavior_df: 行为数据（可选）
            original_features: 原始特征（可选）
            simulate: 是否模拟结果（用于测试）
        
        返回:
            循环结果
        """
        cycle_result = {
            'cycle_time': datetime.now().isoformat(),
            'steps': {},
            'alerts': [],
            'model_updated': False
        }
        
        try:
            # Step 1: 收集实际结果
            logger.info("Step 1: 收集实际结果")
            
            collected_count = 0
            if simulate:
                collected_count = self.outcome_collector.simulate_outcomes()
            else:
                if orders_df is not None:
                    collected_count += self.outcome_collector.collect_from_order_data(orders_df)
                if behavior_df is not None:
                    collected_count += self.outcome_collector.collect_from_behavior_data(behavior_df)
            
            cycle_result['steps']['collect_outcomes'] = {
                'collected_count': collected_count
            }
            
            # Step 2: 获取反馈数据
            logger.info("Step 2: 获取反馈数据")
            
            feedback_data = self.prediction_store.get_feedback_data(
                status=['matched', 'mismatched']
            )
            
            cycle_result['steps']['get_feedback'] = {
                'feedback_count': len(feedback_data)
            }
            
            if len(feedback_data) == 0:
                cycle_result['message'] = "没有反馈数据，跳过后续步骤"
                return cycle_result
            
            # Step 3: 计算基于反馈的性能指标
            logger.info("Step 3: 计算反馈性能指标")
            
            from evaluation.metrics import ClassificationMetrics
            metrics_calculator = ClassificationMetrics()
            
            # 从反馈数据提取预测和实际结果
            y_pred_proba = feedback_data['prediction_proba'].values
            y_true = feedback_data['actual_outcome'].values
            
            feedback_metrics = metrics_calculator.calculate_all_metrics(y_true, y_pred_proba)
            
            # 跟踪性能
            self.performance_monitor.track_performance(
                model_name=getattr(current_model, 'model_type', 'unknown'),
                metrics=feedback_metrics
            )
            
            cycle_result['steps']['calculate_metrics'] = {
                'auc': feedback_metrics.get('auc', 0),
                'best_f1': feedback_metrics.get('best_thresholds', {}).get('f1', {}).get('f1', 0)
            }
            
            # Step 4: 性能监控和漂移检测
            logger.info("Step 4: 性能监控和漂移检测")
            
            # 检查预测分布漂移
            drift_result = self.performance_monitor.check_drift(y_pred_proba)
            
            # 与基线比较
            comparison_result = self.performance_monitor.compare_with_baseline(feedback_metrics)
            
            cycle_result['steps']['monitoring'] = {
                'drift_detected': drift_result['drift_detected'],
                'performance_drop': comparison_result['performance_drop'],
                'alerts_count': len(drift_result['alerts']) + len(comparison_result['alerts'])
            }
            
            # 收集告警
            cycle_result['alerts'] = self.performance_monitor.get_alerts()
            
            # Step 5: 模型更新决策
            logger.info("Step 5: 模型更新决策")
            
            should_update, reason = self.model_updater.should_update(feedback_data)
            
            cycle_result['steps']['update_decision'] = {
                'should_update': should_update,
                'reason': reason
            }
            
            if should_update:
                # 执行模型更新
                logger.info("Step 6: 执行模型更新")
                
                updated_model, update_info = self.model_updater.update_model(
                    current_model=current_model,
                    feedback_data=feedback_data,
                    original_features=original_features,
                    online_learning=config.FEEDBACK_PARAMS.get('online_learning', True)
                )
                
                cycle_result['steps']['model_update'] = update_info
                cycle_result['model_updated'] = update_info['success']
                
                if update_info['success']:
                    cycle_result['updated_model'] = updated_model
            
            else:
                cycle_result['message'] = f"跳过模型更新: {reason}"
            
            logger.info("反哺循环完成")
            
        except Exception as e:
            cycle_result['error'] = str(e)
            logger.error(f"反哺循环失败: {e}")
        
        return cycle_result
    
    def start_continuous_cycle(self, interval_hours: int = 24,
                                 current_model = None,
                                 data_callback: Callable = None):
        """
        启动持续反哺循环（实际生产中建议使用调度器如Airflow）
        
        参数:
            interval_hours: 循环间隔（小时）
            current_model: 当前模型
            data_callback: 获取数据的回调函数
        """
        import time
        
        if self.is_running:
            logger.warning("反哺循环已在运行")
            return
        
        self.is_running = True
        logger.info(f"启动持续反哺循环，间隔: {interval_hours}小时")
        
        try:
            while self.is_running:
                # 获取数据
                if data_callback:
                    orders_df, behavior_df, original_features = data_callback()
                else:
                    orders_df, behavior_df, original_features = None, None, None
                
                # 运行循环
                result = self.run_cycle(
                    current_model=current_model,
                    orders_df=orders_df,
                    behavior_df=behavior_df,
                    original_features=original_features
                )
                
                # 如果模型更新了，更新current_model
                if result.get('model_updated') and 'updated_model' in result:
                    current_model = result['updated_model']
                
                # 等待下一次循环
                logger.info(f"等待 {interval_hours} 小时后执行下一次循环")
                time.sleep(interval_hours * 3600)
        
        except KeyboardInterrupt:
            logger.info("反哺循环被用户中断")
            self.is_running = False
        
        except Exception as e:
            logger.error(f"持续反哺循环失败: {e}")
            self.is_running = False
    
    def stop_continuous_cycle(self):
        """停止持续反哺循环"""
        self.is_running = False
        logger.info("反哺循环已停止")
    
    def get_status(self) -> Dict:
        """
        获取反哺循环状态
        
        返回:
            状态字典
        """
        return {
            'is_running': self.is_running,
            'prediction_cache_size': len(self.prediction_store.prediction_cache),
            'update_history_count': len(self.model_updater.get_update_history()),
            'performance_history_count': len(self.performance_monitor.performance_history),
            'alerts_count': len(self.performance_monitor.get_alerts()),
            'last_update_time': self.model_updater.last_update_time.isoformat() if self.model_updater.last_update_time else None
        }
