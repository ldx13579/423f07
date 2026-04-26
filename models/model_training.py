"""
模型训练模块
包含XGBoost和LightGBM模型的训练、预测和评估功能
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional, List
import joblib
import os
import sys
from datetime import datetime

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class BaseModel:
    """模型基类"""
    
    def __init__(self, model_type: str, params: Dict = None):
        """
        初始化模型
        
        参数:
            model_type: 模型类型 ('xgboost' 或 'lightgbm')
            params: 模型参数，默认使用配置文件中的设置
        """
        self.model_type = model_type
        self.params = params if params else config.MODEL_PARAMS[model_type].copy()
        self.model = None
        self.feature_names = None
        self.training_time = None
        self.best_iteration = None
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: pd.DataFrame = None, y_val: pd.Series = None,
              sample_weight: np.ndarray = None) -> 'BaseModel':
        """
        训练模型
        
        参数:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征（可选，用于早停）
            y_val: 验证标签（可选，用于早停）
            sample_weight: 样本权重（可选）
        
        返回:
            训练后的模型实例
        """
        start_time = datetime.now()
        self.feature_names = list(X_train.columns)
        
        if self.model_type == 'xgboost':
            self._train_xgboost(X_train, y_train, X_val, y_val, sample_weight)
        elif self.model_type == 'lightgbm':
            self._train_lightgbm(X_train, y_train, X_val, y_val, sample_weight)
        
        self.training_time = (datetime.now() - start_time).total_seconds()
        return self
    
    def _train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: pd.DataFrame, y_val: pd.Series,
                        sample_weight: np.ndarray):
        """
        训练XGBoost模型
        """
        import xgboost as xgb
        
        # 创建DMatrix
        dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_weight)
        
        # 设置验证集
        evals = [(dtrain, 'train')]
        if X_val is not None and y_val is not None:
            dval = xgb.DMatrix(X_val, label=y_val)
            evals.append((dval, 'eval'))
        
        # 训练参数
        params = self.params.copy()
        n_estimators = params.pop('n_estimators', 1000)
        early_stopping_rounds = params.pop('early_stopping_rounds', 50)
        
        # 训练模型
        if X_val is not None and y_val is not None:
            self.model = xgb.train(
                params,
                dtrain,
                num_boost_round=n_estimators,
                evals=evals,
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=False
            )
            self.best_iteration = self.model.best_iteration
        else:
            self.model = xgb.train(
                params,
                dtrain,
                num_boost_round=n_estimators,
                evals=evals,
                verbose_eval=False
            )
    
    def _train_lightgbm(self, X_train: pd.DataFrame, y_train: pd.Series,
                         X_val: pd.DataFrame, y_val: pd.Series,
                         sample_weight: np.ndarray):
        """
        训练LightGBM模型
        """
        import lightgbm as lgb
        
        # 创建Dataset
        dtrain = lgb.Dataset(X_train, label=y_train, weight=sample_weight, free_raw_data=False)
        
        # 设置验证集
        valid_sets = [dtrain]
        valid_names = ['train']
        
        if X_val is not None and y_val is not None:
            dval = lgb.Dataset(X_val, label=y_val, free_raw_data=False)
            valid_sets.append(dval)
            valid_names.append('eval')
        
        # 训练参数
        params = self.params.copy()
        n_estimators = params.pop('n_estimators', 1000)
        early_stopping_rounds = params.pop('early_stopping_rounds', 50)
        
        # 训练模型
        if X_val is not None and y_val is not None:
            self.model = lgb.train(
                params,
                dtrain,
                num_boost_round=n_estimators,
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=[
                    lgb.early_stopping(early_stopping_rounds),
                    lgb.log_evaluation(period=0)
                ]
            )
            self.best_iteration = self.model.best_iteration
        else:
            self.model = lgb.train(
                params,
                dtrain,
                num_boost_round=n_estimators,
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=[lgb.log_evaluation(period=0)]
            )
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测概率
        
        参数:
            X: 特征数据
        
        返回:
            预测概率数组
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用train方法")
        
        # 确保特征顺序一致
        X = X[self.feature_names]
        
        if self.model_type == 'xgboost':
            import xgboost as xgb
            dtest = xgb.DMatrix(X)
            if self.best_iteration is not None:
                return self.model.predict(dtest, iteration_range=(0, self.best_iteration + 1))
            else:
                return self.model.predict(dtest)
        
        elif self.model_type == 'lightgbm':
            if self.best_iteration is not None:
                return self.model.predict(X, num_iteration=self.best_iteration)
            else:
                return self.model.predict(X)
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        预测类别
        
        参数:
            X: 特征数据
            threshold: 分类阈值，默认0.5
        
        返回:
            预测类别数组
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def get_feature_importance(self, importance_type: str = 'gain') -> pd.DataFrame:
        """
        获取特征重要性
        
        参数:
            importance_type: 重要性类型
                - 'gain': 分裂增益（默认）
                - 'weight': 分裂次数
                - 'cover': 覆盖样本数
        
        返回:
            包含特征重要性的DataFrame
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用train方法")
        
        if self.model_type == 'xgboost':
            # XGBoost的特征重要性
            importance = self.model.get_score(importance_type=importance_type)
            importance_df = pd.DataFrame({
                'feature': importance.keys(),
                'importance': importance.values()
            })
            importance_df = importance_df.sort_values('importance', ascending=False)
        
        elif self.model_type == 'lightgbm':
            # LightGBM的特征重要性
            importance = self.model.feature_importance(importance_type=importance_type)
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            })
            importance_df = importance_df.sort_values('importance', ascending=False)
        
        return importance_df
    
    def save_model(self, filepath: str):
        """
        保存模型到文件
        
        参数:
            filepath: 保存路径
        """
        # 创建目录
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # 保存模型对象
        joblib.dump({
            'model_type': self.model_type,
            'params': self.params,
            'model': self.model,
            'feature_names': self.feature_names,
            'training_time': self.training_time,
            'best_iteration': self.best_iteration
        }, filepath)
    
    @classmethod
    def load_model(cls, filepath: str) -> 'BaseModel':
        """
        从文件加载模型
        
        参数:
            filepath: 模型文件路径
        
        返回:
            加载后的模型实例
        """
        model_data = joblib.load(filepath)
        
        # 创建模型实例
        instance = cls(model_data['model_type'], model_data['params'])
        instance.model = model_data['model']
        instance.feature_names = model_data['feature_names']
        instance.training_time = model_data['training_time']
        instance.best_iteration = model_data.get('best_iteration')
        
        return instance


class ModelTrainer:
    """模型训练器类"""
    
    def __init__(self, model_type: str = 'xgboost', params: Dict = None):
        """
        初始化模型训练器
        
        参数:
            model_type: 模型类型 ('xgboost' 或 'lightgbm')
            params: 模型参数
        """
        self.model_type = model_type
        self.params = params
        self.model = None
        self.evaluation_results = None
    
    def train_and_evaluate(self, X_train: pd.DataFrame, y_train: pd.Series,
                            X_val: pd.DataFrame, y_val: pd.Series,
                            X_test: pd.DataFrame = None, y_test: pd.Series = None,
                            sample_weight: np.ndarray = None,
                            class_weight: Dict = None) -> Dict:
        """
        训练模型并进行评估
        
        参数:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            X_test: 测试特征（可选）
            y_test: 测试标签（可选）
            sample_weight: 样本权重（可选）
            class_weight: 类别权重（可选，用于处理不平衡）
        
        返回:
            包含评估结果的字典
        """
        # 处理类别权重
        if class_weight is not None and sample_weight is None:
            sample_weight = np.array([class_weight.get(label, 1.0) for label in y_train])
        
        # 创建并训练模型
        self.model = BaseModel(self.model_type, self.params)
        self.model.train(X_train, y_train, X_val, y_val, sample_weight)
        
        # 评估模型
        self.evaluation_results = {}
        
        # 训练集评估
        train_pred_proba = self.model.predict_proba(X_train)
        self.evaluation_results['train'] = self._calculate_metrics(y_train, train_pred_proba)
        
        # 验证集评估
        val_pred_proba = self.model.predict_proba(X_val)
        self.evaluation_results['validation'] = self._calculate_metrics(y_val, val_pred_proba)
        
        # 测试集评估（如果提供）
        if X_test is not None and y_test is not None:
            test_pred_proba = self.model.predict_proba(X_test)
            self.evaluation_results['test'] = self._calculate_metrics(y_test, test_pred_proba)
        
        # 特征重要性
        self.evaluation_results['feature_importance'] = self.model.get_feature_importance()
        
        return self.evaluation_results
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred_proba: np.ndarray) -> Dict:
        """
        计算评估指标
        
        参数:
            y_true: 真实标签
            y_pred_proba: 预测概率
        
        返回:
            包含评估指标的字典
        """
        from sklearn.metrics import (
            roc_auc_score, recall_score, precision_score, f1_score,
            confusion_matrix, accuracy_score, log_loss
        )
        
        metrics = {}
        
        # AUC
        try:
            metrics['auc'] = roc_auc_score(y_true, y_pred_proba)
        except:
            metrics['auc'] = 0.0
        
        # 不同阈值下的指标
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        metrics['threshold_metrics'] = {}
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            metrics['threshold_metrics'][threshold] = {
                'recall': recall_score(y_true, y_pred, zero_division=0),
                'precision': precision_score(y_true, y_pred, zero_division=0),
                'f1': f1_score(y_true, y_pred, zero_division=0),
                'accuracy': accuracy_score(y_true, y_pred)
            }
            
            # 混淆矩阵
            cm = confusion_matrix(y_true, y_pred)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                metrics['threshold_metrics'][threshold]['confusion_matrix'] = {
                    'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
                }
        
        # 对数损失
        try:
            metrics['log_loss'] = log_loss(y_true, y_pred_proba)
        except:
            metrics['log_loss'] = float('inf')
        
        # 最佳阈值（基于F1分数）
        best_f1 = 0
        best_threshold = 0.5
        for threshold, metrics_dict in metrics['threshold_metrics'].items():
            if metrics_dict['f1'] > best_f1:
                best_f1 = metrics_dict['f1']
                best_threshold = threshold
        
        metrics['best_threshold'] = best_threshold
        metrics['best_f1'] = best_f1
        
        return metrics
    
    def save_model(self, filepath: str):
        """
        保存模型
        
        参数:
            filepath: 保存路径
        """
        if self.model is None:
            raise ValueError("模型未训练，请先调用train_and_evaluate方法")
        
        self.model.save_model(filepath)
        
        # 保存评估结果
        eval_filepath = filepath.replace('.pkl', '_evaluation.pkl')
        if self.evaluation_results is not None:
            joblib.dump(self.evaluation_results, eval_filepath)
    
    def load_model(self, filepath: str):
        """
        加载模型
        
        参数:
            filepath: 模型文件路径
        """
        self.model = BaseModel.load_model(filepath)
        
        # 尝试加载评估结果
        eval_filepath = filepath.replace('.pkl', '_evaluation.pkl')
        if os.path.exists(eval_filepath):
            self.evaluation_results = joblib.load(eval_filepath)
    
    def get_model(self) -> BaseModel:
        """
        获取模型实例
        
        返回:
            BaseModel实例
        """
        return self.model
    
    def get_evaluation_results(self) -> Dict:
        """
        获取评估结果
        
        返回:
            包含评估结果的字典
        """
        return self.evaluation_results


class ModelEnsemble:
    """模型集成类"""
    
    def __init__(self, models: List[BaseModel] = None, weights: List[float] = None):
        """
        初始化模型集成
        
        参数:
            models: 模型列表
            weights: 各模型的权重列表（可选，默认平均权重）
        """
        self.models = models if models else []
        self.weights = weights if weights else ([1.0 / len(models)] if models else [])
    
    def add_model(self, model: BaseModel, weight: float = 1.0):
        """
        添加模型到集成
        
        参数:
            model: 模型实例
            weight: 模型权重
        """
        self.models.append(model)
        self.weights.append(weight)
        
        # 归一化权重
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        集成预测概率
        
        参数:
            X: 特征数据
        
        返回:
            集成预测概率数组
        """
        if not self.models:
            raise ValueError("没有模型用于预测")
        
        # 获取所有模型的预测
        predictions = []
        for model in self.models:
            pred = model.predict_proba(X)
            predictions.append(pred)
        
        # 加权平均
        ensemble_pred = np.zeros_like(predictions[0])
        for pred, weight in zip(predictions, self.weights):
            ensemble_pred += pred * weight
        
        return ensemble_pred
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        集成预测类别
        
        参数:
            X: 特征数据
            threshold: 分类阈值
        
        返回:
            预测类别数组
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)


class HyperparameterTuner:
    """超参数调优类"""
    
    def __init__(self, model_type: str = 'xgboost'):
        """
        初始化超参数调优器
        
        参数:
            model_type: 模型类型
        """
        self.model_type = model_type
        self.best_params = None
        self.best_score = None
        self.tuning_results = None
    
    def tune(self, X_train: pd.DataFrame, y_train: pd.Series,
             X_val: pd.DataFrame, y_val: pd.Series,
             param_grid: Dict = None,
             n_iter: int = 50,
             scoring: str = 'roc_auc') -> Dict:
        """
        进行超参数调优
        
        参数:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            param_grid: 参数网格（可选，使用默认网格）
            n_iter: 随机搜索次数
            scoring: 优化指标
        
        返回:
            包含调优结果的字典
        """
        from sklearn.model_selection import ParameterSampler
        from sklearn.metrics import roc_auc_score
        
        # 默认参数网格
        if param_grid is None:
            param_grid = self._get_default_param_grid()
        
        # 生成参数组合
        param_sampler = ParameterSampler(param_grid, n_iter=n_iter, random_state=42)
        
        best_score = 0
        best_params = None
        results = []
        
        for i, params in enumerate(param_sampler):
            try:
                # 训练模型
                model = BaseModel(self.model_type, params)
                model.train(X_train, y_train, X_val, y_val)
                
                # 验证集预测
                val_pred_proba = model.predict_proba(X_val)
                
                # 计算得分
                if scoring == 'roc_auc':
                    score = roc_auc_score(y_val, val_pred_proba)
                else:
                    # 默认使用AUC
                    score = roc_auc_score(y_val, val_pred_proba)
                
                # 记录结果
                results.append({
                    'iteration': i + 1,
                    'params': params,
                    'score': score
                })
                
                # 更新最佳参数
                if score > best_score:
                    best_score = score
                    best_params = params.copy()
                
            except Exception as e:
                print(f"迭代 {i+1} 失败: {e}")
                continue
        
        # 按得分排序结果
        results.sort(key=lambda x: x['score'], reverse=True)
        
        self.best_params = best_params
        self.best_score = best_score
        self.tuning_results = results
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': results
        }
    
    def _get_default_param_grid(self) -> Dict:
        """
        获取默认参数网格
        
        返回:
            参数网格字典
        """
        if self.model_type == 'xgboost':
            return {
                'learning_rate': [0.01, 0.02, 0.05, 0.1],
                'max_depth': [3, 4, 5, 6, 7, 8],
                'min_child_weight': [1, 3, 5, 7],
                'subsample': [0.6, 0.7, 0.8, 0.9],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
                'gamma': [0, 0.1, 0.2, 0.3],
                'reg_alpha': [0, 0.01, 0.1, 1],
                'reg_lambda': [0.1, 1, 10]
            }
        
        elif self.model_type == 'lightgbm':
            return {
                'learning_rate': [0.01, 0.02, 0.05, 0.1],
                'max_depth': [3, 4, 5, 6, 7, 8],
                'num_leaves': [15, 31, 63, 127],
                'min_child_samples': [10, 20, 30, 50],
                'subsample': [0.6, 0.7, 0.8, 0.9],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
                'reg_alpha': [0, 0.01, 0.1, 1],
                'reg_lambda': [0.1, 1, 10]
            }
        
        else:
            return {}
    
    def get_best_params(self) -> Dict:
        """
        获取最佳参数
        
        返回:
            最佳参数字典
        """
        return self.best_params
    
    def get_best_score(self) -> float:
        """
        获取最佳得分
        
        返回:
            最佳得分
        """
        return self.best_score
    
    def get_tuning_results(self) -> List[Dict]:
        """
        获取所有调优结果
        
        返回:
            调优结果列表
        """
        return self.tuning_results
