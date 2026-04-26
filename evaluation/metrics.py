"""
评估指标模块
包含AUC、召回率、精确率等多种评估指标的计算和可视化
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import sys

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class ClassificationMetrics:
    """分类评估指标类"""
    
    def __init__(self):
        """初始化评估指标类"""
        pass
    
    def calculate_all_metrics(self, y_true: pd.Series, y_pred_proba: np.ndarray,
                              thresholds: List[float] = None) -> Dict:
        """
        计算所有分类评估指标
        
        参数:
            y_true: 真实标签
            y_pred_proba: 预测概率
            thresholds: 分类阈值列表（可选）
        
        返回:
            包含所有评估指标的字典
        """
        from sklearn.metrics import (
            roc_auc_score, roc_curve, precision_recall_curve,
            recall_score, precision_score, f1_score, accuracy_score,
            confusion_matrix, log_loss, brier_score_loss, average_precision_score
        )
        
        if thresholds is None:
            thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
        
        metrics = {}
        
        # 1. AUC相关指标
        try:
            metrics['auc'] = roc_auc_score(y_true, y_pred_proba)
        except Exception as e:
            print(f"计算AUC时出错: {e}")
            metrics['auc'] = 0.0
        
        # PR AUC
        try:
            metrics['pr_auc'] = average_precision_score(y_true, y_pred_proba)
        except:
            metrics['pr_auc'] = 0.0
        
        # 2. ROC曲线数据
        try:
            fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred_proba)
            metrics['roc_curve'] = {
                'fpr': fpr,
                'tpr': tpr,
                'thresholds': roc_thresholds
            }
        except:
            metrics['roc_curve'] = None
        
        # 3. PR曲线数据
        try:
            precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
            metrics['pr_curve'] = {
                'precision': precision,
                'recall': recall,
                'thresholds': pr_thresholds
            }
        except:
            metrics['pr_curve'] = None
        
        # 4. 不同阈值下的指标
        metrics['threshold_metrics'] = {}
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            
            # 基础指标
            recall = recall_score(y_true, y_pred, zero_division=0)
            precision = precision_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            accuracy = accuracy_score(y_true, y_pred)
            
            # 混淆矩阵
            cm = confusion_matrix(y_true, y_pred)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
            else:
                tn, fp, fn, tp = 0, 0, 0, 0
            
            # 计算更多指标
            # 真阳性率（召回率）= tp / (tp + fn)
            # 假阳性率 = fp / (fp + tn)
            # 真阴性率 = tn / (tn + fp)
            # F2分数（更看重召回率）
            f2 = self._calculate_fbeta_score(recall, precision, beta=2)
            
            # G-mean（几何均值，平衡召回率和真阴性率）
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            g_mean = np.sqrt(recall * specificity) if recall >= 0 and specificity >= 0 else 0
            
            metrics['threshold_metrics'][threshold] = {
                'recall': recall,
                'precision': precision,
                'f1': f1,
                'f2': f2,
                'accuracy': accuracy,
                'specificity': specificity,
                'g_mean': g_mean,
                'confusion_matrix': {
                    'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
                }
            }
        
        # 5. 概率相关指标
        try:
            metrics['log_loss'] = log_loss(y_true, y_pred_proba)
        except:
            metrics['log_loss'] = float('inf')
        
        try:
            metrics['brier_score'] = brier_score_loss(y_true, y_pred_proba)
        except:
            metrics['brier_score'] = float('inf')
        
        # 6. 校准曲线数据
        try:
            metrics['calibration_curve'] = self._calculate_calibration_curve(y_true, y_pred_proba)
        except:
            metrics['calibration_curve'] = None
        
        # 7. 最佳阈值（基于不同指标）
        metrics['best_thresholds'] = self._find_best_thresholds(metrics)
        
        return metrics
    
    def _calculate_fbeta_score(self, recall: float, precision: float, beta: float = 1.0) -> float:
        """
        计算F-beta分数
        
        参数:
            recall: 召回率
            precision: 精确率
            beta: beta值（beta>1更看重召回率，beta<1更看重精确率）
        
        返回:
            F-beta分数
        """
        if recall + precision == 0:
            return 0.0
        
        beta_squared = beta ** 2
        fbeta = (1 + beta_squared) * (precision * recall) / (beta_squared * precision + recall)
        return fbeta
    
    def _calculate_calibration_curve(self, y_true: pd.Series, y_pred_proba: np.ndarray,
                                       n_bins: int = 10) -> Dict:
        """
        计算校准曲线（可靠性图）
        
        参数:
            y_true: 真实标签
            y_pred_proba: 预测概率
            n_bins: 分箱数量
        
        返回:
            包含校准曲线数据的字典
        """
        from sklearn.calibration import calibration_curve
        
        try:
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_true, y_pred_proba, n_bins=n_bins, strategy='uniform'
            )
            
            return {
                'fraction_of_positives': fraction_of_positives,
                'mean_predicted_value': mean_predicted_value,
                'n_bins': n_bins
            }
        except:
            return None
    
    def _find_best_thresholds(self, metrics: Dict) -> Dict:
        """
        基于不同指标找到最佳阈值
        
        参数:
            metrics: 评估指标字典
        
        返回:
            包含最佳阈值的字典
        """
        best_thresholds = {}
        
        # 1. 基于F1分数的最佳阈值
        best_f1 = 0
        best_threshold_f1 = 0.5
        
        for threshold, metric_dict in metrics['threshold_metrics'].items():
            if metric_dict['f1'] > best_f1:
                best_f1 = metric_dict['f1']
                best_threshold_f1 = threshold
        
        best_thresholds['f1'] = {
            'threshold': best_threshold_f1,
            'f1': best_f1
        }
        
        # 2. 基于G-mean的最佳阈值
        best_g_mean = 0
        best_threshold_g_mean = 0.5
        
        for threshold, metric_dict in metrics['threshold_metrics'].items():
            if metric_dict['g_mean'] > best_g_mean:
                best_g_mean = metric_dict['g_mean']
                best_threshold_g_mean = threshold
        
        best_thresholds['g_mean'] = {
            'threshold': best_threshold_g_mean,
            'g_mean': best_g_mean
        }
        
        # 3. 基于F2分数的最佳阈值（更看重召回率）
        best_f2 = 0
        best_threshold_f2 = 0.5
        
        for threshold, metric_dict in metrics['threshold_metrics'].items():
            if metric_dict['f2'] > best_f2:
                best_f2 = metric_dict['f2']
                best_threshold_f2 = threshold
        
        best_thresholds['f2'] = {
            'threshold': best_threshold_f2,
            'f2': best_f2
        }
        
        # 4. 基于ROC曲线的最佳阈值（Youden's J统计量）
        if metrics['roc_curve'] is not None:
            fpr = metrics['roc_curve']['fpr']
            tpr = metrics['roc_curve']['tpr']
            thresholds = metrics['roc_curve']['thresholds']
            
            # 计算Youden's J统计量
            j_scores = tpr - fpr
            best_idx = np.argmax(j_scores)
            
            best_thresholds['roc_youden'] = {
                'threshold': thresholds[best_idx] if best_idx < len(thresholds) else 0.5,
                'j_score': j_scores[best_idx],
                'tpr': tpr[best_idx],
                'fpr': fpr[best_idx]
            }
        
        return best_thresholds


class MetricsVisualizer:
    """评估指标可视化类"""
    
    def __init__(self, save_dir: str = None):
        """
        初始化可视化类
        
        参数:
            save_dir: 图表保存目录
        """
        self.save_dir = save_dir
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
    
    def plot_roc_curve(self, metrics: Dict, title: str = "ROC曲线",
                        save_filename: str = None) -> plt.Figure:
        """
        绘制ROC曲线
        
        参数:
            metrics: 包含roc_curve的评估指标字典
            title: 图表标题
            save_filename: 保存文件名（可选）
        
        返回:
            matplotlib Figure对象
        """
        if metrics.get('roc_curve') is None:
            raise ValueError("没有ROC曲线数据")
        
        roc_data = metrics['roc_curve']
        auc = metrics.get('auc', 0)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 绘制ROC曲线
        ax.plot(roc_data['fpr'], roc_data['tpr'], 
                label=f'ROC曲线 (AUC = {auc:.4f})',
                linewidth=2, color='#1f77b4')
        
        # 绘制随机线
        ax.plot([0, 1], [0, 1], 'k--', label='随机分类', linewidth=1)
        
        # 设置图表
        ax.set_xlabel('假阳性率 (FPR)', fontsize=12)
        ax.set_ylabel('真阳性率 (TPR)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        
        # 保存图表
        if save_filename and self.save_dir:
            save_path = os.path.join(self.save_dir, save_filename)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC曲线已保存到: {save_path}")
        
        plt.tight_layout()
        return fig
    
    def plot_pr_curve(self, metrics: Dict, title: str = "PR曲线",
                       save_filename: str = None) -> plt.Figure:
        """
        绘制PR曲线（精确率-召回率曲线）
        
        参数:
            metrics: 包含pr_curve的评估指标字典
            title: 图表标题
            save_filename: 保存文件名（可选）
        
        返回:
            matplotlib Figure对象
        """
        if metrics.get('pr_curve') is None:
            raise ValueError("没有PR曲线数据")
        
        pr_data = metrics['pr_curve']
        pr_auc = metrics.get('pr_auc', 0)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 绘制PR曲线
        ax.plot(pr_data['recall'], pr_data['precision'],
                label=f'PR曲线 (PR AUC = {pr_auc:.4f})',
                linewidth=2, color='#ff7f0e')
        
        # 计算并绘制基线（正样本比例）
        # 注意：这里需要实际的正样本比例，使用0.5作为示例
        baseline = 0.5
        ax.axhline(y=baseline, color='gray', linestyle='--', 
                   label=f'基线 (正样本比例 ≈ {baseline:.2f})')
        
        # 设置图表
        ax.set_xlabel('召回率 (Recall)', fontsize=12)
        ax.set_ylabel('精确率 (Precision)', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(loc='lower left', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        
        # 保存图表
        if save_filename and self.save_dir:
            save_path = os.path.join(self.save_dir, save_filename)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR曲线已保存到: {save_path}")
        
        plt.tight_layout()
        return fig
    
    def plot_confusion_matrix(self, confusion_matrix_data: Dict,
                               title: str = "混淆矩阵",
                               save_filename: str = None) -> plt.Figure:
        """
        绘制混淆矩阵
        
        参数:
            confusion_matrix_data: 混淆矩阵数据字典（包含tn, fp, fn, tp）
            title: 图表标题
            save_filename: 保存文件名（可选）
        
        返回:
            matplotlib Figure对象
        """
        cm = np.array([
            [confusion_matrix_data['tn'], confusion_matrix_data['fp']],
            [confusion_matrix_data['fn'], confusion_matrix_data['tp']]
        ])
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 绘制热力图
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['预测为负', '预测为正'],
                    yticklabels=['实际为负', '实际为正'],
                    ax=ax, annot_kws={'size': 14})
        
        # 设置图表
        ax.set_xlabel('预测标签', fontsize=12)
        ax.set_ylabel('实际标签', fontsize=12)
        ax.set_title(title, fontsize=14)
        
        # 保存图表
        if save_filename and self.save_dir:
            save_path = os.path.join(self.save_dir, save_filename)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵已保存到: {save_path}")
        
        plt.tight_layout()
        return fig
    
    def plot_threshold_metrics(self, metrics: Dict,
                                title: str = "不同阈值下的指标",
                                save_filename: str = None) -> plt.Figure:
        """
        绘制不同阈值下的指标对比图
        
        参数:
            metrics: 包含threshold_metrics的评估指标字典
            title: 图表标题
            save_filename: 保存文件名（可选）
        
        返回:
            matplotlib Figure对象
        """
        if metrics.get('threshold_metrics') is None:
            raise ValueError("没有阈值指标数据")
        
        threshold_data = metrics['threshold_metrics']
        
        # 提取数据
        thresholds = sorted(threshold_data.keys())
        recalls = [threshold_data[t]['recall'] for t in thresholds]
        precisions = [threshold_data[t]['precision'] for t in thresholds]
        f1_scores = [threshold_data[t]['f1'] for t in thresholds]
        g_means = [threshold_data[t]['g_mean'] for t in thresholds]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 绘制各指标曲线
        ax.plot(thresholds, recalls, 'o-', label='召回率', linewidth=2, color='#1f77b4')
        ax.plot(thresholds, precisions, 's-', label='精确率', linewidth=2, color='#ff7f0e')
        ax.plot(thresholds, f1_scores, '^-', label='F1分数', linewidth=2, color='#2ca02c')
        ax.plot(thresholds, g_means, 'd-', label='G-mean', linewidth=2, color='#9467bd')
        
        # 设置图表
        ax.set_xlabel('分类阈值', fontsize=12)
        ax.set_ylabel('指标值', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([min(thresholds) - 0.05, max(thresholds) + 0.05])
        ax.set_ylim([0, 1.05])
        
        # 添加数据点标签
        for i, threshold in enumerate(thresholds):
            ax.annotate(f'{f1_scores[i]:.3f}', 
                       (threshold, f1_scores[i]),
                       textcoords="offset points",
                       xytext=(0, 10), ha='center', fontsize=8)
        
        # 保存图表
        if save_filename and self.save_dir:
            save_path = os.path.join(self.save_dir, save_filename)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"阈值指标图已保存到: {save_path}")
        
        plt.tight_layout()
        return fig
    
    def plot_calibration_curve(self, metrics: Dict,
                                title: str = "校准曲线",
                                save_filename: str = None) -> plt.Figure:
        """
        绘制校准曲线（可靠性图）
        
        参数:
            metrics: 包含calibration_curve的评估指标字典
            title: 图表标题
            save_filename: 保存文件名（可选）
        
        返回:
            matplotlib Figure对象
        """
        if metrics.get('calibration_curve') is None:
            raise ValueError("没有校准曲线数据")
        
        cal_data = metrics['calibration_curve']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 绘制校准曲线
        ax.plot(cal_data['mean_predicted_value'], cal_data['fraction_of_positives'],
                's-', label='模型校准曲线', linewidth=2, color='#1f77b4')
        
        # 绘制完美校准线
        ax.plot([0, 1], [0, 1], 'k--', label='完美校准', linewidth=1)
        
        # 设置图表
        ax.set_xlabel('平均预测概率', fontsize=12)
        ax.set_ylabel('实际阳性比例', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        # 保存图表
        if save_filename and self.save_dir:
            save_path = os.path.join(self.save_dir, save_filename)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"校准曲线已保存到: {save_path}")
        
        plt.tight_layout()
        return fig
    
    def plot_feature_importance(self, feature_importance: pd.DataFrame,
                                 top_n: int = 20,
                                 title: str = "特征重要性",
                                 save_filename: str = None) -> plt.Figure:
        """
        绘制特征重要性图
        
        参数:
            feature_importance: 特征重要性DataFrame（包含feature和importance列）
            top_n: 显示前N个最重要的特征
            title: 图表标题
            save_filename: 保存文件名（可选）
        
        返回:
            matplotlib Figure对象
        """
        # 取前N个特征
        top_features = feature_importance.head(top_n).sort_values('importance', ascending=True)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 绘制水平条形图
        colors = plt.cm.Blues(np.linspace(0.3, 0.8, len(top_features)))
        bars = ax.barh(top_features['feature'], top_features['importance'], color=colors)
        
        # 设置图表
        ax.set_xlabel('重要性', fontsize=12)
        ax.set_ylabel('特征', fontsize=12)
        ax.set_title(f'{title} (Top {top_n})', fontsize=14)
        ax.grid(True, alpha=0.3, axis='x')
        
        # 添加数据标签
        for bar in bars:
            width = bar.get_width()
            ax.annotate(f'{width:.4f}',
                       xy=(width, bar.get_y() + bar.get_height() / 2),
                       xytext=(5, 0),
                       textcoords='offset points',
                       va='center', fontsize=8)
        
        # 保存图表
        if save_filename and self.save_dir:
            save_path = os.path.join(self.save_dir, save_filename)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"特征重要性图已保存到: {save_path}")
        
        plt.tight_layout()
        return fig
    
    def plot_model_comparison(self, model_metrics: Dict[str, Dict],
                               metric_name: str = 'auc',
                               title: str = "模型性能对比",
                               save_filename: str = None) -> plt.Figure:
        """
        绘制模型性能对比图
        
        参数:
            model_metrics: 模型指标字典，键为模型名称，值为指标字典
            metric_name: 对比的指标名称
            title: 图表标题
            save_filename: 保存文件名（可选）
        
        返回:
            matplotlib Figure对象
        """
        # 提取数据
        model_names = list(model_metrics.keys())
        metric_values = []
        
        for model_name in model_names:
            metrics = model_metrics[model_name]
            if metric_name in metrics:
                metric_values.append(metrics[metric_name])
            elif 'threshold_metrics' in metrics:
                # 尝试从阈值指标中获取
                thresholds = sorted(metrics['threshold_metrics'].keys())
                if thresholds:
                    # 使用默认阈值0.5
                    default_threshold = 0.5
                    if default_threshold in metrics['threshold_metrics']:
                        metric_values.append(metrics['threshold_metrics'][default_threshold].get(metric_name, 0))
                    else:
                        # 使用第一个阈值
                        metric_values.append(metrics['threshold_metrics'][thresholds[0]].get(metric_name, 0))
                else:
                    metric_values.append(0)
            else:
                metric_values.append(0)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 绘制柱状图
        colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))
        bars = ax.bar(model_names, metric_values, color=colors, width=0.6)
        
        # 设置图表
        ax.set_ylabel(f'{metric_name.upper()}', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, max(metric_values) * 1.15 if metric_values else 1])
        
        # 添加数据标签
        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            ax.annotate(f'{value:.4f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords='offset points',
                       ha='center', va='bottom', fontsize=10)
        
        # 保存图表
        if save_filename and self.save_dir:
            save_path = os.path.join(self.save_dir, save_filename)
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"模型对比图已保存到: {save_path}")
        
        plt.tight_layout()
        return fig


class ModelEvaluator:
    """模型评估器类"""
    
    def __init__(self, save_dir: str = None):
        """
        初始化模型评估器
        
        参数:
            save_dir: 结果保存目录
        """
        self.metrics_calculator = ClassificationMetrics()
        self.visualizer = MetricsVisualizer(save_dir)
        self.save_dir = save_dir
        self.evaluation_history = []
    
    def evaluate_model(self, model, X: pd.DataFrame, y_true: pd.Series,
                       model_name: str = "Model",
                       thresholds: List[float] = None,
                       generate_plots: bool = True) -> Dict:
        """
        评估模型
        
        参数:
            model: 训练好的模型（需要有predict_proba方法）
            X: 特征数据
            y_true: 真实标签
            model_name: 模型名称
            thresholds: 分类阈值列表
            generate_plots: 是否生成可视化图表
        
        返回:
            包含评估结果的字典
        """
        # 预测概率
        y_pred_proba = model.predict_proba(X)
        
        # 计算指标
        metrics = self.metrics_calculator.calculate_all_metrics(y_true, y_pred_proba, thresholds)
        
        # 记录评估结果
        evaluation_result = {
            'model_name': model_name,
            'evaluation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'metrics': metrics,
            'sample_count': len(y_true),
            'positive_ratio': y_true.mean()
        }
        
        self.evaluation_history.append(evaluation_result)
        
        # 生成可视化图表
        if generate_plots and self.save_dir:
            self._generate_evaluation_plots(metrics, model_name)
        
        return evaluation_result
    
    def _generate_evaluation_plots(self, metrics: Dict, model_name: str):
        """
        生成评估可视化图表
        
        参数:
            metrics: 评估指标字典
            model_name: 模型名称
        """
        try:
            # ROC曲线
            if metrics.get('roc_curve') is not None:
                self.visualizer.plot_roc_curve(
                    metrics,
                    title=f'{model_name} ROC曲线',
                    save_filename=f'{model_name}_roc_curve.png'
                )
                plt.close()
            
            # PR曲线
            if metrics.get('pr_curve') is not None:
                self.visualizer.plot_pr_curve(
                    metrics,
                    title=f'{model_name} PR曲线',
                    save_filename=f'{model_name}_pr_curve.png'
                )
                plt.close()
            
            # 阈值指标图
            if metrics.get('threshold_metrics') is not None:
                self.visualizer.plot_threshold_metrics(
                    metrics,
                    title=f'{model_name} 不同阈值下的指标',
                    save_filename=f'{model_name}_threshold_metrics.png'
                )
                plt.close()
            
            # 混淆矩阵（使用最佳阈值）
            if metrics.get('best_thresholds') and metrics.get('threshold_metrics'):
                best_threshold = metrics['best_thresholds']['f1']['threshold']
                if best_threshold in metrics['threshold_metrics']:
                    cm_data = metrics['threshold_metrics'][best_threshold]['confusion_matrix']
                    self.visualizer.plot_confusion_matrix(
                        cm_data,
                        title=f'{model_name} 混淆矩阵 (阈值={best_threshold:.2f})',
                        save_filename=f'{model_name}_confusion_matrix.png'
                    )
                    plt.close()
        
        except Exception as e:
            print(f"生成图表时出错: {e}")
    
    def compare_models(self, model_results: Dict[str, Dict],
                       metric_names: List[str] = None,
                       generate_plot: bool = True) -> pd.DataFrame:
        """
        对比多个模型的性能
        
        参数:
            model_results: 模型结果字典，键为模型名称，值为evaluate_model返回的结果
            metric_names: 要对比的指标名称列表
            generate_plot: 是否生成对比图
        
        返回:
            包含模型对比结果的DataFrame
        """
        if metric_names is None:
            metric_names = ['auc', 'pr_auc', 'log_loss', 'brier_score']
        
        # 构建对比数据
        comparison_data = []
        
        for model_name, result in model_results.items():
            metrics = result['metrics']
            row = {'model_name': model_name}
            
            # 添加主要指标
            for metric in metric_names:
                row[metric] = metrics.get(metric, 0)
            
            # 添加最佳阈值下的指标
            if 'best_thresholds' in metrics:
                best_threshold = metrics['best_thresholds']['f1']['threshold']
                if 'threshold_metrics' in metrics and best_threshold in metrics['threshold_metrics']:
                    threshold_metrics = metrics['threshold_metrics'][best_threshold]
                    row['best_threshold'] = best_threshold
                    row['best_recall'] = threshold_metrics.get('recall', 0)
                    row['best_precision'] = threshold_metrics.get('precision', 0)
                    row['best_f1'] = threshold_metrics.get('f1', 0)
            
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # 生成对比图
        if generate_plot and self.save_dir:
            try:
                # 准备模型指标字典
                model_metrics_dict = {name: res['metrics'] for name, res in model_results.items()}
                
                # 绘制AUC对比图
                self.visualizer.plot_model_comparison(
                    model_metrics_dict,
                    metric_name='auc',
                    title='模型AUC对比',
                    save_filename='model_auc_comparison.png'
                )
                plt.close()
                
                # 绘制F1对比图
                self.visualizer.plot_model_comparison(
                    model_metrics_dict,
                    metric_name='f1',
                    title='模型F1分数对比',
                    save_filename='model_f1_comparison.png'
                )
                plt.close()
            
            except Exception as e:
                print(f"生成模型对比图时出错: {e}")
        
        return comparison_df
    
    def get_evaluation_history(self) -> List[Dict]:
        """
        获取评估历史
        
        返回:
            评估历史列表
        """
        return self.evaluation_history
    
    def save_evaluation_report(self, filepath: str):
        """
        保存评估报告
        
        参数:
            filepath: 保存路径
        """
        import json
        
        # 创建目录
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # 准备报告数据
        report = {
            'report_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'evaluation_count': len(self.evaluation_history),
            'evaluations': self.evaluation_history
        }
        
        # 保存为JSON
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        
        print(f"评估报告已保存到: {filepath}")


def calculate_business_metrics(y_true: pd.Series, y_pred_proba: np.ndarray,
                                 threshold: float = 0.5,
                                 cost_per_fp: float = 10.0,
                                 cost_per_fn: float = 50.0,
                                 revenue_per_tp: float = 100.0) -> Dict:
    """
    计算业务指标（成本收益分析）
    
    参数:
        y_true: 真实标签
        y_pred_proba: 预测概率
        threshold: 分类阈值
        cost_per_fp: 每个假阳性的成本（如营销成本）
        cost_per_fn: 每个假阴性的成本（如失去的客户价值）
        revenue_per_tp: 每个真阳性的收益（如客户终身价值）
    
    返回:
        包含业务指标的字典
    """
    from sklearn.metrics import confusion_matrix
    
    y_pred = (y_pred_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
    
    # 计算成本和收益
    total_cost = fp * cost_per_fp + fn * cost_per_fn
    total_revenue = tp * revenue_per_tp
    net_profit = total_revenue - total_cost
    
    # 计算投资回报率
    roi = (net_profit / total_cost) * 100 if total_cost > 0 else float('inf')
    
    # 计算每个预测的平均收益
    total_predictions = len(y_true)
    avg_profit_per_prediction = net_profit / total_predictions if total_predictions > 0 else 0
    
    return {
        'threshold': threshold,
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
        'cost_per_fp': cost_per_fp,
        'cost_per_fn': cost_per_fn,
        'revenue_per_tp': revenue_per_tp,
        'total_cost': total_cost,
        'total_revenue': total_revenue,
        'net_profit': net_profit,
        'roi_percent': roi,
        'avg_profit_per_prediction': avg_profit_per_prediction
    }
