"""
增强版主程序
整合可学习的衰减加权窗口、用户生命周期特征、时间顺序划分等新功能
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import sys
import logging
from typing import Dict, Tuple, List, Optional

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 添加模块路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入项目模块
import config
from data.data_loader import DataLoader, TimeWindowSampler
from features.feature_engineering import FeatureEngineer
from features.enhanced_features import (
    LearnableDecayWeighter,
    EnhancedTimeWindowFeatures,
    UserLifecycleFeatures,
    TimeBasedDataSplitter,
    DecayConfig
)
from models.model_training import ModelTrainer
from evaluation.metrics import ModelEvaluator


def run_enhanced_pipeline(use_sample_data: bool = True,
                           model_type: str = 'xgboost',
                           generate_plots: bool = True,
                           use_enhanced_features: bool = True,
                           use_lifecycle_features: bool = True,
                           use_time_based_split: bool = True) -> Dict:
    """
    运行增强版完整流程
    
    参数:
        use_sample_data: 是否使用示例数据
        model_type: 模型类型
        generate_plots: 是否生成图表
        use_enhanced_features: 是否使用增强特征
        use_lifecycle_features: 是否使用生命周期特征
        use_time_based_split: 是否使用时间顺序划分
    
    返回:
        运行结果字典
    """
    results = {
        'start_time': datetime.now().isoformat(),
        'model_type': model_type,
        'enhanced_features_enabled': use_enhanced_features,
        'lifecycle_features_enabled': use_lifecycle_features,
        'time_based_split_enabled': use_time_based_split,
        'steps': {}
    }
    
    try:
        # =====================================================================
        # Step 1: 数据加载和准备
        # =====================================================================
        logger.info("=" * 60)
        logger.info("Step 1: 数据加载和准备")
        logger.info("=" * 60)
        
        data_loader = DataLoader()
        
        if use_sample_data:
            logger.info("生成示例数据...")
            behavior_df, labels_df = data_loader.generate_sample_data(
                num_users=2000,
                days=90,  # 更多天数以便于时间划分
                seed=42
            )
            data_loader.save_sample_data()
        else:
            logger.info("从文件加载数据...")
            behavior_df = data_loader.load_behavior_data()
            labels_df = data_loader.load_labels_data()
        
        results['steps']['data_loading'] = {
            'behavior_records': len(behavior_df),
            'label_records': len(labels_df),
            'unique_users': behavior_df['user_id'].nunique(),
            'time_range': {
                'start': str(behavior_df['timestamp'].min()),
                'end': str(behavior_df['timestamp'].max())
            }
        }
        
        logger.info(f"行为数据: {len(behavior_df)} 条记录")
        logger.info(f"标签数据: {len(labels_df)} 条记录")
        logger.info(f"时间范围: {behavior_df['timestamp'].min()} ~ {behavior_df['timestamp'].max()}")
        
        # =====================================================================
        # Step 2: 时间窗口采样
        # =====================================================================
        logger.info("\n" + "=" * 60)
        logger.info("Step 2: 时间窗口采样")
        logger.info("=" * 60)
        
        sampler = TimeWindowSampler(
            historical_days=30,
            prediction_days=7,
            gap_days=1
        )
        
        # 生成时间分割点
        min_time = behavior_df['timestamp'].min()
        max_time = behavior_df['timestamp'].max()
        
        time_splits = sampler.generate_time_splits(
            start_date=min_time,
            end_date=max_time,
            step_days=7  # 每周一个分割点
        )
        
        results['steps']['time_sampling'] = {
            'total_time_splits': len(time_splits)
        }
        
        logger.info(f"总时间分割点: {len(time_splits)}")
        
        # =====================================================================
        # Step 3: 时间顺序划分（关键改进：杜绝未来信息泄露）
        # =====================================================================
        logger.info("\n" + "=" * 60)
        logger.info("Step 3: 时间顺序数据划分")
        logger.info("=" * 60)
        
        if use_time_based_split and len(time_splits) >= 3:
            # 使用时间顺序划分
            train_splits, val_splits, test_splits = sampler.split_time_splits_ordered(
                time_splits=time_splits,
                train_ratio=config.TIME_SPLIT_PARAMS['train_ratio'],
                val_ratio=config.TIME_SPLIT_PARAMS['val_ratio'],
                test_ratio=config.TIME_SPLIT_PARAMS['test_ratio'],
                gap_days=config.TIME_SPLIT_PARAMS['gap_days']
            )
            
            results['steps']['time_split'] = {
                'train_splits': len(train_splits),
                'val_splits': len(val_splits),
                'test_splits': len(test_splits),
                'method': 'time_ordered_with_gap'
            }
            
            # 验证数据泄露
            if train_splits and val_splits:
                # 准备样本用于检查
                train_behavior_sample = pd.DataFrame()
                for split in train_splits[:2]:
                    hist_df, _, _ = sampler.prepare_sample_for_split(
                        behavior_df, labels_df, split
                    )
                    train_behavior_sample = pd.concat([train_behavior_sample, hist_df])
                
                val_behavior_sample = pd.DataFrame()
                for split in val_splits[:1]:
                    hist_df, _, _ = sampler.prepare_sample_for_split(
                        behavior_df, labels_df, split
                    )
                    val_behavior_sample = pd.concat([val_behavior_sample, hist_df])
                
                if not train_behavior_sample.empty and not val_behavior_sample.empty:
                    leakage_check = sampler.check_data_leakage(
                        train_behavior_df=train_behavior_sample,
                        val_behavior_df=val_behavior_sample
                    )
                    results['steps']['time_split']['leakage_check'] = leakage_check
        else:
            # 传统随机划分（不推荐）
            logger.warning("使用传统随机划分（可能存在未来信息泄露）")
            train_splits = time_splits[:int(len(time_splits) * 0.6)]
            val_splits = time_splits[int(len(time_splits) * 0.6):int(len(time_splits) * 0.8)]
            test_splits = time_splits[int(len(time_splits) * 0.8):]
            
            results['steps']['time_split'] = {
                'train_splits': len(train_splits),
                'val_splits': len(val_splits),
                'test_splits': len(test_splits),
                'method': 'random_split'
            }
        
        # =====================================================================
        # Step 4: 特征工程（增强版）
        # =====================================================================
        logger.info("\n" + "=" * 60)
        logger.info("Step 4: 特征工程（增强版）")
        logger.info("=" * 60)
        
        # 准备各数据集的特征
        def prepare_features_for_splits(splits: List[Dict], name: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
            """
            为一组时间分割点准备特征
            
            参数:
                splits: 时间分割点列表
                name: 数据集名称
            
            返回:
                (特征DataFrame, 标签Series, 原始特征DataFrame)
            """
            if not splits:
                return pd.DataFrame(), pd.Series(), pd.DataFrame()
            
            all_features = []
            all_labels = []
            all_raw_features = []
            
            for i, split in enumerate(splits):
                logger.info(f"处理 {name} 分割点 {i+1}/{len(splits)}")
                
                # 准备样本
                historical_df, user_ids, labels = sampler.prepare_sample_for_split(
                    behavior_df, labels_df, split
                )
                
                if len(user_ids) == 0:
                    continue
                
                # 基础特征
                base_features = pd.DataFrame(index=user_ids)
                
                # 增强特征：可学习的衰减加权窗口
                if use_enhanced_features:
                    logger.info("  提取增强时间窗口特征...")
                    
                    # 创建配置：不同行为类型不同的半衰期
                    decay_configs = {}
                    for behavior in config.BEHAVIOR_TYPES:
                        half_life = config.DECAY_WEIGHT_PARAMS['half_life_days'].get(behavior, 7.0)
                        decay_configs[behavior] = DecayConfig(
                            decay_type=config.DECAY_WEIGHT_PARAMS['default_decay_type'],
                            half_life_days=half_life
                        )
                    
                    decay_weighter = LearnableDecayWeighter(decay_configs=decay_configs)
                    enhanced_time_features = EnhancedTimeWindowFeatures(
                        time_windows=config.TIME_WINDOWS['historical'],
                        behavior_types=config.BEHAVIOR_TYPES,
                        decay_weighter=decay_weighter
                    )
                    
                    enhanced_features = enhanced_time_features.extract_features(
                        df=historical_df,
                        user_ids=user_ids,
                        end_time=split['historical_end']
                    )
                    
                    base_features = pd.concat([base_features, enhanced_features], axis=1)
                
                # 传统特征
                if not use_enhanced_features:
                    feature_engineer = FeatureEngineer()
                    traditional_features = feature_engineer.extract_all_features(
                        df=historical_df,
                        user_ids=user_ids,
                        end_time=split['historical_end']
                    )
                    base_features = pd.concat([base_features, traditional_features], axis=1)
                
                # 用户生命周期特征
                if use_lifecycle_features:
                    logger.info("  提取用户生命周期特征...")
                    
                    lifecycle_features = UserLifecycleFeatures(
                        new_customer_days=config.LIFECYCLE_PARAMS['new_customer_days'],
                        dormant_days=config.LIFECYCLE_PARAMS['dormant_days'],
                        churned_days=config.LIFECYCLE_PARAMS['churned_days'],
                        min_active_behaviors=config.LIFECYCLE_PARAMS['min_active_behaviors']
                    )
                    
                    lifecycle_feats = lifecycle_features.extract_features(
                        df=historical_df,
                        user_ids=user_ids,
                        end_time=split['historical_end']
                    )
                    
                    base_features = pd.concat([base_features, lifecycle_feats], axis=1)
                    
                    # 记录生命周期分布
                    if i == 0:
                        lifecycle_dist = lifecycle_features.get_lifecycle_distribution(lifecycle_feats)
                        logger.info(f"  生命周期分布: {lifecycle_dist}")
                
                # 添加时间分割点标识
                base_features['time_split_idx'] = i
                base_features['prediction_start'] = split['prediction_start']
                
                all_features.append(base_features)
                all_labels.append(labels)
                
                # 保存原始特征（用于分层）
                raw_feat = base_features.copy()
                all_raw_features.append(raw_feat)
            
            if not all_features:
                return pd.DataFrame(), pd.Series(), pd.DataFrame()
            
            # 合并所有特征
            X = pd.concat(all_features, axis=0, ignore_index=True)
            y = pd.concat(all_labels, axis=0, ignore_index=True)
            X_raw = pd.concat(all_raw_features, axis=0, ignore_index=True)
            
            logger.info(f"{name} 特征矩阵: {X.shape}")
            
            return X, y, X_raw
        
        # 准备训练/验证/测试特征
        logger.info("\n准备训练集特征...")
        X_train, y_train, X_train_raw = prepare_features_for_splits(train_splits, "训练集")
        
        logger.info("\n准备验证集特征...")
        X_val, y_val, X_val_raw = prepare_features_for_splits(val_splits, "验证集")
        
        logger.info("\n准备测试集特征...")
        X_test, y_test, X_test_raw = prepare_features_for_splits(test_splits, "测试集")
        
        results['steps']['feature_engineering'] = {
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'feature_count': len(X_train.columns) if not X_train.empty else 0
        }
        
        if X_train.empty:
            logger.error("训练集为空！")
            results['success'] = False
            results['error'] = "训练集为空"
            return results
        
        logger.info(f"训练集: {X_train.shape}")
        logger.info(f"验证集: {X_val.shape}")
        logger.info(f"测试集: {X_test.shape}")
        logger.info(f"特征数量: {len(X_train.columns)}")
        
        # =====================================================================
        # Step 5: 分层建模（如果启用生命周期特征）
        # =====================================================================
        sample_weights = None
        
        if use_lifecycle_features and config.STRATIFIED_MODEL_PARAMS.get('strata_weighting', False):
            logger.info("\n" + "=" * 60)
            logger.info("Step 5: 分层样本权重计算")
            logger.info("=" * 60)
            
            # 计算分层权重
            lifecycle_features = UserLifecycleFeatures()
            
            # 从训练集中提取生命周期阶段
            if 'lifecycle_stage' in X_train_raw.columns:
                sample_weights = lifecycle_features.get_stratified_sample_weights(X_train_raw)
                
                logger.info(f"样本权重统计:")
                logger.info(f"  平均值: {sample_weights.mean():.4f}")
                logger.info(f"  标准差: {sample_weights.std():.4f}")
                logger.info(f"  范围: [{sample_weights.min():.4f}, {sample_weights.max():.4f}]")
                
                results['steps']['stratified_weighting'] = {
                    'weight_mean': float(sample_weights.mean()),
                    'weight_std': float(sample_weights.std())
                }
        
        # =====================================================================
        # Step 6: 特征预处理
        # =====================================================================
        logger.info("\n" + "=" * 60)
        logger.info("Step 6: 特征预处理")
        logger.info("=" * 60)
        
        # 识别数值和类别特征
        def preprocess_features(X: pd.DataFrame) -> pd.DataFrame:
            """预处理特征"""
            X = X.copy()
            
            # 移除时间列（如果存在）
            time_columns = ['time_split_idx', 'prediction_start']
            for col in time_columns:
                if col in X.columns:
                    X = X.drop(columns=[col])
            
            # 处理类别特征
            categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
            
            # 简单的标签编码
            from sklearn.preprocessing import LabelEncoder
            
            for col in categorical_cols:
                if col in X.columns:
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))
            
            # 填充缺失值
            numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            for col in numeric_cols:
                if col in X.columns:
                    X[col] = X[col].fillna(0)
            
            return X
        
        # 预处理所有数据集
        logger.info("预处理训练集...")
        X_train_processed = preprocess_features(X_train)
        
        if not X_val.empty:
            logger.info("预处理验证集...")
            X_val_processed = preprocess_features(X_val)
        else:
            X_val_processed = X_train_processed.head(0)
            y_val = pd.Series()
        
        if not X_test.empty:
            logger.info("预处理测试集...")
            X_test_processed = preprocess_features(X_test)
        else:
            X_test_processed = pd.DataFrame()
            y_test = pd.Series()
        
        results['steps']['feature_preprocessing'] = {
            'processed_feature_count': len(X_train_processed.columns)
        }
        
        logger.info(f"处理后特征数量: {len(X_train_processed.columns)}")
        
        # =====================================================================
        # Step 7: 模型训练
        # =====================================================================
        logger.info("\n" + "=" * 60)
        logger.info(f"Step 7: 模型训练 ({model_type.upper()})")
        logger.info("=" * 60)
        
        # 检查验证集
        if X_val_processed.empty or y_val.empty:
            # 如果验证集为空，从训练集划分
            from sklearn.model_selection import train_test_split
            
            logger.warning("验证集为空，从训练集划分...")
            
            # 但要确保时间顺序！
            # 简单的时间顺序划分
            split_idx = int(len(X_train_processed) * 0.8)
            
            X_train_split = X_train_processed.iloc[:split_idx]
            X_val_split = X_train_processed.iloc[split_idx:]
            y_train_split = y_train.iloc[:split_idx]
            y_val_split = y_train.iloc[split_idx:]
            
            if sample_weights is not None:
                sample_weights_train = sample_weights.iloc[:split_idx]
            else:
                sample_weights_train = None
        else:
            X_train_split = X_train_processed
            X_val_split = X_val_processed
            y_train_split = y_train
            y_val_split = y_val
            sample_weights_train = sample_weights
        
        # 处理类别不平衡
        from sklearn.utils.class_weight import compute_class_weight
        
        if sample_weights_train is None:
            class_weights = compute_class_weight(
                class_weight='balanced',
                classes=np.unique(y_train_split),
                y=y_train_split
            )
            class_weight_dict = dict(zip(np.unique(y_train_split), class_weights))
            logger.info(f"类别权重: {class_weight_dict}")
        else:
            class_weight_dict = None
            logger.info("使用分层样本权重")
        
        # 创建模型训练器
        trainer = ModelTrainer(model_type=model_type)
        
        # 训练并评估
        eval_results = trainer.train_and_evaluate(
            X_train=X_train_split,
            y_train=y_train_split,
            X_val=X_val_split,
            y_val=y_val_split,
            X_test=X_test_processed if not X_test_processed.empty else None,
            y_test=y_test if not y_test.empty else None,
            sample_weight=sample_weights_train,
            class_weight=class_weight_dict
        )
        
        results['steps']['model_training'] = {
            'train_auc': eval_results['train'].get('auc', 0),
            'validation_auc': eval_results['validation'].get('auc', 0),
            'test_auc': eval_results['test'].get('auc', 0) if 'test' in eval_results else None,
            'best_threshold': eval_results['train'].get('best_thresholds', {}).get('f1', {}).get('threshold', 0.5),
            'training_time': trainer.get_model().training_time
        }
        
        logger.info(f"训练集 AUC: {eval_results['train'].get('auc', 0):.4f}")
        logger.info(f"验证集 AUC: {eval_results['validation'].get('auc', 0):.4f}")
        if 'test' in eval_results:
            logger.info(f"测试集 AUC: {eval_results['test'].get('auc', 0):.4f}")
        
        # 特征重要性
        model = trainer.get_model()
        feature_importance = model.get_feature_importance()
        
        logger.info("\nTop 15 重要特征:")
        for idx, row in feature_importance.head(15).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        results['steps']['feature_importance'] = feature_importance.head(20).to_dict('records')
        
        # =====================================================================
        # Step 8: 模型评估和可视化
        # =====================================================================
        if generate_plots and not X_test_processed.empty and not y_test.empty:
            logger.info("\n" + "=" * 60)
            logger.info("Step 8: 模型评估和可视化")
            logger.info("=" * 60)
            
            # 创建结果目录
            results_dir = os.path.join(config.DATA_PATH.get('results', 'results/'), 'enhanced')
            os.makedirs(results_dir, exist_ok=True)
            
            # 创建评估器
            evaluator = ModelEvaluator(save_dir=results_dir)
            
            # 评估测试集
            test_evaluation = evaluator.evaluate_model(
                model=model,
                X=X_test_processed,
                y_true=y_test,
                model_name=f'enhanced_{model_type}_test',
                generate_plots=True
            )
            
            results['steps']['evaluation'] = {
                'test_auc': test_evaluation['metrics'].get('auc', 0),
                'test_best_f1': test_evaluation['metrics'].get('best_thresholds', {}).get('f1', {}).get('f1', 0)
            }
            
            # 特征重要性图
            visualizer = ModelEvaluator(save_dir=results_dir).visualizer
            visualizer.plot_feature_importance(
                feature_importance=feature_importance,
                top_n=20,
                title=f'增强版 {model_type.upper()} 特征重要性',
                save_filename=f'enhanced_{model_type}_feature_importance.png'
            )
        
        # =====================================================================
        # Step 9: 保存模型
        # =====================================================================
        logger.info("\n" + "=" * 60)
        logger.info("Step 9: 保存模型")
        logger.info("=" * 60)
        
        model_dir = config.DATA_PATH.get('models', 'models/')
        os.makedirs(model_dir, exist_ok=True)
        
        model_path = os.path.join(model_dir, f'enhanced_{model_type}_model.pkl')
        trainer.save_model(model_path)
        
        # 保存评估结果
        eval_path = os.path.join(model_dir, f'enhanced_{model_type}_evaluation.json')
        import json
        with open(eval_path, 'w', encoding='utf-8') as f:
            json.dump(eval_results, f, ensure_ascii=False, indent=2, default=str)
        
        results['steps']['model_saving'] = {
            'model_path': model_path,
            'evaluation_path': eval_path
        }
        
        logger.info(f"模型已保存到: {model_path}")
        
        # =====================================================================
        # Step 10: 不同生命周期阶段的模型性能对比（可选）
        # =====================================================================
        if use_lifecycle_features and not X_test_raw.empty:
            logger.info("\n" + "=" * 60)
            logger.info("Step 10: 生命周期阶段性能分析")
            logger.info("=" * 60)
            
            # 按生命周期阶段分析性能
            if 'lifecycle_stage' in X_test_raw.columns and not X_test_processed.empty:
                lifecycle_stages = X_test_raw['lifecycle_stage'].unique()
                
                stage_performance = {}
                
                for stage in lifecycle_stages:
                    stage_mask = X_test_raw['lifecycle_stage'] == stage
                    stage_X = X_test_processed[stage_mask]
                    stage_y = y_test[stage_mask] if isinstance(y_test, pd.Series) else y_test
                    
                    if len(stage_X) < 10:
                        continue
                    
                    # 预测
                    stage_pred_proba = model.predict_proba(stage_X)
                    
                    # 计算AUC
                    from sklearn.metrics import roc_auc_score
                    try:
                        stage_auc = roc_auc_score(stage_y, stage_pred_proba)
                    except:
                        stage_auc = 0.5
                    
                    stage_performance[stage] = {
                        'samples': len(stage_X),
                        'positive_ratio': float(stage_y.mean()) if hasattr(stage_y, 'mean') else 0,
                        'auc': float(stage_auc)
                    }
                
                results['steps']['lifecycle_performance'] = stage_performance
                
                logger.info("\n各生命周期阶段性能:")
                for stage, perf in stage_performance.items():
                    logger.info(f"  {stage}:")
                    logger.info(f"    样本数: {perf['samples']}")
                    logger.info(f"    正样本比例: {perf['positive_ratio']:.2%}")
                    logger.info(f"    AUC: {perf['auc']:.4f}")
        
        # 完成
        results['end_time'] = datetime.now().isoformat()
        results['success'] = True
        
        logger.info("\n" + "=" * 60)
        logger.info("增强版流程执行完成！")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"流程执行失败: {e}")
        import traceback
        traceback.print_exc()
        results['success'] = False
        results['error'] = str(e)
        results['error_traceback'] = traceback.format_exc()
    
    return results


def compare_traditional_vs_enhanced():
    """
    比较传统方法和增强方法的性能
    """
    logger.info("\n" + "=" * 60)
    logger.info("比较传统方法 vs 增强方法")
    logger.info("=" * 60)
    
    # 运行传统方法
    logger.info("\n运行传统方法...")
    traditional_results = run_enhanced_pipeline(
        use_sample_data=True,
        model_type='xgboost',
        generate_plots=False,
        use_enhanced_features=False,
        use_lifecycle_features=False,
        use_time_based_split=False
    )
    
    # 运行增强方法
    logger.info("\n运行增强方法...")
    enhanced_results = run_enhanced_pipeline(
        use_sample_data=True,
        model_type='xgboost',
        generate_plots=False,
        use_enhanced_features=True,
        use_lifecycle_features=True,
        use_time_based_split=True
    )
    
    # 比较结果
    logger.info("\n" + "=" * 60)
    logger.info("性能比较结果")
    logger.info("=" * 60)
    
    comparison = {
        'traditional': {
            'train_auc': traditional_results.get('steps', {}).get('model_training', {}).get('train_auc', 0),
            'val_auc': traditional_results.get('steps', {}).get('model_training', {}).get('validation_auc', 0),
            'feature_count': traditional_results.get('steps', {}).get('feature_engineering', {}).get('feature_count', 0)
        },
        'enhanced': {
            'train_auc': enhanced_results.get('steps', {}).get('model_training', {}).get('train_auc', 0),
            'val_auc': enhanced_results.get('steps', {}).get('model_training', {}).get('validation_auc', 0),
            'feature_count': enhanced_results.get('steps', {}).get('feature_engineering', {}).get('feature_count', 0)
        },
        'improvements': {}
    }
    
    # 计算改进
    trad_auc = comparison['traditional']['val_auc']
    enh_auc = comparison['enhanced']['val_auc']
    
    if trad_auc > 0:
        improvement = (enh_auc - trad_auc) / trad_auc * 100
        comparison['improvements']['val_auc_improvement_percent'] = improvement
    
    logger.info(f"\n传统方法:")
    logger.info(f"  验证集 AUC: {comparison['traditional']['val_auc']:.4f}")
    logger.info(f"  特征数量: {comparison['traditional']['feature_count']}")
    
    logger.info(f"\n增强方法:")
    logger.info(f"  验证集 AUC: {comparison['enhanced']['val_auc']:.4f}")
    logger.info(f"  特征数量: {comparison['enhanced']['feature_count']}")
    
    if 'val_auc_improvement_percent' in comparison['improvements']:
        imp = comparison['improvements']['val_auc_improvement_percent']
        if imp > 0:
            logger.info(f"\n改进: 验证集 AUC 提升 {imp:.2f}% ✓")
        else:
            logger.info(f"\n改进: 验证集 AUC 变化 {imp:.2f}%")
    
    return comparison


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='增强版用户购买预测')
    parser.add_argument('--mode', type=str, default='enhanced',
                       choices=['enhanced', 'compare', 'traditional'],
                       help='运行模式')
    parser.add_argument('--model', type=str, default='xgboost',
                       choices=['xgboost', 'lightgbm'],
                       help='模型类型')
    parser.add_argument('--no-enhanced', action='store_true', default=False,
                       help='不使用增强特征')
    parser.add_argument('--no-lifecycle', action='store_true', default=False,
                       help='不使用生命周期特征')
    parser.add_argument('--no-time-split', action='store_true', default=False,
                       help='不使用时间顺序划分')
    parser.add_argument('--no-plots', action='store_true', default=False,
                       help='不生成图表')
    
    args = parser.parse_args()
    
    if args.mode == 'compare':
        # 比较传统和增强方法
        comparison = compare_traditional_vs_enhanced()
        print("\n比较完成！")
    
    elif args.mode == 'traditional':
        # 运行传统方法
        results = run_enhanced_pipeline(
            use_sample_data=True,
            model_type=args.model,
            generate_plots=not args.no_plots,
            use_enhanced_features=False,
            use_lifecycle_features=False,
            use_time_based_split=False
        )
    
    else:
        # 运行增强方法
        results = run_enhanced_pipeline(
            use_sample_data=True,
            model_type=args.model,
            generate_plots=not args.no_plots,
            use_enhanced_features=not args.no_enhanced,
            use_lifecycle_features=not args.no_lifecycle,
            use_time_based_split=not args.no_time_split
        )
        
        # 打印结果摘要
        if results.get('success'):
            print("\n运行结果摘要:")
            print(f"  训练集 AUC: {results['steps']['model_training']['train_auc']:.4f}")
            print(f"  验证集 AUC: {results['steps']['model_training']['validation_auc']:.4f}")
            if results['steps']['model_training'].get('test_auc'):
                print(f"  测试集 AUC: {results['steps']['model_training']['test_auc']:.4f}")
            print(f"  特征数量: {results['steps']['feature_engineering']['feature_count']}")
