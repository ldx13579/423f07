"""
主程序
基于用户行为日志预测未来7天内是否会下单购买的机器学习项目
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import sys
import logging
from typing import Dict, Tuple, List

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
from models.model_training import ModelTrainer, BaseModel
from evaluation.metrics import ModelEvaluator, MetricsVisualizer
from feedback.feedback_loop import FeedbackLoop, PredictionStore


def run_full_pipeline(use_sample_data: bool = True,
                      model_type: str = 'xgboost',
                      generate_plots: bool = True) -> Dict:
    """
    运行完整的机器学习流程
    
    参数:
        use_sample_data: 是否使用示例数据
        model_type: 模型类型 ('xgboost' 或 'lightgbm')
        generate_plots: 是否生成可视化图表
    
    返回:
        包含运行结果的字典
    """
    results = {
        'start_time': datetime.now().isoformat(),
        'model_type': model_type,
        'steps': {}
    }
    
    try:
        # Step 1: 数据加载和准备
        logger.info("=" * 60)
        logger.info("Step 1: 数据加载和准备")
        logger.info("=" * 60)
        
        data_loader = DataLoader()
        
        if use_sample_data:
            # 生成示例数据
            logger.info("生成示例数据...")
            behavior_df, labels_df = data_loader.generate_sample_data(
                num_users=2000,
                days=60,
                seed=42
            )
            
            # 保存示例数据
            data_loader.save_sample_data()
        else:
            # 从文件加载数据
            logger.info("从文件加载数据...")
            behavior_df = data_loader.load_behavior_data()
            labels_df = data_loader.load_labels_data()
        
        results['steps']['data_loading'] = {
            'behavior_records': len(behavior_df),
            'label_records': len(labels_df),
            'unique_users': behavior_df['user_id'].nunique()
        }
        
        logger.info(f"行为数据: {len(behavior_df)} 条记录")
        logger.info(f"标签数据: {len(labels_df)} 条记录")
        logger.info(f"唯一用户数: {behavior_df['user_id'].nunique()}")
        
        # Step 2: 时间窗口采样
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
            step_days=7
        )
        
        # 使用最新的时间分割点作为测试集，其余作为训练
        if len(time_splits) >= 2:
            train_splits = time_splits[:-1]
            test_split = time_splits[-1]
        else:
            # 如果分割点不足，使用单一分割点
            train_splits = time_splits
            test_split = time_splits[-1] if time_splits else None
        
        results['steps']['time_sampling'] = {
            'total_splits': len(time_splits),
            'train_splits': len(train_splits),
            'test_split_exists': test_split is not None
        }
        
        logger.info(f"总时间分割点: {len(time_splits)}")
        logger.info(f"训练分割点: {len(train_splits)}")
        
        # Step 3: 特征工程
        logger.info("\n" + "=" * 60)
        logger.info("Step 3: 特征工程")
        logger.info("=" * 60)
        
        feature_engineer = FeatureEngineer()
        
        # 准备训练数据
        train_features_list = []
        train_labels_list = []
        
        for split in train_splits:
            historical_df, user_ids, labels = sampler.prepare_sample_for_split(
                behavior_df=behavior_df,
                labels_df=labels_df,
                time_split=split
            )
            
            if len(user_ids) == 0:
                continue
            
            # 提取特征
            features = feature_engineer.extract_all_features(
                df=historical_df,
                user_ids=user_ids,
                end_time=split['historical_end']
            )
            
            # 预处理特征
            processed_features, encoders = feature_engineer.preprocess_features(
                features=features,
                encoding_method='label'
            )
            
            train_features_list.append(processed_features)
            train_labels_list.append(labels)
        
        # 合并训练数据
        if train_features_list:
            X_train = pd.concat(train_features_list, axis=0, ignore_index=True)
            y_train = pd.concat(train_labels_list, axis=0, ignore_index=True)
        else:
            logger.warning("没有训练数据！")
            return results
        
        # 准备测试数据
        if test_split:
            historical_df_test, user_ids_test, labels_test = sampler.prepare_sample_for_split(
                behavior_df=behavior_df,
                labels_df=labels_df,
                time_split=test_split
            )
            
            if len(user_ids_test) > 0:
                features_test = feature_engineer.extract_all_features(
                    df=historical_df_test,
                    user_ids=user_ids_test,
                    end_time=test_split['historical_end']
                )
                
                X_test, encoders_test = feature_engineer.preprocess_features(
                    features=features_test,
                    encoding_method='label'
                )
                y_test = labels_test
            else:
                X_test = None
                y_test = None
        else:
            X_test = None
            y_test = None
        
        results['steps']['feature_engineering'] = {
            'train_samples': len(X_train),
            'test_samples': len(X_test) if X_test is not None else 0,
            'feature_count': len(X_train.columns),
            'feature_types': feature_engineer.get_feature_info()
        }
        
        logger.info(f"训练样本数: {len(X_train)}")
        logger.info(f"测试样本数: {len(X_test) if X_test is not None else 0}")
        logger.info(f"特征数量: {len(X_train.columns)}")
        
        # Step 4: 模型训练
        logger.info("\n" + "=" * 60)
        logger.info(f"Step 4: 模型训练 ({model_type.upper()})")
        logger.info("=" * 60)
        
        # 划分验证集
        from sklearn.model_selection import train_test_split
        
        X_train_split, X_val, y_train_split, y_val = train_test_split(
            X_train, y_train,
            test_size=config.EVAL_PARAMS['validation_size'],
            random_state=config.EVAL_PARAMS['random_state'],
            stratify=y_train
        )
        
        # 处理类别不平衡
        from sklearn.utils.class_weight import compute_class_weight
        
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train_split),
            y=y_train_split
        )
        class_weight_dict = dict(zip(np.unique(y_train_split), class_weights))
        
        logger.info(f"类别权重: {class_weight_dict}")
        
        # 创建模型训练器
        trainer = ModelTrainer(model_type=model_type)
        
        # 训练并评估
        eval_results = trainer.train_and_evaluate(
            X_train=X_train_split,
            y_train=y_train_split,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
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
        logger.info(f"最佳阈值 (F1): {eval_results['train'].get('best_thresholds', {}).get('f1', {}).get('threshold', 0.5):.2f}")
        
        # 特征重要性
        feature_importance = trainer.get_model().get_feature_importance()
        logger.info("\nTop 10 重要特征:")
        for idx, row in feature_importance.head(10).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        # Step 5: 模型评估和可视化
        logger.info("\n" + "=" * 60)
        logger.info("Step 5: 模型评估和可视化")
        logger.info("=" * 60)
        
        # 创建结果目录
        results_dir = config.DATA_PATH.get('results', 'results/')
        os.makedirs(results_dir, exist_ok=True)
        
        # 创建评估器
        evaluator = ModelEvaluator(save_dir=results_dir)
        
        # 获取模型
        model = trainer.get_model()
        
        # 评估测试集
        if X_test is not None and y_test is not None:
            test_evaluation = evaluator.evaluate_model(
                model=model,
                X=X_test,
                y_true=y_test,
                model_name=f'{model_type}_test',
                generate_plots=generate_plots
            )
            
            results['steps']['evaluation'] = {
                'test_evaluation': test_evaluation
            }
        
        # 保存特征重要性图
        if generate_plots:
            visualizer = MetricsVisualizer(save_dir=results_dir)
            visualizer.plot_feature_importance(
                feature_importance=feature_importance,
                top_n=20,
                title=f'{model_type.upper()} 特征重要性',
                save_filename=f'{model_type}_feature_importance.png'
            )
        
        # Step 6: 保存模型
        logger.info("\n" + "=" * 60)
        logger.info("Step 6: 保存模型")
        logger.info("=" * 60)
        
        model_dir = config.DATA_PATH.get('models', 'models/')
        os.makedirs(model_dir, exist_ok=True)
        
        model_path = os.path.join(model_dir, f'{model_type}_model.pkl')
        trainer.save_model(model_path)
        
        # 保存评估结果
        eval_path = os.path.join(model_dir, f'{model_type}_evaluation.json')
        import json
        with open(eval_path, 'w', encoding='utf-8') as f:
            json.dump(eval_results, f, ensure_ascii=False, indent=2, default=str)
        
        results['steps']['model_saving'] = {
            'model_path': model_path,
            'evaluation_path': eval_path
        }
        
        logger.info(f"模型已保存到: {model_path}")
        
        # Step 7: 反哺机制示例
        logger.info("\n" + "=" * 60)
        logger.info("Step 7: 反哺机制示例")
        logger.info("=" * 60)
        
        # 创建反哺循环
        feedback_loop = FeedbackLoop()
        
        # 模拟预测并存储
        if X_test is not None and len(X_test) > 0:
            logger.info("模拟预测并存储结果...")
            
            # 预测
            predictions = model.predict_proba(X_test)
            
            # 准备预测DataFrame
            pred_df = pd.DataFrame({
                'user_id': [f'user_{i}' for i in range(len(X_test))],
                'prediction_proba': predictions,
                'prediction_label': (predictions >= 0.5).astype(int)
            })
            
            # 存储预测
            prediction_store = feedback_loop.prediction_store
            prediction_store.store_batch_predictions(
                predictions_df=pred_df,
                prediction_time=datetime.now(),
                model_version='v1.0'
            )
            
            # 模拟实际结果收集
            logger.info("模拟实际结果收集...")
            outcome_collector = feedback_loop.outcome_collector
            outcome_collector.simulate_outcomes(accuracy=0.75)
            
            # 查看状态
            status = feedback_loop.get_status()
            results['steps']['feedback_loop'] = {
                'status': status,
                'prediction_cache_size': status['prediction_cache_size']
            }
            
            logger.info(f"预测缓存大小: {status['prediction_cache_size']}")
        
        # 完成
        results['end_time'] = datetime.now().isoformat()
        results['success'] = True
        
        logger.info("\n" + "=" * 60)
        logger.info("完整流程执行完成！")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"流程执行失败: {e}")
        import traceback
        traceback.print_exc()
        results['success'] = False
        results['error'] = str(e)
    
    return results


def demonstrate_feedback_loop():
    """
    演示反哺机制的完整流程
    """
    logger.info("\n" + "=" * 60)
    logger.info("反哺机制演示")
    logger.info("=" * 60)
    
    # 1. 创建预测存储
    prediction_store = PredictionStore()
    
    # 2. 模拟存储一些预测
    logger.info("\n1. 存储预测结果...")
    
    sample_predictions = pd.DataFrame({
        'user_id': [f'u{i:05d}' for i in range(100)],
        'prediction_proba': np.random.uniform(0, 1, 100),
        'prediction_label': np.random.randint(0, 2, 100)
    })
    
    prediction_store.store_batch_predictions(
        predictions_df=sample_predictions,
        prediction_time=datetime.now() - timedelta(days=7),
        model_version='v1.0'
    )
    
    # 3. 查看待反馈的预测
    pending = prediction_store.get_pending_predictions()
    logger.info(f"待反馈的预测数: {len(pending)}")
    
    # 4. 模拟收集实际结果
    logger.info("\n2. 模拟收集实际结果...")
    
    from feedback.feedback_loop import OutcomeCollector
    outcome_collector = OutcomeCollector(prediction_store=prediction_store)
    
    # 模拟75%的准确率
    collected = outcome_collector.simulate_outcomes(accuracy=0.75)
    logger.info(f"收集到的反馈数: {collected}")
    
    # 5. 获取反馈数据
    logger.info("\n3. 获取反馈数据...")
    
    feedback_data = prediction_store.get_feedback_data(
        status=['matched', 'mismatched']
    )
    
    if not feedback_data.empty:
        # 计算基于反馈的性能
        y_true = feedback_data['actual_outcome'].values
        y_pred_proba = feedback_data['prediction_proba'].values
        
        from evaluation.metrics import ClassificationMetrics
        metrics_calculator = ClassificationMetrics()
        metrics = metrics_calculator.calculate_all_metrics(y_true, y_pred_proba)
        
        logger.info(f"基于反馈的AUC: {metrics.get('auc', 0):.4f}")
        logger.info(f"匹配的预测数: {len(feedback_data[feedback_data['feedback_status'] == 'matched'])}")
        logger.info(f"不匹配的预测数: {len(feedback_data[feedback_data['feedback_status'] == 'mismatched'])}")
    
    # 6. 模型更新决策
    logger.info("\n4. 模型更新决策...")
    
    from feedback.feedback_loop import ModelUpdater
    model_updater = ModelUpdater(
        update_frequency=7,
        min_feedback_samples=50,
        performance_threshold=0.02
    )
    
    should_update, reason = model_updater.should_update(feedback_data)
    logger.info(f"是否应该更新模型: {should_update}")
    logger.info(f"原因: {reason}")
    
    logger.info("\n反哺机制演示完成！")


def compare_models():
    """
    比较XGBoost和LightGBM模型性能
    """
    logger.info("\n" + "=" * 60)
    logger.info("模型性能比较 (XGBoost vs LightGBM)")
    logger.info("=" * 60)
    
    # 生成示例数据
    data_loader = DataLoader()
    behavior_df, labels_df = data_loader.generate_sample_data(
        num_users=1000,
        days=30,
        seed=42
    )
    
    # 时间窗口采样
    sampler = TimeWindowSampler(historical_days=14, prediction_days=7)
    
    min_time = behavior_df['timestamp'].min()
    max_time = behavior_df['timestamp'].max()
    
    time_splits = sampler.generate_time_splits(
        start_date=min_time,
        end_date=max_time,
        step_days=7
    )
    
    if not time_splits:
        logger.warning("没有足够的数据进行时间窗口采样")
        return
    
    # 使用第一个时间分割点
    split = time_splits[0]
    historical_df, user_ids, labels = sampler.prepare_sample_for_split(
        behavior_df=behavior_df,
        labels_df=labels_df,
        time_split=split
    )
    
    if len(user_ids) == 0:
        logger.warning("没有有效用户数据")
        return
    
    # 特征工程
    feature_engineer = FeatureEngineer()
    features = feature_engineer.extract_all_features(
        df=historical_df,
        user_ids=user_ids,
        end_time=split['historical_end']
    )
    
    X, encoders = feature_engineer.preprocess_features(features, encoding_method='label')
    y = labels
    
    # 划分训练和测试
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # 训练XGBoost
    logger.info("\n训练 XGBoost 模型...")
    xgb_trainer = ModelTrainer(model_type='xgboost')
    xgb_trainer.train_and_evaluate(
        X_train=X_train, y_train=y_train,
        X_val=X_test, y_val=y_test
    )
    
    # 训练LightGBM
    logger.info("\n训练 LightGBM 模型...")
    lgb_trainer = ModelTrainer(model_type='lightgbm')
    lgb_trainer.train_and_evaluate(
        X_train=X_train, y_train=y_train,
        X_val=X_test, y_val=y_test
    )
    
    # 比较结果
    xgb_eval = xgb_trainer.get_evaluation_results()
    lgb_eval = lgb_trainer.get_evaluation_results()
    
    logger.info("\n" + "-" * 60)
    logger.info("模型性能比较")
    logger.info("-" * 60)
    
    for dataset in ['train', 'validation']:
        if dataset in xgb_eval and dataset in lgb_eval:
            logger.info(f"\n{dataset.upper()} 集:")
            logger.info(f"  XGBoost AUC: {xgb_eval[dataset].get('auc', 0):.4f}")
            logger.info(f"  LightGBM AUC: {lgb_eval[dataset].get('auc', 0):.4f}")
            
            xgb_best = xgb_eval[dataset].get('best_thresholds', {}).get('f1', {})
            lgb_best = lgb_eval[dataset].get('best_thresholds', {}).get('f1', {})
            
            logger.info(f"  XGBoost 最佳F1: {xgb_best.get('f1', 0):.4f} (阈值: {xgb_best.get('threshold', 0.5):.2f})")
            logger.info(f"  LightGBM 最佳F1: {lgb_best.get('f1', 0):.4f} (阈值: {lgb_best.get('threshold', 0.5):.2f})")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='用户购买预测机器学习项目')
    parser.add_argument('--mode', type=str, default='full',
                       choices=['full', 'feedback', 'compare'],
                       help='运行模式: full(完整流程), feedback(反哺机制演示), compare(模型比较)')
    parser.add_argument('--model', type=str, default='xgboost',
                       choices=['xgboost', 'lightgbm'],
                       help='模型类型')
    parser.add_argument('--sample', action='store_true', default=True,
                       help='使用示例数据')
    parser.add_argument('--no-plots', action='store_true', default=False,
                       help='不生成可视化图表')
    
    args = parser.parse_args()
    
    if args.mode == 'full':
        # 运行完整流程
        results = run_full_pipeline(
            use_sample_data=args.sample,
            model_type=args.model,
            generate_plots=not args.no_plots
        )
        
        # 打印结果摘要
        print("\n" + "=" * 60)
        print("运行结果摘要")
        print("=" * 60)
        
        if results.get('success'):
            for step_name, step_data in results.get('steps', {}).items():
                print(f"\n{step_name.upper()}:")
                for key, value in step_data.items():
                    if isinstance(value, (int, float, str)):
                        print(f"  {key}: {value}")
        else:
            print(f"执行失败: {results.get('error', '未知错误')}")
    
    elif args.mode == 'feedback':
        # 演示反哺机制
        demonstrate_feedback_loop()
    
    elif args.mode == 'compare':
        # 比较模型性能
        compare_models()
