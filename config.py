# 配置文件 - 定义项目参数

# 数据路径
DATA_PATH = {
    'raw': 'data/raw/',
    'processed': 'data/processed/',
    'features': 'data/features/',
    'models': 'models/',
    'results': 'results/'
}

# 时间窗口设置
TIME_WINDOWS = {
    'historical': [1, 3, 7, 14, 30],  # 历史行为统计窗口（天）
    'prediction': 7,  # 预测窗口（天）
    'gap': 1  # 历史数据和预测数据之间的间隔（天）
}

# 行为类型
BEHAVIOR_TYPES = ['click', 'view', 'cart', 'favorite']

# 特征工程参数
FEATURE_PARAMS = {
    'sequence_length': 10,  # 序列行为编码的最大长度
    'time_decay': 0.95,  # 时间衰减因子
    'categorical_encoding': 'target'  # 类别特征编码方式：one-hot, target, label
}

# 模型参数
MODEL_PARAMS = {
    'xgboost': {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'learning_rate': 0.05,
        'max_depth': 6,
        'min_child_weight': 1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0,
        'reg_alpha': 0,
        'reg_lambda': 1,
        'random_state': 42,
        'n_estimators': 1000,
        'early_stopping_rounds': 50
    },
    'lightgbm': {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'max_depth': 6,
        'num_leaves': 31,
        'min_child_samples': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0,
        'reg_lambda': 1,
        'random_state': 42,
        'n_estimators': 1000,
        'early_stopping_rounds': 50
    }
}

# 评估参数
EVAL_PARAMS = {
    'test_size': 0.2,
    'validation_size': 0.1,
    'random_state': 42,
    'stratify': True
}

# 反哺机制参数
FEEDBACK_PARAMS = {
    'update_frequency': 7,  # 模型更新频率（天）
    'min_feedback_samples': 100,  # 最小反馈样本数
    'performance_threshold': 0.02,  # 性能提升阈值
    'online_learning': True  # 是否启用在线学习
}

# 日志配置
LOG_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': 'logs/app.log'
}
