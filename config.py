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
    'time_decay': 0.95,  # 时间衰减因子（传统固定衰减）
    'categorical_encoding': 'target'  # 类别特征编码方式：one-hot, target, label
}

# ============================================================================
# 增强特征工程参数（新增）
# ============================================================================

# 可学习的衰减加权窗口参数
DECAY_WEIGHT_PARAMS = {
    'default_decay_type': 'exponential',  # exponential, logarithmic, sigmoid, linear, step
    'half_life_days': {
        'click': 3.0,      # 点击行为半衰期短
        'view': 5.0,       # 浏览行为半衰期中等
        'cart': 14.0,      # 加购行为半衰期长
        'favorite': 21.0   # 收藏行为半衰期最长
    },
    'max_weight': 1.0,
    'min_weight': 0.01,
    'steepness': 1.0,  # 用于sigmoid衰减
    # 时间分桶设置
    'time_buckets': [
        (0, 1),      # 最近1天
        (1, 3),       # 1-3天
        (3, 7),       # 3-7天
        (7, 14),      # 7-14天
        (14, 30),     # 14-30天
        (30, float('inf'))  # 30天以上
    ]
}

# 用户生命周期阶段参数
LIFECYCLE_PARAMS = {
    'new_customer_days': 7,      # 新客定义：首次行为后7天内
    'dormant_days': 14,          # 沉睡定义：最近14天无行为
    'churned_days': 30,          # 流失定义：最近30天无行为
    'min_active_behaviors': 5,   # 活跃用户最小行为数
    'min_active_days': 3         # 活跃用户最小活跃天数
}

# 时间顺序数据划分参数
TIME_SPLIT_PARAMS = {
    'train_ratio': 0.6,          # 训练集比例
    'val_ratio': 0.2,            # 验证集比例
    'test_ratio': 0.2,           # 测试集比例
    'gap_days': 1,               # 各数据集之间的间隔天数（防止信息泄露）
    'n_cv_folds': 5,             # 时间序列交叉验证折数
    'use_enhanced_features': True,  # 是否使用增强特征
    'use_lifecycle_features': True,  # 是否使用生命周期特征
    'use_time_based_split': True     # 是否使用时间顺序划分
}

# 分层建模参数
STRATIFIED_MODEL_PARAMS = {
    'enable_stratified_modeling': True,  # 是否启⽤分层建模
    'strata_columns': ['lifecycle_stage', 'strata_activity'],  # 分层变量
    'strata_weighting': True,           # 是否使用分层权重
    'min_samples_per_strata': 50        # 每层最小样本数
}

# ============================================================================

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
