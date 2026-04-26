# 用户购买预测机器学习项目

基于用户行为日志（点击、浏览、加购、收藏）预测其未来7天内是否会下单购买的机器学习项目。

## 项目概述

本项目旨在通过分析用户的历史行为数据，构建机器学习模型来预测用户在未来7天内的购买意愿。项目包含完整的机器学习流程：数据加载、特征工程、模型训练、评估和反哺机制。

## 核心功能

- **数据特点分析**：详细分析用户行为日志的数据结构和分布特点
- **特征工程**：时间窗口统计、序列行为编码、用户画像特征
- **模型训练**：支持XGBoost和LightGBM两种梯度提升模型
- **评估指标**：AUC、召回率、精确率、F1分数等多种评估指标
- **反哺机制**：预测结果追踪、实际结果收集、模型更新策略、性能监控

## 项目结构

```
423f07/
├── config.py              # 项目配置文件
├── requirements.txt       # Python依赖包
├── main.py               # 主程序入口
├── data/                 # 数据处理模块
│   ├── __init__.py
│   ├── data_loader.py    # 数据加载器
│   └── data_description.md  # 数据特点说明
├── features/             # 特征工程模块
│   ├── __init__.py
│   └── feature_engineering.py  # 特征提取
├── models/               # 模型模块
│   ├── __init__.py
│   └── model_training.py # 模型训练和调优
├── evaluation/           # 评估指标模块
│   ├── __init__.py
│   └── metrics.py        # 指标计算和可视化
├── feedback/             # 反哺机制模块
│   ├── __init__.py
│   └── feedback_loop.py  # 反哺循环
├── data/raw/             # 原始数据目录
├── data/processed/       # 处理后数据目录
├── models/               # 模型保存目录
├── results/              # 结果保存目录
└── logs/                 # 日志目录
```

## 数据特点说明

### 行为类型

- **点击 (Click)**：最常见的行为类型，表示初步兴趣
- **浏览 (View)**：查看商品详情页，比点击更能表示兴趣程度
- **加购 (Cart)**：将商品加入购物车，表示较强的购买意愿
- **收藏 (Favorite)**：收藏商品，表示长期兴趣

### 数据特点

1. **时间序列性**：用户行为按时间顺序发生，近期行为影响更大
2. **类别不平衡**：转化率通常很低（1-5%），正样本稀少
3. **长尾分布**：少数活跃用户贡献大多数行为
4. **周期性**：存在日周期、周周期、月周期行为模式

详细数据说明请参考 [data/data_description.md](data/data_description.md)。

## 特征工程方法

### 1. 时间窗口统计特征

基于不同时间窗口（1天、3天、7天、14天、30天）计算统计特征：

- **行为计数**：各行为类型的数量和占比
- **时间衰减**：使用时间衰减因子加权近期行为
- **价格统计**：平均价格、价格标准差、最高价/最低价
- **活跃度**：活跃天数、日均行为数
- **会话特征**：会话数、每会话平均行为数
- **设备和渠道**：主要设备类型、主要渠道来源
- **商品和分类**：不同商品数、不同分类数、主要分类
- **时间模式**：高峰小时、夜间行为比例

### 2. 序列行为编码特征

捕获用户行为序列的模式：

- **最近行为序列**：最近N个行为的类型（独热编码）
- **行为转换模式**：相邻行为的转换统计（如点击→加购）
- **时间间隔**：相邻行为的平均时间间隔、标准差
- **连续行为**：连续相同行为的最大次数和平均次数
- **价格趋势**：价格序列的递增/递减趋势
- **会话序列**：会话变化次数、当前会话长度

### 3. 用户画像特征

构建用户长期画像：

- **活跃度**：总行为数、活跃天数、活跃度评分
- **生命周期**：首次行为时间、最近行为时间、用户生命周期
- **行为偏好**：各行为类型的占比
- **价格偏好**：平均价格、价格标准差、主要价格区间
- **设备偏好**：主要设备、设备多样性
- **渠道偏好**：主要渠道、渠道多样性
- **时间偏好**：偏好小时、偏好星期
- **分类偏好**：主要分类、分类多样性、分类集中度

## 模型选型

### XGBoost (eXtreme Gradient Boosting)

**优点**：
- 正则化：支持L1和L2正则化，防止过拟合
- 并行处理：特征粒度的并行计算
- 缺失值处理：自动处理缺失值
- 早停机制：支持早停防止过拟合

**适用场景**：
- 高维稀疏特征
- 需要高度可解释性
- 特征重要性分析

### LightGBM (Light Gradient Boosting Machine)

**优点**：
- 更快的训练速度：使用GOSS（Gradient-based One-Side Sampling）
- 更低的内存占用：使用直方图算法
- 更好的准确率：支持Leaf-wise生长策略
- 支持类别特征：原生支持类别特征，无需独热编码

**适用场景**：
- 大规模数据集
- 需要快速迭代
- 大量类别特征

### 模型对比

| 特性 | XGBoost | LightGBM |
|------|---------|----------|
| 训练速度 | 较快 | 更快 |
| 内存占用 | 中等 | 较低 |
| 准确率 | 高 | 高 |
| 可解释性 | 好 | 好 |
| 类别特征支持 | 需要编码 | 原生支持 |
| 过拟合风险 | 较低 | 较低（需调参） |

## 评估指标

### 1. 排序指标

#### AUC (Area Under ROC Curve)

**定义**：ROC曲线下的面积，衡量模型区分正负样本的能力。

**计算公式**：
```
AUC = Σ[(TP_i * TN_j - FP_i * FN_j)] / (P * N)
```
其中P为正样本数，N为负样本数。

**解读**：
- AUC = 1.0：完美分类
- AUC = 0.5：随机分类
- AUC < 0.5：比随机还差

**适用场景**：
- 类别不平衡数据
- 关注整体排序能力
- 模型比较

#### PR AUC (Area Under Precision-Recall Curve)

**定义**：精确率-召回率曲线下的面积。

**特点**：
- 比AUC更关注正样本
- 对类别不平衡更敏感
- 适合高不平衡数据

### 2. 分类指标（基于阈值）

#### 召回率 (Recall / Sensitivity / True Positive Rate)

**定义**：被正确预测为正的正样本占所有正样本的比例。

**计算公式**：
```
Recall = TP / (TP + FN)
```

**解读**：
- 高召回率：较少漏掉正样本
- 代价：可能增加误判（FP增加）

**业务意义**：
- 不希望错过潜在购买用户时使用
- 例如：营销活动希望覆盖尽可能多的潜在客户

#### 精确率 (Precision)

**定义**：被预测为正的样本中实际为正的比例。

**计算公式**：
```
Precision = TP / (TP + FP)
```

**解读**：
- 高精确率：预测为正的样本中真正为正的比例高
- 代价：可能漏掉一些正样本（FN增加）

**业务意义**：
- 希望提高营销效率时使用
- 例如：精准营销，只对高概率用户投放

#### F1分数 (F1-Score)

**定义**：精确率和召回率的调和平均。

**计算公式**：
```
F1 = 2 * (Precision * Recall) / (Precision + Recall)
```

**特点**：
- 平衡精确率和召回率
- 适用于两者同等重要的场景

#### Fβ分数 (Fβ-Score)

**定义**：带权重的F分数。

**计算公式**：
```
Fβ = (1 + β²) * (Precision * Recall) / (β² * Precision + Recall)
```

**参数说明**：
- β = 1：等价于F1分数
- β > 1：更看重召回率（如β=2）
- β < 1：更看重精确率（如β=0.5）

### 3. 混淆矩阵

```
                    预测为正    预测为负
实际为正      TP (真正)    FN (假负)
实际为负      FP (假正)    TN (真负)
```

**衍生指标**：
- **真阳性率 (TPR)** = TP / (TP + FN) = 召回率
- **假阳性率 (FPR)** = FP / (FP + TN)
- **真阴性率 (TNR)** = TN / (FP + TN) = 特异度
- **G-mean** = √(TPR * TNR)

### 4. 概率指标

#### 对数损失 (Log Loss)

**定义**：衡量预测概率与实际标签的差异。

**计算公式**：
```
Log Loss = -1/N * Σ[y_i * log(p_i) + (1-y_i) * log(1-p_i)]
```

**特点**：
- 惩罚置信度高但错误的预测
- 适用于概率校准要求高的场景

#### Brier分数 (Brier Score)

**定义**：预测概率与实际结果的均方误差。

**计算公式**：
```
Brier Score = 1/N * Σ[(p_i - y_i)²]
```

**特点**：
- 范围在0到1之间
- 越小越好

### 5. 阈值选择策略

#### 基于业务成本

考虑不同错误类型的成本：
- **假阳性成本**：营销费用浪费
- **假阴性成本**：失去潜在客户

**最优阈值**：最小化总成本

```
总成本 = FP * 假阳性成本 + FN * 假阴性成本
```

#### 基于业务目标

1. **最大化覆盖**（高召回率）：
   - 阈值设低（如0.3）
   - 场景：拉新活动、品牌曝光

2. **最大化效率**（高精确率）：
   - 阈值设高（如0.7）
   - 场景：精准营销、高价值客户

3. **平衡策略**：
   - 基于F1分数选择
   - 场景：常规营销活动

## 反哺机制

反哺机制是将模型预测结果与实际结果进行对比，持续改进模型性能的闭环系统。

### 1. 系统架构

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  模型预测   │────▶│  预测存储    │────▶│  结果追踪   │
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                   │
                                                   ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  性能监控   │◀────│  模型更新    │◀────│  实际收集   │
└─────────────┘     └──────────────┘     └─────────────┘
```

### 2. 核心组件

#### 预测存储 (PredictionStore)

**功能**：
- 存储单个预测结果
- 批量存储预测结果
- 管理预测状态（待反馈、已匹配、不匹配）
- 支持按时间、用户查询

**存储字段**：
```python
{
    'prediction_id': '唯一标识',
    'user_id': '用户ID',
    'prediction_time': '预测时间',
    'prediction_proba': '预测概率',
    'prediction_label': '预测标签',
    'model_version': '模型版本',
    'features': '预测时使用的特征',
    'actual_outcome': '实际结果',
    'actual_time': '实际发生时间',
    'feedback_status': '反馈状态'
}
```

#### 实际结果收集 (OutcomeCollector)

**功能**：
- 从订单数据收集实际结果
- 从行为数据收集实际结果
- 模拟实际结果（用于测试）

**收集方式**：

1. **订单数据匹配**：
   - 查找预测时间后7天内的订单
   - 匹配用户ID和时间窗口

2. **行为数据匹配**：
   - 查找购买类型的行为记录
   - 匹配用户ID和时间窗口

#### 模型更新策略 (ModelUpdater)

**更新条件**：

1. **时间频率**：
   - 默认7天更新一次
   - 可根据业务需求调整

2. **样本数量**：
   - 最小反馈样本数（默认100）
   - 确保更新的统计显著性

3. **性能提升**：
   - 新模型性能需超过阈值（默认2%）
   - 避免无意义的更新

**更新方式**：

1. **在线学习 (Online Learning)**：
   - 使用新数据增量更新模型
   - LightGBM支持继续训练
   - 适合实时场景

2. **全量更新 (Full Retraining)**：
   - 合并历史数据和新数据
   - 重新训练模型
   - 适合周期性更新

#### 性能监控 (PerformanceMonitor)

**监控指标**：

1. **模型性能监控**：
   - AUC变化趋势
   - 召回率/精确率变化
   - 与基线性能对比

2. **预测分布漂移**：
   - 预测均值漂移
   - 预测标准差漂移
   - 分布变化检测

**告警机制**：

| 告警类型 | 触发条件 | 严重程度 |
|---------|---------|---------|
| AUC下降 | AUC下降超过5% | 警告/严重 |
| 召回率下降 | 召回率下降超过10% | 警告 |
| 预测漂移 | 分布变化超过10% | 警告 |

### 3. 工作流程

#### 单次反哺循环

```python
1. 存储预测结果
   │
   ▼
2. 等待预测窗口结束（7天）
   │
   ▼
3. 收集实际结果（订单/购买行为）
   │
   ▼
4. 更新预测状态（匹配/不匹配）
   │
   ▼
5. 计算基于反馈的性能指标
   │
   ▼
6. 检查是否需要更新模型
   │
   ├── 是 ──▶ 7. 执行模型更新
   │              │
   │              ▼
   │           8. 部署新版本
   │
   └── 否 ──▶ 9. 记录状态，等待下一次循环
```

#### 持续反哺循环

```python
# 伪代码示例
while True:
    # 1. 获取最新数据
    orders_df = get_recent_orders()
    behavior_df = get_recent_behaviors()
    
    # 2. 运行反哺循环
    result = feedback_loop.run_cycle(
        current_model=current_model,
        orders_df=orders_df,
        behavior_df=behavior_df
    )
    
    # 3. 如果模型更新，切换到新版本
    if result['model_updated']:
        current_model = result['updated_model']
    
    # 4. 等待下一次循环
    sleep(interval_hours * 3600)
```

### 4. 业务价值

#### 1. 持续改进

- **模型自适应**：随用户行为变化自动调整
- **概念漂移处理**：及时发现并处理数据分布变化
- **性能保持**：维持模型在生产环境的最佳性能

#### 2. 闭环学习

- **预测→验证→学习**：完整的机器学习闭环
- **数据利用率**：最大化利用每次预测的价值
- **增量价值**：每次更新都带来性能提升

#### 3. 可解释性

- **性能追踪**：完整的性能历史记录
- **变更审计**：所有模型更新都有迹可循
- **问题定位**：快速定位性能下降原因

## 安装和使用

### 环境要求

- Python 3.7+
- pip 或 conda

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行项目

#### 1. 完整流程

```bash
# 使用示例数据运行完整流程
python main.py --mode full --model xgboost --sample

# 不生成可视化图表
python main.py --mode full --model lightgbm --sample --no-plots
```

#### 2. 反哺机制演示

```bash
python main.py --mode feedback
```

#### 3. 模型比较

```bash
python main.py --mode compare
```

### 命令行参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| --mode | str | full | 运行模式：full, feedback, compare |
| --model | str | xgboost | 模型类型：xgboost, lightgbm |
| --sample | flag | True | 使用示例数据 |
| --no-plots | flag | False | 不生成可视化图表 |

### 代码示例

#### 1. 快速开始

```python
from main import run_full_pipeline

# 运行完整流程
results = run_full_pipeline(
    use_sample_data=True,
    model_type='xgboost',
    generate_plots=True
)

print(f"训练AUC: {results['steps']['model_training']['train_auc']:.4f}")
print(f"验证AUC: {results['steps']['model_training']['validation_auc']:.4f}")
```

#### 2. 特征工程

```python
from features import FeatureEngineer
from data import DataLoader

# 加载数据
data_loader = DataLoader()
behavior_df, labels_df = data_loader.generate_sample_data()

# 特征工程
feature_engineer = FeatureEngineer()
features = feature_engineer.extract_all_features(
    df=behavior_df,
    user_ids=behavior_df['user_id'].unique(),
    end_time=behavior_df['timestamp'].max()
)

# 预处理特征
processed_features, encoders = feature_engineer.preprocess_features(
    features=features,
    encoding_method='label'
)
```

#### 3. 模型训练

```python
from models import ModelTrainer
from sklearn.model_selection import train_test_split

# 划分数据
X_train, X_val, y_train, y_val = train_test_split(
    processed_features, labels, test_size=0.2
)

# 训练模型
trainer = ModelTrainer(model_type='xgboost')
eval_results = trainer.train_and_evaluate(
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val
)

# 保存模型
trainer.save_model('models/xgboost_model.pkl')
```

#### 4. 模型评估

```python
from evaluation import ModelEvaluator

# 创建评估器
evaluator = ModelEvaluator(save_dir='results/')

# 评估模型
evaluation = evaluator.evaluate_model(
    model=trainer.get_model(),
    X=X_val,
    y_true=y_val,
    model_name='xgboost',
    generate_plots=True
)

print(f"AUC: {evaluation['metrics']['auc']:.4f}")
print(f"最佳F1: {evaluation['metrics']['best_thresholds']['f1']['f1']:.4f}")
```

#### 5. 反哺机制

```python
from feedback import FeedbackLoop, PredictionStore

# 创建预测存储
prediction_store = PredictionStore()

# 存储预测
prediction_store.store_prediction(
    user_id='u00001',
    prediction_time=datetime.now(),
    prediction_proba=0.75,
    prediction_label=1,
    model_version='v1.0'
)

# 创建反哺循环
feedback_loop = FeedbackLoop(prediction_store=prediction_store)

# 运行一次循环
result = feedback_loop.run_cycle(
    current_model=model,
    simulate=True  # 模拟实际结果
)

print(f"模型是否更新: {result['model_updated']}")
```

## 配置说明

主要配置在 `config.py` 中：

### 时间窗口设置

```python
TIME_WINDOWS = {
    'historical': [1, 3, 7, 14, 30],  # 历史行为统计窗口
    'prediction': 7,                      # 预测窗口
    'gap': 1                               # 间隔窗口
}
```

### 特征工程参数

```python
FEATURE_PARAMS = {
    'sequence_length': 10,      # 序列行为编码长度
    'time_decay': 0.95,         # 时间衰减因子
    'categorical_encoding': 'target'  # 编码方式
}
```

### 模型参数

```python
MODEL_PARAMS = {
    'xgboost': {
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        # ...
    },
    'lightgbm': {
        'learning_rate': 0.05,
        'max_depth': 6,
        'num_leaves': 31,
        # ...
    }
}
```

### 反哺机制参数

```python
FEEDBACK_PARAMS = {
    'update_frequency': 7,           # 更新频率（天）
    'min_feedback_samples': 100,     # 最小反馈样本数
    'performance_threshold': 0.02,   # 性能提升阈值
    'online_learning': True          # 是否启用在线学习
}
```

## 输出说明

### 模型保存

- `models/xgboost_model.pkl`：训练好的模型
- `models/xgboost_evaluation.json`：模型评估结果

### 可视化图表

保存在 `results/` 目录：

- `xgboost_roc_curve.png`：ROC曲线
- `xgboost_pr_curve.png`：PR曲线
- `xgboost_threshold_metrics.png`：阈值指标图
- `xgboost_confusion_matrix.png`：混淆矩阵
- `xgboost_feature_importance.png`：特征重要性

### 日志

保存在 `logs/` 目录：
- 运行日志
- 错误日志

## 最佳实践

### 1. 数据处理

- **数据质量**：确保数据清洗和异常值处理
- **时间对齐**：统一时间格式和时区
- **数据分区**：按日期分区存储，提高查询效率

### 2. 特征工程

- **特征选择**：使用特征重要性筛选关键特征
- **特征监控**：监控特征分布变化
- **特征版本**：记录特征工程的版本

### 3. 模型训练

- **验证策略**：使用时间分割验证，避免数据泄漏
- **类别平衡**：使用类别权重或过采样/欠采样
- **早停机制**：防止过拟合，节省训练时间

### 4. 模型评估

- **多维度评估**：不要只看AUC，考虑业务指标
- **阈值优化**：基于业务成本选择最优阈值
- **稳定性验证**：在多个时间窗口验证模型稳定性

### 5. 反哺机制

- **自动化**：尽量自动化整个反哺流程
- **监控告警**：设置合理的告警阈值
- **版本管理**：保留历史模型版本，支持回滚
- **A/B测试**：新版本上线前进行A/B测试

## 扩展建议

### 1. 高级特征

- **嵌入特征**：使用Word2Vec或GNN学习用户/商品嵌入
- **深度学习特征**：使用LSTM/Transformer处理序列
- **交叉特征**：自动特征交叉（如FM、FFM）

### 2. 模型增强

- **模型集成**：Stacking、Blending等集成方法
- **多任务学习**：同时预测购买、加购、收藏等
- **因果推断**：区分相关性和因果性

### 3. 系统优化

- **分布式训练**：使用Dask或Spark处理大规模数据
- **实时预测**：使用Flask/FastAPI部署在线预测服务
- **特征存储**：使用Feast等特征存储平台

### 4. 可解释性

- **SHAP值**：计算每个预测的特征贡献
- **LIME**：局部可解释性
- **部分依赖图**：特征与预测的关系

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request！

---

**注意**：本项目使用示例数据进行演示。在实际生产环境中，请替换为真实的业务数据，并根据实际情况调整参数和策略。
