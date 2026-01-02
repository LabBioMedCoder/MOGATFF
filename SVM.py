import numpy as np
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from feature_select import feature_select
import pandas as pd


data_folder = 'BRCA'

if data_folder == 'ROSMAP':
    omic1, omic2, labels, _ = feature_select(data_folder)
    num_epoch = 1000
    adj_parameter = 2
    omic1 = pd.DataFrame(omic1)
    omic2 = pd.DataFrame(omic2)
    X = pd.concat([omic1, omic2], axis=1)
    labels = pd.Series(labels).values

if data_folder == 'BRCA':
    omic1 = pd.read_csv('BRCA/1_tr.csv', header=None)
    omic2 = pd.read_csv('BRCA/2_tr.csv', header=None)
    labels = pd.read_csv('BRCA/labels_tr.csv', header=None)[0].values
    X = pd.concat([omic1, omic2], axis=1)
    num_epoch = 2000
    adj_parameter = 8


X = X.values
y = labels

# 初始化XGBoost模型
xgb_model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss')

# 初始化交叉验证
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 存储评价指标
metrics = {
    "accuracy": [],
    "f1_weighted": [],
    "f1_micro": []
}

# 进行五折交叉验证
for train_index, test_index in kf.split(X, y):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # 训练 XGBoost 模型
    xgb_model.fit(X_train, y_train)

    # 预测
    y_pred = xgb_model.predict(X_test)

    # 计算评价指标
    metrics["accuracy"].append(accuracy_score(y_test, y_pred))
    metrics["f1_weighted"].append(f1_score(y_test, y_pred, average='weighted'))
    metrics["f1_micro"].append(f1_score(y_test, y_pred, average='micro'))

# 计算平均值和标准差
avg_metrics = {metric: np.mean(values) for metric, values in metrics.items()}
std_metrics = {metric: np.std(values) for metric, values in metrics.items()}

# 输出结果
print("五折交叉验证各评价指标：")
for metric, values in metrics.items():
    print(f"{metric}: {values}")

print("\n五折交叉验证平均值和标准差：")
for metric in metrics.keys():
    print(f"{metric}: mean = {avg_metrics[metric]:.4f}, std = {std_metrics[metric]:.4f}")