# from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
# from sklearn.metrics import accuracy_score, classification_report
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
# from feature_select import feature_select
# from sklearn.model_selection import train_test_split
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
#
# omic1, omic2, labels, feature_list = feature_select('ROSMAP')
# omic1 = pd.DataFrame(omic1)
# labels = pd.Series(labels)
#
# X_train, X_test, y_train, y_test = train_test_split(omic1, labels, test_size=0.2, random_state=42)
#
# rf_model = RandomForestClassifier(random_state=42)
# rf_model.fit(X_train, y_train)
#
# # gb_model = GradientBoostingClassifier(random_state=42)
# # gb_model.fit(X_train, y_train)
# #
# # adaboost_model = AdaBoostClassifier(random_state=42, algorithm='SAMME')
# # adaboost_model.fit(X_train, y_train)
# #
# # results = []
# # # 定义函数计算并保存指标
# # def evaluate_model(model_name, model, X_test, y_test):
# #     y_pred = model.predict(X_test)
# #     y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
# #     # 计算指标
# #     accuracy = accuracy_score(y_test, y_pred)
# #     precision = precision_score(y_test, y_pred, average='weighted')
# #     recall = recall_score(y_test, y_pred, average='weighted')
# #     f1 = f1_score(y_test, y_pred, average='weighted')
# #     roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr') if y_prob is not None else np.nan
# #
# #     # 存储结果
# #     results.append({
# #         "Accuracy": accuracy,
# #         "Precision": precision,
# #         "Recall": recall,
# #         "F1-score": f1,
# #         "ROC-AUC": roc_auc,
# #         "Model": model_name
# #     })
# #
# # evaluate_model("RF", rf_model, X_test, y_test)
# # evaluate_model("GBM", gb_model, X_test, y_test)
# # evaluate_model("AdaBoost", adaboost_model, X_test, y_test)
# # results_df = pd.DataFrame(results)
# # print(results_df)
#
# import shap
# # 随机森林 SHAP 值计算
# rf_explainer = shap.TreeExplainer(rf_model)
# rf_shap_values = rf_explainer(X_train)
# # rf_shap_df = pd.DataFrame(rf_shap_values[:,:,0].values, columns=X_train.columns)
# rf_shap_df = pd.DataFrame(rf_shap_values[1], columns=X_train.columns)  # 选择第二类 (1)，假设是二分类问题
# print(rf_shap_df)

#
# # 梯度提升 SHAP 值计算
# gb_explainer = shap.TreeExplainer(gb_model)
# gb_shap_values = gb_explainer(X_train)
# gb_shap_df = pd.DataFrame(gb_shap_values, columns=X_train.columns)
#
# # AdaBoost SHAP 值计算
# # 降低 X_train 的数据规模（可以根据需要调整 100）
# sample_X_train = X_train.sample(100, random_state=42)
# # 使用 KernelExplainer 来解释 AdaBoost 模型
# adaboost_explainer = shap.KernelExplainer(adaboost_model.predict, sample_X_train)
# adaboost_shap_values = adaboost_explainer.shap_values(sample_X_train)
# adaboost_shap_df = pd.DataFrame(adaboost_shap_values, columns=X_train.columns[:sample_X_train.shape[1]])

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from feature_select import feature_select
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

omic1, omic2, labels, feature_list = feature_select('ROSMAP')
omic1 = pd.DataFrame(omic1,columns=feature_list[0])
labels = pd.Series(labels)
features = pd.Series(feature_list[0])
features.to_csv("features.csv")

X_train, X_test, y_train, y_test = train_test_split(omic1, labels, test_size=0.2, random_state=42)

# 创建并训练随机森林模型
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# 计算SHAP值
# 使用TreeExplainer计算SHAP值
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_train)

# 可视化SHAP值的summary plot
shap.summary_plot(shap_values[0], X_train)  # 选择类别0的SHAP值
plt.savefig("shap_summary_plot.png", dpi=300, bbox_inches="tight")


# print(len(shap_values))
# print(f"SHAP values for class 0: {shap_values[0]}")
# print(f"SHAP values for class 1: {shap_values[1]}")

# shap_df = pd.DataFrame(shap_values[0], columns=X_train.columns)
# print(shap_df)
# shap.summary_plot(shap_values[0], X_train)


