# import torch
# import torch.nn as nn
# import torch.optim as optim
# import shap
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, roc_auc_score
# from feature_select import feature_select
# from model import LinearLayer_Binary
# import matplotlib.pyplot as plt
#
# device = 'cuda' if torch.cuda.is_available() else 'cpu'
#
# omic1, omic2, labels = feature_select('ROSMAP')
# num_epoch = 1000
# adj_parameter = 2
#
# X_train, X_test, y_train, y_test = train_test_split(omic1, labels, test_size=0.2, random_state=42)
#
# # # 转换为torch张量
# X_train_tensor = torch.tensor(X_train, dtype=torch.float32, device=device)
# labels_tr_tensor = torch.LongTensor(y_train).to(device)
# X_test_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)
#
# # # 初始化模型、损失函数和优化器
# lr_e = 1e-3
# reg = 0.01
#
# model = LinearLayer_Binary(X_train_tensor.shape[1],1)
# model = model.to(device)
# optim_dict = torch.optim.Adam(list(model.parameters()), lr=lr_e, weight_decay=reg)
# criterion = torch.nn.BCELoss(reduction='none')
#
# print("Classifier is training!!!")
# for epoch in range(500):
#     model.train()
#     labels = labels_tr_tensor.float().unsqueeze(1)
#     optim_dict.zero_grad()
#     ci = model(X_train_tensor)
#     loss = torch.mean(criterion(ci, labels))
#     loss.backward()
#     optim_dict.step()
#
# threshold = 0.5
# model.eval()
# ci = model(X_test_tensor).cpu().detach().numpy()
# preds = ci.squeeze(1)
# predicted_labels = (preds > threshold).astype(int)
# y_test = y_test.astype(int)
# acc = accuracy_score(y_test, predicted_labels)
# print(f"准确率 (Accuracy): {acc}")
# auc = roc_auc_score(y_test, ci)
# print(f'AUC: {auc:.4f}')
#
# explainer = shap.GradientExplainer(model, X_train_tensor)
# shap_values = explainer.shap_values(X_test_tensor[:10])
# print(len(shap_values))
#
#
# # 使用 matplotlib 保存 summary_plot
# # fig = plt.figure()  # 创建一个新的图形对象
# # shap_values_matrix = shap_values[0]
# # print(shap_values_matrix)
#
# # shap.summary_plot(shap_values[0], X_test_tensor[:10].cpu().detach().numpy(), show=False)  # `show=False` 不直接显示图形
# # plt.savefig("shap_summary_plot.png")  # 保存为 PNG 文件
# # plt.close(fig)  # 关闭图形以释放内存
# #
# # print("SHAP summary plot 已保存为 shap_summary_plot.png")


# 1.特征打乱方法
# a.神经网络上
# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, roc_auc_score
# from feature_select import feature_select
# from model import LinearLayer_Binary
#
# omic1, omic2, labels, feature_list = feature_select('ROSMAP')
# X_train, X_test, y_train, y_test = train_test_split(omic2, labels, test_size=0.2, random_state=42)
#
# # 将数据转换为 torch 张量
# X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
# y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
# X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
# y_test_tensor = torch.tensor(y_test, dtype=torch.float32)
#
# # 初始化模型，损失函数和优化器
# model = LinearLayer_Binary(X_train_tensor.shape[1], 1)
# optim_dict = torch.optim.Adam(list(model.parameters()), lr=1e-3, weight_decay=0.01)
# criterion = torch.nn.BCELoss(reduction='none')
#
# print("Classifier is training!!!")
# for epoch in range(500):
#     model.train()
#     labels = y_train_tensor.float().unsqueeze(1)
#     optim_dict.zero_grad()
#     ci = model(X_train_tensor)
#     loss = torch.mean(criterion(ci, labels))
#     loss.backward()
#     optim_dict.step()
#
# model.eval()
# with torch.no_grad():
#     ci = model(X_test_tensor).cpu().detach().numpy()
#     preds = ci.squeeze(1)
#     predicted_labels = (preds > 0.5).astype(int)
#     y_test = y_test.astype(int)
#     base_acc = accuracy_score(y_test, predicted_labels)
#     print(f"准确率 (Accuracy): {base_acc}")
#
#
# def permutation_importance(model, X_test, y_test, baseline_score, n_repeats=10):
#     importances = []
#     for i in range(X_test.shape[1]):  # 对每个特征进行置换
#         X_test_permuted = X_test.clone()
#         X_test_permuted[:, i] = X_test_permuted[:, i][torch.randperm(X_test_permuted.size(0))]  # 置换第i列特征
#
#         with torch.no_grad():
#             permuted_predictions = model(X_test_permuted).squeeze()
#             permuted_predictions = (permuted_predictions > 0.5).float()
#             permuted_score = accuracy_score(y_test, permuted_predictions.numpy())
#
#         # 计算性能下降量
#         importance = baseline_score - permuted_score
#         importances.append(importance)
#
#     return np.array(importances)
#
#
# # 计算特征重要性
# importances = permutation_importance(model, X_test_tensor, y_test_tensor, base_acc, n_repeats=10)
# print(importances)
#
# # 7. 输出并显示特征重要性
# for i, imp in enumerate(importances):
#     # print(f"Feature {i}: Importance = {imp:.4f}")
#     num = round(imp, 4)
#     if num >= 0.01 :
#         print(num)
#         print(feature_list[1][i])


import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from feature_select import feature_select
from model import LinearLayer_Binary
from train_test import feature_similarity_calculate
from utils import gen_trte_adj_mat
from model import GraphAttentionLayer, LinearLayer_Binary, LinearLayer, init_optim
import torch.nn.functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'

omic1, omic2, labels, feature_list = feature_select('ROSMAP')
X_train, X_test, y_train, y_test = train_test_split(omic1, labels, test_size=0.2, random_state=42)

# 将数据转换为 torch 张量
X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
labels_tr_tensor = torch.LongTensor(y_train).to(device)

omic1_tr = feature_similarity_calculate(X_train_tensor)
omic1_te = feature_similarity_calculate(X_test_tensor)

omic1_concat_data = torch.cat((omic1_tr, omic1_te), 0)
y_tr = y_train.astype(int)
y_val = y_test.astype(int)
num_tr = omic1_tr.shape[0]
num_te = omic1_te.shape[0]
idx_dict = {}
idx_dict["tr"] = list(range(num_tr))
idx_dict["te"] = list(range(num_tr, (num_tr + num_te)))
lr_c = 1e-3
reg = 0.01

omic1_train_list = omic1_concat_data[idx_dict["tr"]]
omic1_all_list = torch.cat((omic1_concat_data[idx_dict["tr"]], omic1_concat_data[idx_dict["te"]]), 0)
adj_tr_omic1, adj_te_omic1 = gen_trte_adj_mat(omic1_train_list, omic1_all_list, idx_dict, 2)
print(adj_tr_omic1.shape)
print(adj_te_omic1.shape)

print(omic1_tr.shape)
model_dict = {}
model_dict["GAT1"] = GraphAttentionLayer(omic1_tr.shape[1], 128, 0.2, 0.6, True)
model_dict["C"] = LinearLayer_Binary(128, 1)
optim_dict = torch.optim.Adam(list(model_dict['GAT1'].parameters()) + list(model_dict["C"].parameters()), lr=lr_c, weight_decay=reg)

for m in model_dict:
    if torch.cuda.is_available():
        model_dict[m].to(device)


print("Classifier is training!!!")
for epoch in range(1000):
    criterion = torch.nn.BCELoss(reduction='none')
    for m in model_dict:
        model_dict[m].train()
    labels = labels_tr_tensor.float().unsqueeze(1)
    optim_dict.zero_grad()
    latent_feature = model_dict["GAT1"](omic1_tr, adj_tr_omic1)
    ci = model_dict["C"](latent_feature)
    loss = torch.mean(criterion(ci, labels))
    loss.backward()
    optim_dict.step()

for m in model_dict:
    model_dict[m].eval()

with torch.no_grad():
    latent_feature1 = model_dict["GAT1"](omic1_all_list, adj_te_omic1)
    ci = model_dict["C"](latent_feature1).cpu().detach().numpy()
    ci = ci[idx_dict["te"], :]
    preds = ci.squeeze(1)
    predicted_labels = (preds > 0.5).astype(int)
    acc = accuracy_score(y_val, predicted_labels)
    print(f"准确率 (Accuracy): {acc}")
    auc = roc_auc_score(y_val, ci)
    print(f'AUC: {auc:.4f}')


def permutation_importance(model_dict, omic1_all_list, adj_te_omic1, y_val, baseline_score, idx_dict):
    importances = []
    for i in range(omic1_all_list.shape[1]):  # 对每个特征进行置换
        X_test_permuted = omic1_all_list.clone()
        X_test_permuted[:, i] = X_test_permuted[:, i][torch.randperm(X_test_permuted.size(0))]  # 置换第i列特征

        with (torch.no_grad()):
            permuted_predictions = model_dict["GAT1"](X_test_permuted, adj_te_omic1)
            permuted_predictions = model_dict["C"](permuted_predictions).cpu().detach().numpy()
            permuted_predictions = permuted_predictions[idx_dict["te"], :]
            preds = permuted_predictions.squeeze(1)
            predicted_labels = (preds > 0.5).astype(int)
            acc = accuracy_score(y_val, predicted_labels)

        # 计算性能下降量
        importance = baseline_score - acc
        importances.append(importance)

    return np.array(importances)


# 计算特征重要性
importances = permutation_importance(model_dict, omic1_all_list, adj_te_omic1, y_val, acc, idx_dict)
print(importances)
#
# 7. 输出并显示特征重要性
for i, imp in enumerate(importances):
    # print(f"Feature {i}: Importance = {imp:.4f}")
    num = round(imp, 4)
    if num >= 0.01 :
        # print(num)
        print(feature_list[0][i])



