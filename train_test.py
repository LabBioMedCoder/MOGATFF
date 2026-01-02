import torch
import torch.nn.functional as F
import numpy as np
import random
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from utils import gen_trte_adj_mat, one_hot_tensor
from model import GraphAttentionLayer, LinearLayer_Binary, LinearLayer, init_optim
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def chebyshev_distance(A, B):
    # 计算切比雪夫距离
    return torch.max(torch.abs(A - B))


def feature_similarity_calculate(data_tr):

    method = 'neiji'

    if method == 'neiji':
        Q = data_tr.transpose(0, 1)  # (N, D)
        K = data_tr.transpose(0, 1)  # (N, D)
        V = data_tr.transpose(0, 1)  # (N, D)

        # 计算注意力权重 (D, D)
        attention_scores = torch.matmul(Q, K.transpose(0, 1)) / (data_tr.shape[1] ** 0.5)
        attention_weights = F.softmax(attention_scores, dim=-1)

        # 计算加权值
        attention_output = torch.matmul(attention_weights, V)  # (D, N)
        attention_output = attention_output.transpose(0, 1)
        # snp_tr =  attention_output
        snp_tr = data_tr + attention_output
        return snp_tr

    if method == 'pierxun':
        Q = data_tr.transpose(0, 1)  # (N, D)
        K = data_tr.transpose(0, 1)  # (N, D)
        V = data_tr.transpose(0, 1)  # (N, D)

        # 计算Q和K的均值和标准差
        Q_mean = torch.mean(Q, dim=1, keepdim=True)  # (N, 1)
        K_mean = torch.mean(K, dim=1, keepdim=True)  # (N, 1)

        Q_std = torch.std(Q, dim=1, keepdim=True)  # (N, 1)
        K_std = torch.std(K, dim=1, keepdim=True)  # (N, 1)

        # 标准化Q和K
        Q_normalized = (Q - Q_mean) / (Q_std + 1e-8)  # 防止除0错误
        K_normalized = (K - K_mean) / (K_std + 1e-8)  # 防止除0错误

        # 计算Q和K之间的皮尔逊相关系数
        pearson_similarity = torch.matmul(Q_normalized, K_normalized.transpose(0, 1))  # (N, N)

        # 使用Softmax计算注意力权重
        attention_weights = F.softmax(pearson_similarity, dim=-1)

        # 计算加权值
        attention_output = torch.matmul(attention_weights, V)  # (D, N)
        attention_output = attention_output.transpose(0, 1)

        # 返回加权后的结果
        snp_tr = data_tr + attention_output
        return snp_tr

    if method == 'cosine':
        Q = data_tr.transpose(0, 1)  # (N, D)
        K = data_tr.transpose(0, 1)  # (N, D)
        V = data_tr.transpose(0, 1)  # (N, D)

        # 计算注意力权重 (D, D)
        # attention_scores = torch.matmul(Q, K.transpose(0, 1)) / (data_tr.shape[1] ** 0.5)
        # attention_weights = F.softmax(attention_scores, dim=-1)

        # 计算Q和K的L2范数
        Q_norm = torch.norm(Q, p=2, dim=1, keepdim=True)  # (N, 1)
        K_norm = torch.norm(K, p=2, dim=1, keepdim=True)  # (N, 1)
        #
        # # 计算Q和K之间的余弦相似度
        cosine_similarity = torch.matmul(Q, K.transpose(0, 1)) / (Q_norm * K_norm.transpose(0, 1))

        # 使用Softmax计算注意力权重
        attention_weights = F.softmax(cosine_similarity, dim=-1)

        # 计算加权值
        attention_output = torch.matmul(attention_weights, V)  # (D, N)
        attention_output = attention_output.transpose(0, 1)
        # snp_tr =  attention_output
        snp_tr = data_tr + attention_output
        return snp_tr

    if method == 'qiebixuefu':
        Q = data_tr.transpose(0, 1)  # (N, D)
        K = data_tr.transpose(0, 1)  # (N, D)
        V = data_tr.transpose(0, 1)  # (N, D)

        N = Q.shape[0]  # 需要计算的向量数量
        distance_matrix = torch.zeros((N, N))  # 初始化距离矩阵

        # 计算每一对Q和K之间的切比雪夫距离
        for i in range(N):
            for j in range(N):
                distance_matrix[i, j] = chebyshev_distance(Q[i], K[j])

        # 将切比雪夫距离转换为注意力权重（距离越小，相似度越大）
        attention_weights = torch.exp(-distance_matrix)  # 取指数的负值，使得距离小的得到更高的权重
        attention_weights = F.softmax(attention_weights, dim=-1)  # 对每一行应用Softmax

        attention_weights = attention_weights.to(device)

        # 计算加权值
        attention_output = torch.matmul(attention_weights, V)  # (D, N)
        attention_output = attention_output.transpose(0, 1)

        # 返回加权后的结果
        snp_tr = data_tr + attention_output
        return snp_tr


# train_epoch_binary(optim_dict, model_dict, omic1_tr, omic2_tr, labels_tr_tensor, adj_tr_omic1, adj_tr_omic2)
def train_epoch_binary(optim_dict, model_dict, omic1_tr, omic2_tr, labels_tr_tensor, adj_tr_omic1, adj_tr_omic2):
    for m in model_dict:
        model_dict[m].train()

    criterion = torch.nn.BCELoss(reduction='none')
    labels = labels_tr_tensor.float().unsqueeze(1)

    optim_dict["C"].zero_grad()
    omic1_tr = model_dict["GAT1"](omic1_tr, adj_tr_omic1)
    omic2_tr = model_dict["GAT2"](omic2_tr, adj_tr_omic2)
    result = torch.cat((omic1_tr,omic2_tr), dim=1)

    ci = model_dict["C"](result)
    loss = torch.mean(criterion(ci, labels))

    loss.backward()
    optim_dict["C"].step()


def train_epoch(optim_dict, model_dict, omic1_tr, omic2_tr, labels_tr, adj_tr_omic1, adj_tr_omic2):
    for m in model_dict:
        model_dict[m].train()

    criterion = torch.nn.CrossEntropyLoss(reduction='none')

    optim_dict["C"].zero_grad()
    omic1_tr = model_dict["GAT1"](omic1_tr, adj_tr_omic1)
    omic2_tr = model_dict["GAT2"](omic2_tr, adj_tr_omic2)
    result = torch.cat((omic1_tr, omic2_tr), dim=1)
    ci = model_dict["C"](result)
    c_loss = torch.mean(criterion(ci, labels_tr))
    c_loss.backward()
    optim_dict["C"].step()


def train_test(omic1, omic2, label, num_epoch, adj_parameter):

    test_inverval = 50
    omic1 = torch.tensor(omic1.values, dtype=torch.float, device=device)
    omic2 = torch.tensor(omic2.values, dtype=torch.float, device=device)

    rnd_seed = random.randint(1, 9999999)
    kfl = KFold(n_splits=5, shuffle=True, random_state=rnd_seed)
    num_class = len(set(label))
    if num_class == 2:
        acc_list, auc_list, precision_list, recall_list, f1_list = [], [], [], [], []
    else:
        acc_list, f1_macro_list, f1_weighted_list = [], [], []

    print('Begin training model...')
    cntr = 1
    # split train and test data
    y_val_list = []
    y_predict_list = []
    for idx_train, idx_test in kfl.split(label):
        print("********** Fold %d **********" % (cntr))
        omic1_tr, omic1_te = omic1[idx_train, :], omic1[idx_test, :]
        omic2_tr, omic2_te = omic2[idx_train, :], omic2[idx_test, :]
        y_tr, y_val = label[idx_train], label[idx_test]
        labels_tr_tensor = torch.LongTensor(y_tr.values).to(device)
        lr_c = 1e-3
        reg = 0.01

        omic1_tr = feature_similarity_calculate(omic1_tr)
        omic1_te = feature_similarity_calculate(omic1_te)
        omic2_tr = feature_similarity_calculate(omic2_tr)
        omic2_te = feature_similarity_calculate(omic2_te)

        omic1_concat_data = torch.cat((omic1_tr, omic1_te), 0)
        omic2_concat_data = torch.cat((omic2_tr, omic2_te), 0)

        y_tr = y_tr.astype(int)
        y_val = y_val.astype(int)
        num_tr = omic1_tr.shape[0]
        num_te = omic1_te.shape[0]
        idx_dict = {}
        idx_dict["tr"] = list(range(num_tr))
        idx_dict["te"] = list(range(num_tr, (num_tr + num_te)))

        omic1_train_list = omic1_concat_data[idx_dict["tr"]]
        omic1_all_list = torch.cat((omic1_concat_data[idx_dict["tr"]], omic1_concat_data[idx_dict["te"]]), 0)
        omic2_train_list = omic2_concat_data[idx_dict["tr"]]
        omic2_all_list = torch.cat((omic2_concat_data[idx_dict["tr"]], omic2_concat_data[idx_dict["te"]]), 0)

        labels = np.concatenate((y_tr, y_val))
        adj_tr_omic1, adj_te_omic1 = gen_trte_adj_mat(omic1_train_list, omic1_all_list, idx_dict, adj_parameter)
        adj_tr_omic2, adj_te_omic2 = gen_trte_adj_mat(omic2_train_list, omic2_all_list, idx_dict, adj_parameter)

        model_dict = {}
        model_dict["GAT1"] = GraphAttentionLayer(omic1_tr.shape[1], 128, 0.2, 0.6, True)
        model_dict["GAT2"] = GraphAttentionLayer(omic2_tr.shape[1], 128, 0.2, 0.6, True)

        if num_class == 2:
            model_dict["C"] = LinearLayer_Binary(256, 1)
            optim_dict = init_optim(model_dict, lr_c, reg)

            for m in model_dict:
                if torch.cuda.is_available():
                    model_dict[m].to(device)

            for epoch in range(num_epoch + 1):
                train_epoch_binary(optim_dict, model_dict, omic1_tr, omic2_tr, labels_tr_tensor, adj_tr_omic1, adj_tr_omic2)

                if epoch % test_inverval == 0:
                    for m in model_dict:
                        model_dict[m].eval()
                    threshold = 0.5

                    latent_feature1 = model_dict["GAT1"](omic1_all_list, adj_te_omic1)
                    latent_feature2 = model_dict["GAT2"](omic2_all_list, adj_te_omic2)
                    omics_latent = torch.cat((latent_feature1, latent_feature2), dim=1)

                    ci = model_dict["C"](omics_latent).cpu().detach().numpy()
                    ci = ci[idx_dict["te"], :]
                    preds = ci.squeeze(1)
                    predicted_labels = (preds > threshold).astype(int)

                    acc = accuracy_score(y_val.values, predicted_labels)
                    print(f"准确率 (Accuracy): {acc}")
                    auc = roc_auc_score(y_val.values, ci)
                    print(f'AUC: {auc:.4f}')

                    if epoch == num_epoch:
                        acc_list.append(acc)
                        auc_list.append(auc)
                        f1 = f1_score(y_val.values, predicted_labels)
                        f1_list.append(f1)
                        precision = precision_score(y_val.values, predicted_labels)
                        precision_list.append(precision)
                        recall = recall_score(y_val.values, predicted_labels)
                        recall_list.append(recall)
                        y_val_list.extend(y_val.values)
                        y_predict_list.extend(predicted_labels)

            acc_mean = np.mean(acc_list)
            acc_std = np.std(acc_list, ddof=1)
            print(f"准确率 (mean ± std): {acc_mean} ± {acc_std}")
            auc_mean = np.mean(auc_list)
            auc_std = np.std(auc_list, ddof=1)
            print(f"AUC (mean ± std): {auc_mean} ± {auc_std}")
            f1_mean = np.mean(f1_list)
            f1_std = np.std(f1_list, ddof=1)
            print(f"f1 (mean ± std): {f1_mean} ± {f1_std}")
            precision_mean = np.mean(precision_list)
            precision_std = np.std(precision_list, ddof=1)
            print(f"precision (mean ± std): {precision_mean} ± {precision_std}")
            recall_mean = np.mean(recall_list)
            recall_std = np.std(recall_list, ddof=1)
            print(f"recall (mean ± std): {recall_mean} ± {recall_std}")

        else:
            model_dict["C"] = LinearLayer(256, num_class)
            optim_dict = init_optim(model_dict, lr_c, reg)
            # onehot_labels_tr_tensor = one_hot_tensor(labels_tr_tensor, num_class)

            for m in model_dict:
                if torch.cuda.is_available():
                    model_dict[m].to(device)

            for epoch in range(num_epoch + 1):
                train_epoch(optim_dict, model_dict, omic1_tr, omic2_tr, labels_tr_tensor, adj_tr_omic1,
                                       adj_tr_omic2)

                if epoch % test_inverval == 0:
                        for m in model_dict:
                            model_dict[m].eval()

                        latent_feature1 = model_dict["GAT1"](omic1_all_list, adj_te_omic1)
                        latent_feature2 = model_dict["GAT2"](omic2_all_list, adj_te_omic2)
                        omics_latent = torch.cat((latent_feature1, latent_feature2), dim=1)

                        ci = model_dict["C"](omics_latent)
                        ci = ci[idx_dict["te"], :]
                        prob = F.softmax(ci, dim=1).data.cpu().numpy()

                        acc = accuracy_score(y_val.values, prob.argmax(1))


                        print(f"准确率 (Accuracy): {acc}")
                        f1_weighted = f1_score(y_val.values, prob.argmax(1), average="weighted")
                        print(f'F1_weighted: {f1_weighted:.4f}')
                        f1_macro = f1_score(y_val.values, prob.argmax(1), average="macro")
                        print(f'F1_macro: {f1_macro:.4f}')

                        if epoch == num_epoch:
                            y_val_list.extend(y_val.values)
                            y_predict_list.extend(prob.argmax(1))
                            acc_list.append(acc)
                            f1_macro_list.append(f1_macro)
                            f1_weighted_list.append(f1_weighted)


    if num_class == 2:
        cm = confusion_matrix(y_val_list, y_predict_list)
        # 设置类别标签
        class_names = ['Class 0', 'Class 1']

        # 创建图形
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Braak')
        plt.colorbar()

        # 设置坐标轴
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)

        # 添加数值标注
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                         horizontalalignment="center",
                         color="white" if cm[i, j] > thresh else "black")

        # 添加标签
        plt.xlabel('Predicted label')
        plt.ylabel('True label')
        plt.tight_layout()
        plt.show()
    else:
        acc_mean = np.mean(acc_list)
        acc_std = np.std(acc_list, ddof=1)
        print(len(acc_list))
        print(f"准确率 (mean ± std): {acc_mean} ± {acc_std}")
        f1_macro_mean = np.mean(f1_macro_list)
        f1_macro_std = np.std(f1_macro_list, ddof=1)
        print(f"f1_macro (mean ± std): {f1_macro_mean} ± {f1_macro_std}")
        f1_weighted_mean = np.mean(f1_weighted_list)
        f1_weighted_std = np.std(f1_weighted_list, ddof=1)
        print(f"f1_weighted (mean ± std): {f1_weighted_mean} ± {f1_weighted_std}")


        cm = confusion_matrix(y_val_list, y_predict_list)
        # 设置类别标签
        class_names = ['Class 0', 'Class 1 ', 'Class 2']

        # 创建图形
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Braak')
        plt.colorbar()

        # 设置坐标轴
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)

        # 添加数值标注
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                         horizontalalignment="center",
                         color="white" if cm[i, j] > thresh else "black")

        # 添加标签
        plt.xlabel('Predicted label')
        plt.ylabel('True label')
        plt.tight_layout()
        plt.show()
