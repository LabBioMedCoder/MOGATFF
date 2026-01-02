import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
import numpy as np


def feature_select(data_folder):
    if data_folder == "ROSMAP":
        snp_data = pd.read_csv(data_folder + "/SNP_data.csv").set_index("Unnamed: 0").T
        snp_sample = snp_data.columns.to_list()
        gene_data = pd.read_csv(data_folder + "/gene_data.csv").set_index('Unnamed: 0').T
        gene_sample = gene_data.columns.to_list()
        phen_data = pd.read_csv(data_folder + "/pheno_data.csv")[["individualID", "braaksc_label","ceradsc_label", "cogdx_label"]].set_index("individualID")
        phen_sample = phen_data.index.to_list()
        # print(phen_sample)

        common_samples = list(set(gene_sample).intersection(set(snp_sample)))
        common_samples = list(set(common_samples).intersection(set(phen_sample)))

        gex = gene_data[common_samples]
        snps = snp_data[common_samples]
        phen = phen_data.loc[common_samples]
        # print("sample_num:",gex.shape[1])
        # print(phen)

        eqtl = pd.read_csv(data_folder + "/eQTL.csv")
        eqtl = eqtl[['source', 'target']]
        eqtl.columns = ['source', 'target']
        # print('intermediate file:2', eqtl.shape)

        # Read GRN data
        grn = pd.read_csv(data_folder + "/GRN_file.csv").assign(weight=1)
        grn = grn[['Transcription_Factor', 'Target_Gene']]
        grn.columns = ['source', 'target']
        # print('intermediate file:1', grn.shape)

        snp_eQTL_list = []
        snp_eQTL_list.extend(eqtl["source"].values.tolist())
        snp_eQTL = set(snp_eQTL_list)
        snp_name = set(snps.index.values.tolist())
        common_snp = list(snp_name.intersection(snp_eQTL))
        snp = snps.loc[common_snp]

        gene_grn_list = []
        gene_grn_list.extend(grn['source'].values.tolist())
        gene_grn_list.extend(grn['target'].values.tolist())
        gene_grn = set(gene_grn_list)

        gex_name = set(gex.index.values.tolist())
        common_gene = list(gex_name.intersection(gene_grn))
        gex = gex.loc[common_gene]

        gex = variance_filter(gex)
        # print(gex)
        snp = variance_filter(snp)
        # print(snp)

        # Modify the label as appropriate in ["braaksc_label","ceradsc_label","cogdx_label"]
        phen_type = "ceradsc_label"
        labels = phen[phen_type]
        # print(labels)
        return preprocess_ANOVA(gex, snp, labels)


def variance_filter(data):
        data = data.T
        variances = data.var()
        high_variance_features = variances[variances > 0.1].index
        filtered_df = data[high_variance_features]
        # print(filtered_df.shape)
        return filtered_df


def preprocess_ANOVA(gene_feature = None, snp_feature= None, labels =None):
        feature_list = []
        labels = labels.to_numpy()
        # 1. calculate ANOVA F-value
        SNP_F_values, SNP_p_values = f_classif(snp_feature, labels)
        gene_F_values, gene_p_values = f_classif(gene_feature, labels)

        # 2. select feature
        SNP_selected_features = snp_feature.loc[:, SNP_p_values < 0.05]
        SNP_feature_list = SNP_selected_features.columns.tolist()
        feature_list.append(SNP_feature_list)

        gene_selected_features = gene_feature.loc[:, gene_p_values < 0.005]
        gene_feature_list = gene_selected_features.columns.tolist()
        feature_list.append(gene_feature_list)
        # print(f"Selected gene_features shape: {gene_selected_features.shape}")

        scaler1 = MinMaxScaler()
        SNP_normalized_features = scaler1.fit_transform(SNP_selected_features)
        scaler2 = MinMaxScaler()
        gene_normalized_features = scaler2.fit_transform(gene_selected_features)
        return SNP_normalized_features, gene_normalized_features, labels, feature_list

# braak Selected SNP_features shape: (432, 467), Selected gene_features shape: (432, 654)
# cogdx Selected SNP_features shape: (432, 464), Selected gene_features shape: (432, 1105)
# cerad Selected SNP_features shape: (432, 452), Selected gene_features shape: (432, 484)












