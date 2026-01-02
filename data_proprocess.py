import pandas as pd
from collections import Counter
import numpy as np

def gene_process():
    gene_file = pd.read_csv('data/ROSMAP/gene_file/ROSMAP_RNAseq_FPKM_gene_plates_1_to_6_normalized.tsv', sep='\t').set_index(
        "gene_id")
    # print(gene_file.head())
    gene_list = gene_file['tracking_id'].values.tolist()
    with open('data/ROSMAP/gene_file/gene_list_ENSG.txt', 'w') as outfile:
        for gene in gene_list:
            outfile.write(gene + '\n')

    #   After mapping ID using biomart
    with open('data/ROSMAP/gene_file/gene_list_name.txt', 'r') as file:
        content = file.read()
    gene_mapping_list = content.split('\n')

    gene_name, gene_id = [], []
    for element in gene_mapping_list:
        gene_inf = element.split()
        if len(gene_inf) == 3:
            gene_name.append(gene_inf[0])
            gene_id.append(gene_inf[2])

    column_names = ["gene_name", "gene_id"]
    gene_mapping_final = pd.DataFrame(list(zip(gene_name, gene_id)), columns=column_names, index=gene_id)

    filtered_indices = gene_file.index.isin(gene_id)
    gene_file = gene_file[filtered_indices]

    gene_list_final_v1 = gene_file.index.values.tolist()
    filtered_indices = gene_mapping_final["gene_id"].isin(gene_list_final_v1)

    gene_mapping = gene_mapping_final[filtered_indices]

    gene_mapping = gene_mapping.sort_index()
    gene_file = gene_file.sort_index()

    gene_name = gene_mapping.gene_name.values.tolist()
    gene_file.index = gene_name
    df_dropped = gene_file.drop(columns=['tracking_id'])

    columns = df_dropped.columns.tolist()
    column = []
    for element in columns:
        second_underscore_index = element.rfind('_')
        result = element[:second_underscore_index]
        column.append(result)

    counter = Counter(column)
    duplicates = [item for item, count in counter.items() if count > 1]

    flag = 0
    for i in range(len(column)):
        if column[i] in duplicates and flag == 0:
            column[i] = "repeat"
            flag = 1
    df_dropped.columns = column
    df_dropped = df_dropped.drop(columns=['repeat'])
    df_dropped = df_dropped.T
    df_dropped = df_dropped.sort_index()

    sample_mapping = pd.read_csv("data/ROSMAP/gene_file/ROSMAP_biospecimen_metadata.csv")[["individualID", "specimenID"]]
    sample_mapping = (sample_mapping[sample_mapping["specimenID"].isin(column)].drop_duplicates().set_index("specimenID"))
    sample_mapping = sample_mapping.sort_index()

    new_index = sample_mapping["individualID"].values.tolist()
    df_dropped.index = new_index

    df_dropped.to_csv('data/gene_expression.csv', index=True)

def SNP_process():
        # match clinical sample and SNP_dosage
        # read SNP_data
        for no in range(1, 23):
            j = no
            SNP = pd.read_csv(
                '/data5/groups/bixh/ROSMAP/genomic_variants(SNP)/Imputed/AMP-AD_ROSMAP_Rush-Broad_AffymetrixGenechip6_Imputed_chr' + str(
                    j) + '.dosage.gz')
            row_one = SNP.columns.values.tolist()[0].split(maxsplit=1)

            value_list = SNP.values.tolist()
            processed_list = [s[0].split(maxsplit=1) for s in value_list]
            # print(data)

            # filter significant SNP based on eQTL
            significant_SNP = pd.read_csv("./original_data/significant_SNP/chr" + str(j) + ".csv")
            rs_list = significant_SNP["rs_id_dbSNP151_GRCh38p7"].values.tolist()
            Chr_list = significant_SNP["variant_id"].values.tolist()
            new_list = [item.split("_")[0] + ":" + item.split("_")[1] for item in Chr_list]
            rs_list.extend(new_list)
            if row_one[0] in rs_list:
                processed_list.append(row_one)

            data = pd.DataFrame(processed_list, columns=['SNP', 'information']).set_index("SNP", drop=False)
            filtered_df = data.loc[data.index.isin(rs_list),].reset_index(drop=True)

        common_sample = pd.read_csv("./input_data/pheno_data.csv")["new_id"].values.tolist()
        final_columns = pd.read_csv("./input_data/pheno_data.csv")["individualID"].values.tolist()
        # 432
        gwas_id = pd.read_csv("./data/ROSMAP/SNP_file/AMP-AD_ROSMAP_Rush-Broad_AffymetrixGenechip6_Imputed.csv")["gwas_id"].values.tolist()

        exist = []
        num = 0
        for sample in gwas_id:
            if sample in common_sample:
                exist.append(True)
                num += 1
            else:
                exist.append(False)
        print(len(exist))

        columns_name = []
        columns_name.append("SNP")
        for i in range(len(exist)):
            if exist[i]:
                columns_name.append(gwas_id[i])
        print(columns_name)
        print(len(columns_name))
        # 433中432个样本

        # merged_df = pd.DataFrame()
        # for i in range(1,23):
        #     SNP_data = pd.read_csv("./data/ROSMAP/SNP_file/chr"+str(i)+"_filter_snp.csv")
        #     SNP_id = SNP_data["SNP"].values.tolist()
        #
        #     SNP_convert = pd.read_csv("./data/eQTL/significant_SNP/chr"+str(i)+".csv")
        #     id = SNP_convert["variant_id"].values.tolist()
        #     new_list = [item.split("_")[0] + ":" + item.split("_")[1] for item in id]
        #     SNP_convert.index = new_list
        #     # chr1: 1027450 rs139739296 chr1_1027450_T_G_b38
        #
        #     for j in range(len(SNP_id)):
        #         if SNP_id[j].startswith('c'):
        #             value = SNP_convert.loc[SNP_id[j], 'rs_id_dbSNP151_GRCh38p7']
        #             print(value)
        #             SNP_id[j] = value
        #     SNP_data["SNP"] = SNP_id
        #     merged_df = pd.concat([SNP_data, merged_df], ignore_index=True)
        #
        # merged_df.to_csv("./data/SNP_temp.csv")

        element = []
        SNP_data = pd.read_csv("./data/SNP_temp.csv").set_index("Unnamed: 0").values.tolist()
        for data in SNP_data:
            info = list()
            info.append(data[0])
            info.extend(float(x) for x in data[1].split()[2:])
            if len(info) == 1709:
                element.append(info)
        df = pd.DataFrame(element)
        exist.insert(0,True)

        df = df.loc[:, exist]
        df.columns = columns_name
        df.set_index("SNP", inplace=True)

        df =df[common_sample]
        df.columns = final_columns
        df = df.T


        df.to_csv("./input_data/SNP_data.csv",index=True)

            # chromosome_second = pd.read_csv("original_data/snp_data/chr2_filter_snp.csv")
        # merged_df = pd.concat([chromosome_first, chromosome_second], ignore_index=True)
        # for no in range(3, 23):
        #     chromosome = pd.read_csv("original_data/snp_data/chr" + str(no) + "_filter_snp.csv")
        #     merged_df = pd.concat([merged_df, chromosome], ignore_index=True)

        # element = []
        # for data in SNP_data:
        #     info = list()
        #     info.append(data[0])
        #     info.extend(float(x) for x in data[1].split()[2:])
        #     if len(info) == 1709:
        #         element.append(info)
        # df = pd.DataFrame(element)
        #
        # df = df.loc[:, exist_final]
        # df.columns = columns_name
        #
        # SNP_list = pd.read_csv("./original_data/significant_SNP/chr" + str(j) + ".csv")[["rs_id_dbSNP151_GRCh38p7", "variant_id"]].values.tolist()
        # for i in range(len(SNP_list)):
        #     SNP_list[i][1] = SNP_list[i][1].split("_")[0] + ":" + SNP_list[i][1].split("_")[1]
        # series = df["SNP"].values.tolist()
        # for i in range(len(series)):
        #     if series[i].startswith("c"):
        #         for sublist in SNP_list:
        #             if series[i] == sublist[1]:
        #                 series[i] = sublist[0]
        #                 break
        # df['SNP'] = series
        # df.to_csv('./original_data/snp_data/chr' + str(j) + '_filter_snp.csv', index=False)
        #
        # chromosome_first = pd.read_csv("original_data/snp_data/chr1_filter_snp.csv")
        # chromosome_second = pd.read_csv("original_data/snp_data/chr2_filter_snp.csv")
        # merged_df = pd.concat([chromosome_first, chromosome_second], ignore_index=True)
        # for no in range(3, 23):
        #     chromosome = pd.read_csv("original_data/snp_data/chr" + str(no) + "_filter_snp.csv")
        #     merged_df = pd.concat([merged_df, chromosome], ignore_index=True)
        #
        # merged_df.to_csv("data_processed/SNP_file.csv", index=False)

            # exist = pd.read_csv("data_processed/eixst_snp.csv")["exist"]
            # columns_name = ["SNP"]
            # all_snp = pd.read_csv("data_processed/eixst_snp.csv")["gwas_id"].values.tolist()
            # for i in range(len(exist)):
            #     if exist[i]:
            #         columns_name.append(all_snp[i])
            #
            # exist_final = pd.Series([True])
            # exist_final = exist_final.append(exist, ignore_index=True)
            #
            # SNP_data = filtered_df.values.tolist()
            # element = []
            # for data in SNP_data:
            #     info = list()
            #     info.append(data[0])
            #     info.extend(float(x) for x in data[1].split()[2:])
            #     if len(info) == 1709:
            #         element.append(info)
            # df = pd.DataFrame(element)
            #
            # df = df.loc[:, exist_final]
            # df.columns = columns_name
            #
            # SNP_list = pd.read_csv("./original_data/significant_SNP/chr" + str(j) + ".csv")[
            #     ["rs_id_dbSNP151_GRCh38p7", "variant_id"]].values.tolist()
            # for i in range(len(SNP_list)):
            #     SNP_list[i][1] = SNP_list[i][1].split("_")[0] + ":" + SNP_list[i][1].split("_")[1]
            # series = df["SNP"].values.tolist()
            # for i in range(len(series)):
            #     if series[i].startswith("c"):
            #         for sublist in SNP_list:
            #             if series[i] == sublist[1]:
            #                 series[i] = sublist[0]
            #                 break
            # df['SNP'] = series
            # df.to_csv('./original_data/snp_data/chr' + str(j) + '_filter_snp.csv', index=False)
            #
            # chromosome_first = pd.read_csv("original_data/snp_data/chr1_filter_snp.csv")
            # chromosome_second = pd.read_csv("original_data/snp_data/chr2_filter_snp.csv")
            # merged_df = pd.concat([chromosome_first, chromosome_second], ignore_index=True)
            # for no in range(3, 23):
            #     chromosome = pd.read_csv("original_data/snp_data/chr" + str(no) + "_filter_snp.csv")
            #     merged_df = pd.concat([merged_df, chromosome], ignore_index=True)
            #
            # merged_df.to_csv("data_processed/SNP_file.csv", index=False)


def GRN_process():
    GRN1 = pd.read_csv("data/GRN/INT-10_Reference_Network_GRN_1.csv")[["Transcription_Factor","Target_Gene"]].drop_duplicates()
    GRN2 = pd.read_csv("data/GRN/INT-13_Reference_Network_GRN_2.csv")[["Transcription_Factor","Target_Gene"]].drop_duplicates()
    result = pd.concat([GRN1, GRN2], ignore_index=True).drop_duplicates().assign(weight=1)
    result.to_csv("data/GRN_file.csv", index=False)

def eQTL_process():
    eQTL = pd.read_csv("data/eQTL/Brain_Frontal_Cortex_BA9.v8.egenes.txt")[["rs_id_dbSNP151_GRCh38p7","gene_name"]].drop_duplicates()
    eQTL.to_csv("input_data/eQTL_file.csv", index=False)

def match_data():
    gene_data = pd.read_csv("data/gene_expression.csv")
    sample2 = set(gene_data["Unnamed: 0"].values.tolist())
    gene_data.set_index("Unnamed: 0", inplace=True)

    SNP_sample = pd.read_csv("data/ROSMAP/SNP_file/AMP-AD_ROSMAP_Rush-Broad_AffymetrixGenechip6_Imputed.csv")[
        "gwas_id"].values.tolist()
    clinical_data = pd.read_csv("data/ROSMAP/ROSMAP_clinical.csv")[
        ["Study", "projid", "individualID", "braaksc", "ceradsc", "cogdx"]]
    clinical_sample = pd.read_csv("data/ROSMAP/ROSMAP_clinical.csv")[["Study", "projid"]].values.tolist()

    new = []
    for element in clinical_sample:
        id = str(element[0]) + str(element[1])
        new.append(id)
    clinical_data["new_id"] = new
    clinical_data.set_index("new_id", inplace=True)

    new = set(new)
    data = set(SNP_sample)
    new_line = new.intersection(data)

    clinical_data = clinical_data.loc[new_line]
    clinical_data.reset_index(inplace=True)
    clinical_data = clinical_data.set_index("individualID")
    common_sample = set(clinical_data.index.values.tolist()).intersection(sample2)
    clinical_data = clinical_data.loc[common_sample]
    gene_data = gene_data.loc[common_sample]
    gene_data.to_csv("input_data/gene_data.csv", index=True)

    phenotype_label = ["braaksc", "ceradsc", "cogdxsc"]
    for element in phenotype_label:
        label_list = []
        if element == "braaksc":
            pheno_list = clinical_data["braaksc"].values.tolist()
            for score in pheno_list:
                if score > 3:
                    label_list.append(1)
                else:
                    label_list.append(0)
            clinical_data["braaksc_label"] = label_list
        elif element == "ceradsc":
            pheno_list = clinical_data["ceradsc"].values.tolist()
            for score in pheno_list:
                if score > 2:
                    label_list.append(0)
                elif score == 2:
                    label_list.append(1)
                else:
                    label_list.append(2)
            clinical_data["ceradsc_label"] = label_list
        else:
            pheno_list = clinical_data["cogdx"].values.tolist()
            for score in pheno_list:
                if score > 3:
                    label_list.append(2)
                elif score < 2:
                    label_list.append(0)
                else:
                    label_list.append(1)
            clinical_data["cogdx_label"] = label_list

        clinical_data.to_csv("input_data/pheno_data.csv", index=True)

















