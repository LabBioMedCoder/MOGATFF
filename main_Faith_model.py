from train_test import train_test
from feature_select import feature_select
import pandas as pd

if __name__ == '__main__':
    data_folder = 'ROSMAP'

    if data_folder == 'ROSMAP':
        omic1, omic2, labels, _ = feature_select(data_folder)
        num_epoch = 1000
        adj_parameter = 6
        omic1 = pd.DataFrame(omic1)
        omic2 = pd.DataFrame(omic2)
        labels = pd.Series(labels)
        print(omic1)
        print(omic2)
        print(labels)

    if data_folder == 'BRCA':
        omic1 = pd.read_csv('BRCA/1_tr.csv', header=None)
        omic2 = pd.read_csv('BRCA/2_tr.csv', header=None)
        labels = pd.read_csv('BRCA/labels_tr.csv', header=None)[0]
        num_epoch = 2000
        adj_parameter = 1

    train_test(omic1, omic2, labels, num_epoch, adj_parameter)



