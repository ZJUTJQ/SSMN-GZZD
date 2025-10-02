import os

import numpy as np
import pandas as pd
import scipy



def get_filename(file_dir):
    """

    :param file_dir:
    """
    file_name = os.listdir(file_dir)
    if len(file_name) != 1:
        print('!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
        print('There are {} files in [{}]'.format(len(file_name), file_dir))
        print(file_name)
        new_file = None
        exit()
    else:
        new_file = os.path.join(file_dir, file_name[-1])
    return new_file


def add_csv(file_dir):
    """

    :param file_dir:
    """
    split_file = os.path.split(file_dir)
    outputFile = os.path.join(split_file[0], split_file[1][:-4] + '.csv')
    return outputFile

def mat2csv_cw(file_dir, name='DE_time'):  # for CW data
    """

    :param file_dir:
    :param name:
    """
    mat_file = scipy.io.loadmat(file_dir)
    name_list = list(mat_file.keys())
    print(name_list)
    outputFile = add_csv(file_dir)
    name_new = []
    for n in name_list:
        if name in n:
            name_new.append(n)
    if len(name_new) > 1:
        print("More than 1 file named {}:\n {}".format(name, name_new))
        exit()
    else:
        print(name_new)
    data = mat_file[mat_file[0]]
    index = 0
    data = pd.DataFrame(data)[index]
    data.to_csv(outputFile, header=0, index=False)
    print('oooooooooooooooooooooooooooooooooooooo')
    print('Transform the file to csv format at: \n', outputFile)


def get_data_csv(file_dir, num=1e5, header=-1, shift_step=200):
    """

    :param shift_step:
    :param num:
    :param header:
    :param file_dir:
    """
    data = pd.read_csv(file_dir, header=header).values.reshape(-1)  # DataFrame ==> array
    while data.shape[0] < num:
        # print("Need: {}, Got from a file [{}]: {}".format(num, file_dir, data.shape[0]))
        # print('We implement the operation with Shift_step: {}\n'.format(shift_step))
        header = header + shift_step
        data_ = pd.read_csv(file_dir, header=header).values.reshape(-1)
        data = np.concatenate((data, data_), axis=0)
    data = data[:num]
    # data = np.transpose(data, axes=[1, 0]).reshape(-1)
    return data

def get_data_txt(file_dir, num, start_row=80000, end_row=180000, sep=','):
    nrows_to_read = end_row - start_row
    data = pd.read_csv(
        file_dir,
        sep=sep,
        usecols=[1],
        header=None,  
        skiprows=start_row,
        nrows=nrows_to_read
    ).values.reshape(-1)
    return data[:num]

def mat_to_csv_with_DE_time(mat_file_path):
    try:
        mat_data = scipy.io.loadmat(mat_file_path)
        keys = [key for key in mat_data.keys() if not key.startswith('__')]
        de_time_data = {}
        for key in keys:
            if 'DE_time' in key:
                de_time_data[key] = mat_data[key].flatten()
        if not de_time_data:
            print("未找到包含 'DE_time' 的列！")
            return False
        df = pd.DataFrame(de_time_data)
        outputFile = add_csv(mat_file_path)
        df.to_csv(outputFile, index=False,header = False)
        print(f"成功转换并保存到 {outputFile}")
        return True
    except Exception as e:
        print(f"转换失败: {e}")
        return False

if __name__ == "__main__":
    # for CW data
    file_ = r'F:\\javacode\\SSMN-main'
    dataSource = ['CWRU']
    dataSourceCondition = ['Normal Baseline Data',
                           '12k Drive End Bearing Fault Data',
                           '12k Fan End Bearing Fault Data',
                           '48k Drive End Bearing Fault Data']
    HP = [0,1,2,3]
    Normal = ['97.mat','98.mat','99.mat','100.mat']
    faultInterRace007 = ['105.mat','106.mat','107.mat','108.mat']
    faultBall007 = ['118.mat','119.mat','120.mat','121.mat']
    faultOuterRace007 = ['130.mat','131.mat','132.mat','133.mat']
    faultInterRace014 = ['169.mat','170.mat','171.mat','172.mat']
    faultBall014 = ['185.mat','186.mat','187.mat','188.mat']
    faultOuterRace014 = ['197.mat','198.mat','199.mat','200.mat']
    faultInterRace021 = ['209.mat','210.mat','211.mat','212.mat']
    faultBall021 = ['222.mat','223.mat','224.mat','225.mat']
    faultOuterRace021 = ['234.mat','235.mat','236.mat','237.mat']
    dataSourceConditionFault = ['Normal','faultInterRace007','faultBall007','faultOuterRace007',
                                'faultInterRace014','faultBall014','faultOuterRace014','faultInterRace021',
                                'faultBall021','faultOuterRace021']
    for i in range(len(dataSourceConditionFault)):
        for j in range(len(HP)):
            FILEName = os.path.join(file_,dataSource[0],dataSourceCondition[1],globals()[dataSourceConditionFault[i]][j])
            mat_to_csv_with_DE_time(FILEName)

