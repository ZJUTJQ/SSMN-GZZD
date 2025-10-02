import numpy as np
import site
import math
import sys
sys.path.append(str('F:\javacode\SSMN-main\SSMN_rev02'))
# case_data
from Data.Csdata_dir import case_4way_0, case_4way_1, case_4way_2, case_4way_3
from Data.Csdata_dir import case_3way_sa, case_3way_sq
# CWRU data (.csv)
from Data.CWdata_dir import T0, T1, T2, T3
from Data._6003_dir import _3krpm

# from Data.SAdata_dir import SA7_20, SA3_10, SA3_20, SA3_25
from my_utils.mat2csv import get_data_csv,get_data_txt
from my_utils.data_preprocess import  my_normalization3, add_noise

# normalization = my_normalization1  # x/maxabs(), [-1, 1]
normalization = my_normalization3  # x/norm2, L2_normalization


def data_label_shuffle(data, label):
    """
    要求input是二维数组array
    :param data: [num, data_len]
    :param label: [num]
    :return:
    """
    index = [i for i in range(len(data))]
    np.random.shuffle(index)
    data = data[index]
    label = label[index]
    return data, label


def sample_shuffle(data):
    """
    required: data.shape [Nc, num, data_len...]
    :param data: [[Nc, num, data_len...]]
    """
    np.random.seed(0)  # freeze the seed
    for k in range(data.shape[0]):
        np.random.shuffle(data[k])
    return data

def Cs_data_get(file_dir, num):
    """

    :param file_dir:
    :param num:
    :return: [examples*data_len, ] 即 (num, )
    """
    mat = []
    line_start = 0  # case_data从txt文件第0行取数据即可
    line_end = line_start + num
    with open(file_dir) as file:  # 默认是r-read
        for line in file.readlines()[line_start:line_end]:
            line_cur = line.strip('\n')
            line_float = float(line_cur)  # 使用float函数直接把字符类data转化成为float
            mat.append(line_float)
    mat = np.array(mat)
    return mat


class data_generate:
    def __init__(self):
        # IsSQ=False: CASE, CWRU_data
        self.case_train_dir = case_4way_0
        self._6003_dir = _3krpm
        self.case_test_dir = case_4way_1
        self.case4 = [case_4way_0, case_4way_1, case_4way_2, case_4way_3]  # NC, IF, OF, RoF.
        self.case10 = [T0,T1,T2,T3]
        self.case_cross = {'sa':case_3way_sa,'sq':case_3way_sq}
    def CW_cross(self, way, order=3, examples=200, split=30, data_len=1024, shuffle=False,
                 normalize=True, label=False, set=None, SNR=None):
        """
        1. examples each file <= 119 * 1024
        2. if examples>=119, the value of overlap should be True
        """
        print('CW_{}way [cw to {}] loading ……'.format(way, set))
        if set == 'sa' or set == 'sq':
            file_dir = self.case_cross[set]
            print(file_dir)
        else:
            file_dir = None
            print('Please identify the param: set')
        # file_dir = [self.case10[order]]
        n_way = len(file_dir)  # 3 way
        assert n_way == way
        n_file = len(file_dir[0])  # how many files for each way, 1
        num_each_file = examples
        num_each_way = num_each_file * n_file
        data_size = num_each_file * data_len
        data_set = None
        for i in range(n_way):
            data_ = np.zeros([n_file, num_each_file, data_len])
            for j in range(n_file):
                data = get_data_csv(file_dir=file_dir[i][j], num=data_size, header=0, shift_step=200)
                data = data.reshape([-1, data_len])
                data_[j] = data
            data_ = data_.reshape([-1, data_len])  # [num_each_way, 2048]
            if SNR is not None:
                for k, signal in enumerate(data_):
                    data_[k] = add_noise(signal, SNR)
            if normalize:
                data_ = normalization(data_)
            if i == 0:
                data_set = data_
            else:
                data_set = np.concatenate((data_set, data_), axis=0)
        data_set = data_set.reshape([n_way, num_each_way, data_len, 1])[:, :examples]
        if shuffle:
            data_set = sample_shuffle(data_set)  # 数据少 不建议打乱 不利于训练和测试集有序分开
        train_data, test_data = data_set[:, :split], data_set[:, split:]  # 先shuffle

        if label:
            label = np.arange(n_way)[:, np.newaxis]
            label = np.tile(label, (1, examples))  # [Nc, examples]
            train_lab, test_lab = label[:, :split], label[:, split:]
            return train_data, train_lab, test_data, test_lab  # [Nc,num_each_way,2048,1], [Nc, 50]
        else:
            return train_data, test_data  # [Nc, num_each_way, 2048, 1]

    def Cs_cross(self, way=3, examples=50, split=30, shuffle=False,
                 data_len=1024, normalize=True, label=False, set=None):
        if set == 'sa':
            file_dir = self.case_cross[set]
        elif set == 'sq':
            file_dir = self.case_cross[set]
        else:
            file_dir = None
            print('Please identify the param: set')

        print('Case_cross {} loading ……'.format(set))
        n_way = len(file_dir)  # 4way
        n_file = len(file_dir[0])  # 4 files
        data_size = examples * data_len
        num_each_way = examples * n_file  # 200
        # print(data_.shape)
        data_set = None
        for i in range(n_way):
            data_ = np.zeros([n_file, examples, data_len])
            for j in range(n_file):
                data = Cs_data_get(file_dir=file_dir[i][j], num=data_size)
                data = data.reshape([-1, data_len])
                data_[j] = data
            data_ = data_.reshape([-1, data_len])  # [num_each_way, 2048]
            if normalize:
                data_ = normalization(data_)
            if i == 0:
                data_set = data_
            else:
                data_set = np.concatenate((data_set, data_), axis=0)
        data_set = data_set.reshape([n_way, num_each_way, data_len, 1])[:way]
        if shuffle:
            data_set = sample_shuffle(data_set)
        train_data, test_data = data_set[:, :split], data_set[:, split:]  # 先shuffle

        if label:
            label = np.arange(way)[:, np.newaxis]
            label = np.tile(label, (1, num_each_way))  # [Nc, examples]
            train_lab, test_lab = label[:, :split], label[:, split:]
            return train_data, train_lab, test_data, test_lab  # [Nc,num_each_way,2048,1], [Nc, 50]
        else:
            return train_data, test_data  # [Nc, num_each_way, 2048, 1]

    def Cs_4way(self, way=3, examples=50, split=30, shuffle=True,
                data_len=2048, normalize=True, label=False):
        """

        :param shuffle:
        :param way:
        :param examples: number of samples under each speed, 4 kinds.
        :param split:
        :param data_len:
        :param normalize:
        :param label:
        :return: [Nc,split,2048,1], [Nc, split];
        [Nc,examples*4-split,2048,1], [Nc, examples*4-split]
        """
        file_dir = self.case4
        print('Case_{}way loading ……'.format(way))
        print(f'data_len: {data_len}')
        n_way = len(file_dir[0])  # 4way: NC, IF, OF, RF
        n_file = len(file_dir)  # 4 files: 0, 1, 2, 3 (hp)
        data_size = examples * data_len  # 50 * 2048 points per speed
        num_each_way = examples * n_file  # 200 examples per class
        data_set = None
        for i in range(n_way):  # class, 4 speed files per class
            data_ = np.zeros([n_file, examples, data_len])
            for j in range(n_file):  # speed, also the specifical file
                data = Cs_data_get(file_dir=file_dir[j][i], num=data_size)
                data = data.reshape([-1, data_len])
                data_[j] = data
            data_ = data_.reshape([-1, data_len])  # [num_each_way, 2048]
            if normalize:
                data_ = normalization(data_)
            if i == 0:
                data_set = data_
            else:
                data_set = np.concatenate((data_set, data_), axis=0)
        data_set = data_set.reshape([n_way, num_each_way, data_len, 1])[:way]
        if shuffle:
            data_set = sample_shuffle(data_set)  # shuffle to mix the speed
        train_data, test_data = data_set[:, :split], data_set[:, split:]  # 先shuffle

        if label:
            label = np.arange(way)[:, np.newaxis]
            label = np.tile(label, (1, num_each_way))  
            train_lab, test_lab = label[:, :split], label[:, split:]
            return train_data, train_lab, test_data, test_lab  
        else:
            return train_data, test_data  

    def CW_10way(self, way, order, examples, split_ratios, data_len, shuffle=False,
                 normalize=True, label=False, SNR=None):

        file_dir = self.case10[order]
        print('CW_{}way load [{}] loading ……'.format(way, order))
        n_way = len(file_dir) 
        assert n_way == way
        n_file = len(file_dir[0])  
        num_each_file = examples
        num_each_way = num_each_file * n_file
        data_size = num_each_file * data_len
        data_set = None
        for i in range(n_way):
            data_ = np.zeros([n_file, num_each_file, data_len])
            for j in range(n_file):
                data = get_data_csv(file_dir=file_dir[i][j], num=data_size, header=0, shift_step=data_len)
                data = data.reshape([-1, data_len])
                data_[j] = data
            data_ = data_.reshape([-1, data_len])  
            if SNR is not None:
                for k, signal in enumerate(data_):
                    data_[k] = add_noise(signal, SNR)
            if normalize:
                data_ = normalization(data_)
            if i == 0:
                data_set = data_
            else:
                data_set = np.concatenate((data_set, data_), axis=0)
        data_set = data_set.reshape([n_way, num_each_way, data_len, 1])[:, :examples]
        if shuffle:
            data_set = sample_shuffle(data_set)
        train_split = int(examples * split_ratios[0])
        test_split = int(examples * split_ratios[1])
        val_split = int(examples * split_ratios[2])
        train_data, test_data, val_data = data_set[:, :train_split], data_set[:, train_split:train_split + test_split], data_set[:, train_split + test_split:train_split + test_split + val_split]  

        if label:
            label = np.arange(n_way)[:, np.newaxis]
            label = np.tile(label, (1, examples))  # [Nc, examples]
            train_lab, test_lab = label[:, :split], label[:, split:]
            return train_data, train_lab, test_data, test_lab  # [Nc,num_each_way,2048,1], [Nc, 50]
        else:
            return train_data, test_data, val_data  # [Nc, num_each_way, 2048, 1]

    def _6003_12way(self, way, order, examples, split_ratios, data_len, shuffle=False,normalize=True, label=False, SNR=None):
        file_dir = self._6003_dir
        print('6003_{}way load [{}] loading ……'.format(way, order))
        n_way = len(file_dir) 
        assert n_way == way
        n_file = len(file_dir[0])
        num_each_file = examples
        num_each_way = num_each_file * n_file
        data_size = num_each_file * data_len
        data_set = None
        for i in range(n_way):
            data_ = np.zeros([n_file, num_each_file, data_len])
            for j in range(n_file):
                data = get_data_txt(file_dir=file_dir[i][j], num=data_size)
                data = data.reshape([-1, data_len])
                data_[j] = data
            data_ = data_.reshape([-1, data_len])  
            if SNR is not None:
                for k, signal in enumerate(data_):
                    data_[k] = add_noise(signal, SNR)
            if normalize:
                data_ = normalization(data_)
            if i == 0:
                data_set = data_
            else:
                data_set = np.concatenate((data_set, data_), axis=0)
        data_set = data_set.reshape([n_way, num_each_way, data_len, 1])[:, :examples]
        if shuffle:
            data_set = sample_shuffle(data_set)
        train_split = int(examples * split_ratios[0])
        test_split = int(examples * split_ratios[1])
        val_split = int(examples * split_ratios[2])
        train_data, test_data, val_data = data_set[:, :train_split], data_set[:, train_split:train_split + test_split], data_set[:, train_split + test_split:train_split + test_split + val_split]  

        if label:
            label = np.arange(n_way)[:, np.newaxis]
            label = np.tile(label, (1, examples))
            train_lab, test_lab = label[:, :split], label[:, split:]
            return train_data, train_lab, test_data, test_lab
        else:
            return train_data, test_data, val_data

if __name__ == '__main__':
    d = data_generate()
    split = 0
    # da1, lb1, da2, lb2 = d.CW_10way(way=10, order=0, examples=200, split=30, normalize=False,
    #                                 data_len=1024, SNR=None, label=True)
    # da1, lb1, da2, lb2 = d.CW_cross(way=3, order=3, examples=100, split=30, normalize=False,
    #                                  data_len=1024, SNR=None, label=True, set='sa')
    da11, lb11, da12, lb12 = d.Cs_cross(way=3, examples=100, split=30, shuffle=False,
                                    data_len=1024, normalize=False, label=True, set='sq')

    print(da11.shape)
    print(lb11.shape)
    print(da12.shape)
    print(lb12.shape)
    # print(da12.shape)
    # print(lb12.shape)
    # print(type(da1))
    # print(da2[2, 0, :10])  # [IF_014_0, 1st, :10]
    # print(lb2[2, 0])
    # print(da12[2, 0, :10])  # [IF_014_0, 1st, :10]
    # print(lb12[2, 0])
    # print(da2[2, 2, 0, :10])  # spd: [RoF, 25Hz, 1st, :10][of3, 29hz, 1st, :10]
    # print(lb2[2, 2, 0])
    # print(da1)
    # print(lb1)
    # print(da2)
    # print(da1)
