"""
case 数据集
0 1 2 3分别代表对轴承施加的由轻到重的载荷程度，轴承转速分别对应1797、1772、1750、1730 rpm
for 3-way or 4-way classification, only with fault diameter of 0.007 inches
fs = 12kHz

===========
2021-1-20，代码调整以在台式机上运行。
"""

_dir = r'F:\javacode\SSMN-main\CWRU\12k Drive End Bearing Fault Data'

normal = {0: _dir + r'\97.csv', 1: _dir + r'\98.csv',
          2: _dir + r'\99.csv', 3: _dir + r'\100.csv'}
inner007 = {0: _dir + r'\105.csv', 1: _dir + r'\106.csv',
            2: _dir + r'\107.csv', 3: _dir + r'\108.csv'}
outer007 = {0: _dir + r'\130.csv', 1: _dir + r'\131.csv',
            2: _dir + r'\132.csv', 3: _dir + r'\133.csv'}
ball007 = {0: _dir + r'\118.csv', 1: _dir + r'\119.csv',
           2: _dir + r'\120.csv', 3: _dir + r'\121.csv'}

# for cross-domain
case_3way_sa = [[normal[3]], [outer007[3]], [ball007[3]]]
case_3way_sq = [[normal[3]], [inner007[3]], [outer007[3]]]

# for 3-way classification
case_3way_0 = [[normal[0]], [inner007[0]], [outer007[0]]]
case_3way_1 = [[normal[1]], [inner007[1]], [outer007[1]]]
case_3way_2 = [[normal[2]], [inner007[2]], [outer007[2]]]
case_3way_3 = [[normal[3]], [inner007[3]], [outer007[3]]]

# for 4-way classification, 0,1,2,3 denotes the load.
case_4way_0 = [[normal[0]], [inner007[0]], [outer007[0]], [ball007[0]]]
case_4way_1 = [[normal[1]], [inner007[1]], [outer007[1]], [ball007[1]]]
case_4way_2 = [[normal[2]], [inner007[2]], [outer007[2]], [ball007[2]]]
case_4way_3 = [[normal[3]], [inner007[3]], [outer007[3]], [ball007[3]]]


if __name__ == '__main__':
    print(case_4way_3)
    pass
