"""
CW 数据集
0 1 2 3分别代表对轴承施加的由轻到重的载荷程度，
轴承转速分别对应1797、1772、1750、1730 rpm
数据集均为.csv格式，数目不足，允许overlapping.
for 10-way classification

===========
2021-1-20，代码调整以在台式机上运行。
"""
import os

_dir = r"F:\javacode\SSMN-main\CWRU\12k Drive End Bearing Fault Data"

T0 = [[_dir + r'\97.csv'], [_dir + r'\105.csv'], [_dir + r'\169.csv'], [_dir + r'\209.csv'], 
    [_dir + r'\118.csv'], [_dir + r'\185.csv'], [_dir + r'\222.csv'], [_dir + r'\130.csv'], [_dir + r'\197.csv'], [_dir + r'\234.csv']]
T1 = [[_dir + r'\98.csv'], [_dir + r'\106.csv'], [_dir + r'\170.csv'], [_dir + r'\210.csv'], 
    [_dir + r'\119.csv'], [_dir + r'\186.csv'], [_dir + r'\223.csv'], [_dir + r'\131.csv'], [_dir + r'\198.csv'], [_dir + r'\235.csv']]
T2 = [[_dir + r'\99.csv'], [_dir + r'\107.csv'], [_dir + r'\171.csv'], [_dir + r'\211.csv'], 
    [_dir + r'\120.csv'], [_dir + r'\187.csv'], [_dir + r'\224.csv'], [_dir + r'\132.csv'], [_dir + r'\199.csv'], [_dir + r'\236.csv']]
T3 = [[_dir + r'\100.csv'], [_dir + r'\108.csv'], [_dir + r'\172.csv'], [_dir + r'\212.csv'], 
    [_dir + r'\121.csv'], [_dir + r'\188.csv'], [_dir + r'\225.csv'], [_dir + r'\133.csv'], [_dir + r'\200.csv'], [_dir + r'\237.csv']]

if __name__ == "__main__":
    for k in T1:
        print(k)

