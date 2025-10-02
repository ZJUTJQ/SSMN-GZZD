import os

_dir = r"F:\javacode\SSMN-main\6003\12k"

_3krpm = [[_dir + r'\N.txt'],
          [_dir + r'\I23.txt'], [_dir + r'\I43.txt'], [_dir + r'\I83.txt'],
          [_dir + r'\O23.txt'], [_dir + r'\O43.txt'], [_dir + r'\O83.txt'],
          [_dir + r'\B43.txt'], [_dir + r'\B63.txt'], [_dir + r'\B83.txt'],
          [_dir + r'\CRM.txt'], [_dir + r'\CG.txt']]
if __name__ == "__main__":
    for k in _3krpm:
        print(k[0])