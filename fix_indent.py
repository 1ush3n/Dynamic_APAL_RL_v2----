import sys

path = r'd:\OneDrive\研究生\HGP-期刊\Dynamic_APAL_RL_v2-重构版\tests\test_heterogeneous_rebuild.py'
with open(path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

for i in range(19, 71): # lines 20 to 71 are index 19 to 70
    lines[i] = '    ' + lines[i]

with open(path, 'w', encoding='utf-8') as f:
    f.writelines(lines)
