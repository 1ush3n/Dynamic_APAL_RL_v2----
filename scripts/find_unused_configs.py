"""
配置项审计工具。
扫描 configs.py 中定义的所有字段，检查项目中哪些被使用、哪些未被使用。
帮助开发者发现废弃的配置项，防止配置臃肿。
运行方式: python scripts/find_unused_configs.py
"""
import os
import ast
import re

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
configs_file = os.path.join(ROOT_DIR, 'configs.py')

tree = ast.parse(open(configs_file, encoding='utf-8').read())
fields = [n.target.id for node in tree.body for n in getattr(node, 'body', []) if isinstance(n, ast.AnnAssign)]

# Find all python files in relevant directories
py_files = []
for d in [ROOT_DIR, os.path.join(ROOT_DIR, 'utils'), os.path.join(ROOT_DIR, 'core')]:
    if os.path.isdir(d):
        py_files.extend([os.path.join(d, f) for f in os.listdir(d) if f.endswith('.py')])

content = ""
for f in py_files:
    if os.path.exists(f):
        content += open(f, encoding='utf-8').read() + "\n"

unused = []
used = {}
for field in fields:
    # Look for configs.field or getattr(configs, 'field')
    pattern = r'(configs\.' + field + r'\b)|(getattr\(configs,\s*[\'"]' + field + r'[\'"])'
    matches = re.findall(pattern, content)
    if not matches:
        unused.append(field)
    else:
        used[field] = len(matches)

print("Unused configs:", unused)
print("Used configs summary:", {k: v for k, v in list(used.items())[:5]})
