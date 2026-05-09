"""将测试输出文件从 UTF-16LE 编码转换为 UTF-8。已归档的工具脚本。"""
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT_DIR, "tests", "outputs")

src = os.path.join(OUTPUT_DIR, "test_output.txt")
dst = os.path.join(OUTPUT_DIR, "test_output_utf8.txt")

if os.path.exists(src):
    with open(src, 'r', encoding='utf-16le', errors='replace') as f:
        text = f.read()
    with open(dst, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f"Converted {src} -> {dst}")
else:
    print(f"Source not found: {src}")
