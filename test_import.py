import sys
print(f"Python版本: {sys.version}")
print(f"Python路径: {sys.executable}")

print("\n开始测试导入...")

try:
    import jieba
    print("[OK] jieba 导入成功")
except Exception as e:
    print(f"[ERROR] jieba 导入失败: {e}")

try:
    from snownlp import SnowNLP
    print("[OK] snownlp 导入成功")
except Exception as e:
    print(f"[ERROR] snownlp 导入失败: {e}")

try:
    import pandas as pd
    print("[OK] pandas 导入成功")
except Exception as e:
    print(f"[ERROR] pandas 导入失败: {e}")

try:
    import flask
    print("[OK] flask 导入成功")
except Exception as e:
    print(f"[ERROR] flask 导入失败: {e}")

print("\n尝试导入 core_analyzer...")
try:
    from core_analyzer import DataLoader
    print("[OK] core_analyzer 导入成功")
except Exception as e:
    print(f"[ERROR] core_analyzer 导入失败: {e}")
    import traceback
    traceback.print_exc()

print("\n测试完成!")
