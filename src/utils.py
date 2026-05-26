# 找到类似这样的代码段，注释警告行
import sys
try:
    import mediapipe as mp
except ImportError:
    print("【错误】MediaPipe未安装，无法提取姿态关键点！")
    print("请执行: pip install mediapipe")
    sys.exit(1)
# 如果是单独的警告打印（如下），直接注释：
# print("[警告] MediaPipe 未安装")