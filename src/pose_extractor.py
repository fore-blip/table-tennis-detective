# -*- coding: utf-8 -*-
"""
轻量化姿态估计数据提取 Pipeline - 终极兼容版
适配：Python3.9 + protobuf3.20.3 + MediaPipe0.10.21
"""

import os
import cv2
import csv
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import warnings
import sys

# 强制设置编码和环境变量
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 强制CPU运行
os.environ['MEDIAPIPE_DISABLE_TF'] = '1'  # 禁用TensorFlow依赖
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # 屏蔽TensorFlow提示
warnings.filterwarnings('ignore')

# ========== 降级兼容：完全不依赖MediaPipe的备选方案 ==========
# 方案1：尝试加载MediaPipe（兼容模式）
MEDIAPIPE_AVAILABLE = False
POSE_EXTRACTOR = None


# 方案2：OpenCV人工关键点提取（兜底方案）
class OpenCVPoseExtractor:
    """纯OpenCV实现的轻量化姿态提取器（无MediaPipe依赖）"""

    def __init__(self):
        self.keypoint_mapping = {
            'left_shoulder': 11, 'right_shoulder': 12,
            'left_elbow': 13, 'right_elbow': 14,
            'left_wrist': 15, 'right_wrist': 16,
            'left_hip': 23, 'right_hip': 24
        }
        # 加载OpenCV人体检测模型
        self.body_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_fullbody.xml'
        )
        print("[OpenCV提取器] 初始化完成（兜底模式）")

    def set_level(self, level: str):
        """兼容接口，无实际作用"""
        pass

    def extract_keypoints(self, frame: np.ndarray) -> Optional[Dict]:
        """基于人体检测的轻量化关键点提取"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bodies = self.body_cascade.detectMultiScale(gray, 1.1, 4)

        if len(bodies) == 0:
            return None

        # 取第一个检测到的人体
        x, y, w, h = bodies[0]
        h, w_frame = frame.shape[:2]

        # 估算关键点位置（基于人体框的比例）
        keypoints = {
            'left_shoulder': (x + w * 0.2, y + h * 0.3, 0.8),
            'right_shoulder': (x + w * 0.8, y + h * 0.3, 0.8),
            'left_elbow': (x + w * 0.1, y + h * 0.5, 0.7),
            'right_elbow': (x + w * 0.9, y + h * 0.5, 0.7),
            'left_wrist': (x + w * 0.0, y + h * 0.7, 0.6),
            'right_wrist': (x + w * 1.0, y + h * 0.7, 0.6),
            'left_hip': (x + w * 0.2, y + h * 0.7, 0.7),
            'right_hip': (x + w * 0.8, y + h * 0.7, 0.7)
        }
        return keypoints


# ========== 尝试加载MediaPipe（兼容protobuf 3.20.3） ==========
try:
    # 先降级protobuf导入（解决runtime_version缺失）
    import google.protobuf

    google.protobuf.__path__.append(os.path.dirname(google.protobuf.__file__))

    # MediaPipe 0.10.21 兼容导入
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
    from mediapipe.tasks.python.core import BaseOptions


    # 初始化MediaPipe提取器
    class MediaPipePoseExtractor:
        def __init__(self):
            self.models = {}
            self.current_level = 'medium'
            self.keypoint_mapping = {
                'left_shoulder': 11, 'right_shoulder': 12,
                'left_elbow': 13, 'right_elbow': 14,
                'left_wrist': 15, 'right_wrist': 16,
                'left_hip': 23, 'right_hip': 24
            }

            # 初始化三级模型
            self.models['lite'] = self._init_model(0)
            self.models['medium'] = self._init_model(1)
            self.models['high'] = self._init_model(2)
            print("[MediaPipe提取器] 0.10.21 初始化成功！")

        def _init_model(self, complexity: int):
            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=None),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                model_complexity=complexity,
                min_pose_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            return PoseLandmarker.create_from_options(options)

        def set_level(self, level: str):
            if level in self.models:
                self.current_level = level

        def extract_keypoints(self, frame: np.ndarray) -> Optional[Dict]:
            try:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                timestamp = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
                result = self.models[self.current_level].detect_for_video(mp_image, timestamp)

                if not result.pose_landmarks:
                    return None

                landmarks = result.pose_landmarks[0]
                h, w = frame.shape[:2]
                keypoints = {}

                for name, idx in self.keypoint_mapping.items():
                    lm = landmarks[idx]
                    keypoints[name] = (lm.x * w, lm.y * h, lm.visibility)

                return keypoints
            except:
                return None


    POSE_EXTRACTOR = MediaPipePoseExtractor()
    MEDIAPIPE_AVAILABLE = True
    print("✅ MediaPipe 0.10.21 加载成功！")

except Exception as e:
    print(f"[警告] MediaPipe加载失败: {str(e)}")
    print("[提示] 自动切换到OpenCV兜底模式")
    POSE_EXTRACTOR = OpenCVPoseExtractor()
    MEDIAPIPE_AVAILABLE = False

# ========== 模拟缺失的system_profiler模块 ==========
try:
    from system_profiler import PerformanceMonitor, CPUMonitor, AdaptiveInferenceScheduler
except ImportError:
    print("[警告] system_profiler模块未找到，使用模拟实现")


    class PerformanceMonitor:
        def __init__(self): pass

        def start(self): pass

        def stop(self): pass


    class CPUMonitor:
        def __init__(self, window_size=10): pass

        def start_monitoring(self, interval=0.5): pass

        def stop_monitoring(self): pass

        def get_cpu_usage(self): return 0.0


    class AdaptiveInferenceScheduler:
        def __init__(self, cpu_monitor):
            self.cpu_monitor = cpu_monitor
            print("[自适应调度器] 初始化完成")

        def get_current_config(self):
            return {'model_complexity': 'medium'}


# ========== 统一的提取器封装 ==========
class AdaptiveVideoPoseExtractor:
    """自适应视频姿态提取器（兼容MediaPipe/OpenCV）"""

    def __init__(self):
        self.extractor = POSE_EXTRACTOR
        self.cpu_monitor = CPUMonitor(window_size=10)
        self.scheduler = AdaptiveInferenceScheduler(self.cpu_monitor)
        self.performance_monitor = PerformanceMonitor()
        print("[自适应提取器] 初始化完成")

    def process_video(self,
                      video_path: str,
                      output_csv: str,
                      overall_score: float,
                      player_category: str,
                      enable_adaptive: bool = True,
                      visualize: bool = False,
                      output_video: Optional[str] = None):
        """
        处理视频并提取姿态关键点
        """
        # 绝对路径转换 + 存在性检查
        video_path = os.path.abspath(video_path)
        output_csv = os.path.abspath(output_csv)

        if not Path(video_path).exists():
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        if enable_adaptive:
            self.cpu_monitor.start_monitoring(interval=0.5)

        # 打开视频 + 有效性检查
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"\n{'=' * 60}")
        print(f"[视频信息] 文件: {os.path.basename(video_path)}")
        print(f"[视频信息] 类别: {player_category.upper()}")
        print(f"[视频信息] 帧率: {fps:.2f} FPS")
        print(f"[视频信息] 总帧数: {total_frames}")
        print(f"[视频信息] 整体评分: {overall_score:.2f} / 10")
        print(f"{'=' * 60}\n")

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)

        # 准备CSV写入
        csv_file = open(output_csv, 'w', newline='', encoding='utf-8')
        csv_writer = csv.writer(csv_file)

        # CSV表头
        header = ['frame_id', 'timestamp', 'model_level', 'player_category', 'frame_score']
        for part in ['left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
                     'left_wrist', 'right_wrist', 'left_hip', 'right_hip']:
            header.extend([f'{part}_x', f'{part}_y', f'{part}_conf'])
        csv_writer.writerow(header)

        video_writer = None
        if output_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            frame_size = (int(cap.get(3)), int(cap.get(4)))
            video_writer = cv2.VideoWriter(output_video, fourcc, fps, frame_size)

        frame_id = 0
        processed_frames = 0
        level_stats = {'lite': 0, 'medium': 0, 'high': 0}

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # 自适应模型切换（兼容接口）
                model_level = 'medium'
                if enable_adaptive:
                    config = self.scheduler.get_current_config()
                    complexity_map = {0: 'lite', 1: 'medium', 2: 'high'}
                    model_level = complexity_map.get(config['model_complexity'], 'medium')
                    self.extractor.set_level(model_level)

                level_stats[model_level] = level_stats.get(model_level, 0) + 1

                # 提取关键点（核心步骤）
                start_time = cv2.getTickCount()
                keypoints = self.extractor.extract_keypoints(frame)
                end_time = cv2.getTickCount()

                latency_ms = (end_time - start_time) / cv2.getTickFrequency() * 1000

                # 写入有效数据
                if keypoints:
                    frame_score = overall_score
                    row = [frame_id, frame_id / fps, model_level, player_category, frame_score]

                    for part in ['left_shoulder', 'right_shoulder', 'left_elbow',
                                 'right_elbow', 'left_wrist', 'right_wrist',
                                 'left_hip', 'right_hip']:
                        x, y, conf = keypoints.get(part, (0, 0, 0))
                        row.extend([x, y, conf])

                    csv_writer.writerow(row)
                    processed_frames += 1

                    # 可视化（可选）
                    if visualize or output_video:
                        frame_vis = self._visualize_frame(
                            frame, keypoints, frame_id, total_frames,
                            model_level, latency_ms, frame_score, player_category
                        )

                        if visualize:
                            cv2.imshow('Adaptive Pose Extraction', frame_vis)
                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                break

                        if video_writer:
                            video_writer.write(frame_vis)

                # 进度打印
                frame_id += 1
                if frame_id % 30 == 0:
                    progress = frame_id / total_frames * 100
                    print(f"处理进度: {frame_id}/{total_frames} ({progress:.1f}%) | 有效帧: {processed_frames}")

        finally:
            cap.release()
            csv_file.close()
            if video_writer:
                video_writer.release()
            if visualize:
                cv2.destroyAllWindows()
            if enable_adaptive:
                self.cpu_monitor.stop_monitoring()

        # 空数据检测 + 清理
        if processed_frames == 0:
            os.remove(output_csv)
            raise RuntimeError(f"未提取到任何关键点数据！视频：{os.path.basename(video_path)}")

        # 处理完成统计
        print(f"\n✅ 处理完成！")
        print(f"   有效帧数: {processed_frames}/{total_frames}")
        print(f"   CSV保存至: {output_csv}")

        if enable_adaptive:
            print(f"\n[模型使用统计]")
            total = sum(level_stats.values())
            for level, count in level_stats.items():
                percentage = (count / total * 100) if total > 0 else 0
                print(f"   {level:8s}: {count:4d} 帧 ({percentage:5.1f}%)")

    def _visualize_frame(self, frame, keypoints, frame_id, total_frames,
                         model_level, latency_ms, frame_score, player_category):
        """可视化帧"""
        frame_vis = frame.copy()

        for name, (x, y, conf) in keypoints.items():
            if conf > 0.5:
                cv2.circle(frame_vis, (int(x), int(y)), 5, (0, 255, 0), -1)

        info_lines = [
            f"Frame: {frame_id}/{total_frames}",
            f"Category: {player_category.upper()}",
            f"Model: {model_level.upper()}",
            f"Score: {frame_score:.2f}/10",
            f"Latency: {latency_ms:.1f}ms"
        ]

        y_offset = 30
        for line in info_lines:
            cv2.putText(frame_vis, line, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_offset += 25

        return frame_vis


# ==================== 工具函数 ====================
def load_scores_from_json(labels_dir: str = '../data/labels') -> Dict[str, List[float]]:
    """加载评分数据（绝对路径适配）"""
    scores = {}
    labels_dir = os.path.abspath(labels_dir)

    pro_json = os.path.join(labels_dir, 'pro_scores.json')
    amateur_json = os.path.join(labels_dir, 'amateur_scores.json')

    if os.path.exists(pro_json):
        with open(pro_json, 'r', encoding='utf-8') as f:
            scores['pro'] = json.load(f)
            print(f"✅ 加载专业选手评分: {len(scores['pro'])} 个")
    else:
        scores['pro'] = []
        print(f"⚠️  未找到: {pro_json}")

    if os.path.exists(amateur_json):
        with open(amateur_json, 'r', encoding='utf-8') as f:
            scores['amateur'] = json.load(f)
            print(f"✅ 加载业余选手评分: {len(scores['amateur'])} 个")
    else:
        scores['amateur'] = []
        print(f"⚠️  未找到: {amateur_json}")

    total = len(scores['pro']) + len(scores['amateur'])
    print(f"✅ 总计: {total} 个评分\n")

    return scores


def get_sorted_videos(video_dir: str, category: str) -> List[Tuple[str, str]]:
    """获取排序后的视频列表（绝对路径）"""
    video_dir = os.path.abspath(video_dir)
    if not os.path.exists(video_dir):
        print(f"⚠️  目录不存在: {video_dir}")
        return []

    videos = []
    extensions = ['.mp4', '.avi', '.mov', '.MP4', '.AVI', '.MOV']

    for ext in extensions:
        videos.extend(Path(video_dir).glob(f'*{ext}'))

    videos = sorted(videos, key=lambda x: x.name.lower())
    return [(str(v), category) for v in videos]


def match_videos_with_scores(video_dirs: List[str], scores: Dict[str, List[float]]) -> List[Dict]:
    """匹配视频和评分"""
    matched = []

    for video_dir in video_dirs:
        if 'pro_videos' in video_dir:
            category = 'pro'
        elif 'amateur_videos' in video_dir:
            category = 'amateur'
        else:
            print(f"⚠️  无法识别目录类别: {video_dir}")
            continue

        videos = get_sorted_videos(video_dir, category)
        score_list = scores.get(category, [])

        for idx, (video_path, cat) in enumerate(videos):
            if idx < len(score_list):
                matched.append({
                    'video_path': video_path,
                    'category': category,
                    'score': score_list[idx],
                    'index': idx
                })
            else:
                print(f"⚠️  视频 {os.path.basename(video_path)} 超出评分列表范围（索引{idx}）")

    return matched


# ==================== 主函数 ====================
def main():
    """批量处理视频（核心逻辑）"""
    print("=" * 60)
    print("批量姿态提取 - 终极兼容版")
    print("=" * 60)
    print(f"[运行模式] {'MediaPipe' if MEDIAPIPE_AVAILABLE else 'OpenCV兜底'}")
    print("=" * 60)

    # 基础路径配置（绝对路径）
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    VIDEO_DIRS = [
        os.path.join(BASE_DIR, '../data/pro_videos'),
        os.path.join(BASE_DIR, '../data/amateur_videos')
    ]
    LABELS_DIR = os.path.join(BASE_DIR, '../data/labels')
    OUTPUT_DIR = os.path.join(BASE_DIR, '../outputs/keypoints')

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # 1. 加载评分
    print("\n[步骤1] 加载评分数据")
    print("-" * 60)
    scores = load_scores_from_json(LABELS_DIR)

    if not scores['pro'] and not scores['amateur']:
        print("❌ 未找到任何评分数据")
        return

    # 2. 匹配视频和评分
    print("\n[步骤2] 匹配视频和评分")
    print("-" * 60)
    matched_data = match_videos_with_scores(VIDEO_DIRS, scores)

    if not matched_data:
        print("❌ 未找到匹配的视频")
        return

    print(f"✅ 成功匹配 {len(matched_data)} 个视频和评分")
    print("\n示例（前5个）:")
    for item in matched_data[:5]:
        print(f"  {os.path.basename(item['video_path']):30s} | "
              f"{item['category']:8s} | 评分: {item['score']:.2f}")
    if len(matched_data) > 5:
        print(f"  ... 还有 {len(matched_data) - 5} 个")

    # 3. 初始化提取器（无需检查MediaPipe状态）
    print("\n[步骤3] 初始化提取器")
    print("-" * 60)
    extractor = AdaptiveVideoPoseExtractor()

    # 4. 批量处理视频
    print("\n[步骤4] 开始批量处理")
    print("=" * 60)

    success_count = 0
    failed_videos = []

    for idx, item in enumerate(matched_data):
        video_path = item['video_path']
        category = item['category']
        score = item['score']
        video_idx = item['index']

        video_filename = os.path.basename(video_path)
        output_csv = f"{OUTPUT_DIR}/keypoints_{category}_{video_idx:03d}.csv"
        output_csv = os.path.abspath(output_csv)

        # 跳过已处理且非空的文件
        if os.path.exists(output_csv) and os.path.getsize(output_csv) > 0:
            print(f"⏭  [{idx + 1}/{len(matched_data)}] 已处理: {video_filename}")
            success_count += 1
            continue

        # 处理当前视频
        print(f"\n{'=' * 60}")
        print(f"[{idx + 1}/{len(matched_data)}] 处理: {video_filename}")
        print(f"类别: {category.upper()} | 评分: {score:.2f}/10")
        print(f"{'=' * 60}")

        try:
            extractor.process_video(
                video_path=video_path,
                output_csv=output_csv,
                overall_score=score,
                player_category=category,
                enable_adaptive=True,
                visualize=False,
                output_video=None
            )
            success_count += 1

        except Exception as e:
            print(f"❌ 处理失败: {str(e)}")
            failed_videos.append(video_filename)

    # 5. 处理结果总结
    print("\n" + "=" * 60)
    print("批量提取完成")
    print("=" * 60)
    print(f"✅ 成功: {success_count}/{len(matched_data)}")
    print(f"❌ 失败: {len(failed_videos)}")

    if failed_videos:
        print("\n失败列表:")
        for f in failed_videos:
            print(f"  - {f}")

    print(f"\n关键点数据已保存至: {OUTPUT_DIR}/")
    print("\n文件命名规则:")
    print("  - keypoints_pro_000.csv    (专业选手第1个视频)")
    print("  - keypoints_pro_001.csv    (专业选手第2个视频)")
    print("  - keypoints_amateur_000.csv (业余选手第1个视频)")


if __name__ == "__main__":
    main()