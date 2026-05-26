# -*- coding: utf-8 -*-
"""
基于运动生物力学的特征工程模块 - 简化版
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from typing import Tuple, Dict, List
import warnings

warnings.filterwarnings('ignore')

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


class MultiGranularityFeatureExtractor:
    """多粒度特征提取器"""

    def __init__(self, fps: float = 30.0):
        self.fps = fps
        self.dt = 1.0 / fps

        print(f"[多粒度特征提取器] 初始化完成（FPS: {fps}）")

    @staticmethod
    def calculate_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """计算三点夹角"""
        v1 = p1 - p2
        v2 = p3 - p2

        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)

        if norm_v1 == 0 or norm_v2 == 0:
            return 0.0

        cos_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)

        return np.degrees(angle_rad)

    def extract_joint_angles(self, keypoints_row: pd.Series, side: str = 'right') -> Dict:
        """提取关节角度"""
        prefix = f"{side}_"

        try:
            shoulder = np.array([
                keypoints_row[f'{prefix}shoulder_x'],
                keypoints_row[f'{prefix}shoulder_y']
            ])
            elbow = np.array([
                keypoints_row[f'{prefix}elbow_x'],
                keypoints_row[f'{prefix}elbow_y']
            ])
            wrist = np.array([
                keypoints_row[f'{prefix}wrist_x'],
                keypoints_row[f'{prefix}wrist_y']
            ])
            hip = np.array([
                keypoints_row[f'{prefix}hip_x'],
                keypoints_row[f'{prefix}hip_y']
            ])

            angle_sew = self.calculate_angle(shoulder, elbow, wrist)
            angle_esh = self.calculate_angle(elbow, shoulder, hip)
            angle_shw = self.calculate_angle(shoulder, hip, wrist)

            return {
                'angle_sew': angle_sew,
                'angle_esh': angle_esh,
                'angle_shw': angle_shw
            }

        except KeyError:
            return {
                'angle_sew': np.nan,
                'angle_esh': np.nan,
                'angle_shw': np.nan
            }

    def calculate_angular_velocity(self, angles: np.ndarray) -> np.ndarray:
        """计算角速度"""
        angle_diff = np.diff(angles, prepend=angles[0])
        return angle_diff / self.dt

    def smooth_signal(self, signal: np.ndarray, window_length: int = 11,
                      polyorder: int = 3) -> np.ndarray:
        """平滑信号"""
        if np.isnan(signal).any():
            mask = np.isnan(signal)
            signal[mask] = np.interp(
                np.flatnonzero(mask),
                np.flatnonzero(~mask),
                signal[~mask]
            )

        if len(signal) < window_length:
            window_length = len(signal) if len(signal) % 2 == 1 else len(signal) - 1
            if window_length < 3:
                return signal

        return savgol_filter(signal, window_length, polyorder)

    def extract_level1_features(self, features_df: pd.DataFrame) -> Dict:
        """Level 1：整体统计特征"""
        level1_features = {}

        for angle_name in ['angle_sew', 'angle_esh', 'angle_shw']:
            angles = features_df[angle_name].values
            level1_features[f'{angle_name}_mean'] = np.nanmean(angles)
            level1_features[f'{angle_name}_std'] = np.nanstd(angles)
            level1_features[f'{angle_name}_max'] = np.nanmax(angles)
            level1_features[f'{angle_name}_min'] = np.nanmin(angles)

        return level1_features

    def extract_level2_features(self, features_df: pd.DataFrame) -> Dict:
        """Level 2：分段特征"""
        n_frames = len(features_df)

        phase1 = features_df.iloc[:n_frames // 3]
        phase2 = features_df.iloc[n_frames // 3:2 * n_frames // 3]
        phase3 = features_df.iloc[2 * n_frames // 3:]

        level2_features = {}

        for phase_name, phase_data in [('prep', phase1), ('swing', phase2), ('follow', phase3)]:
            for vel_name in ['velocity_sew', 'velocity_esh', 'velocity_shw']:
                if vel_name in phase_data.columns:
                    level2_features[f'{phase_name}_{vel_name}_mean'] = np.nanmean(phase_data[vel_name])
                    level2_features[f'{phase_name}_{vel_name}_max'] = np.nanmax(phase_data[vel_name])

        return level2_features

    def extract_level3_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Level 3：逐帧特征"""
        level3_df = features_df.copy()

        for vel_name in ['velocity_sew', 'velocity_esh', 'velocity_shw']:
            if vel_name in level3_df.columns:
                velocities = level3_df[vel_name].values

                acceleration = np.diff(velocities, prepend=velocities[0])

                acc_mean = np.nanmean(acceleration)
                acc_std = np.nanstd(acceleration)
                threshold = acc_mean + 3 * acc_std

                level3_df[f'{vel_name}_anomaly'] = np.abs(acceleration) > threshold
                level3_df[f'{vel_name}_acceleration'] = acceleration

        return level3_df

    def process_csv(self, input_csv: str, output_prefix: str = 'features', side: str = 'right'):
        """处理CSV并提取三层特征"""
        print(f"\n{'=' * 60}")
        print(f"[多粒度特征提取] 开始处理: {os.path.basename(input_csv)}")
        print(f"{'=' * 60}\n")

        df = pd.read_csv(input_csv)
        print(f"[信息] 读取到 {len(df)} 帧数据")

        # 检查必需列
        has_frame_score = 'frame_score' in df.columns
        has_category = 'player_category' in df.columns

        if has_frame_score:
            frame_scores = df['frame_score'].values
            print(f"[信息] 帧评分范围: [{frame_scores.min():.2f}, {frame_scores.max():.2f}]")

        if has_category:
            category = df['player_category'].iloc[0]
            print(f"[信息] 选手类别: {category.upper()}")

        # Step 1: 提取基础角度
        print("[步骤1] 计算关节角度...")
        angles_list = []
        for idx, row in df.iterrows():
            angles = self.extract_joint_angles(row, side=side)
            angles_list.append(angles)

        angles_df = pd.DataFrame(angles_list)

        # Step 2: 计算角速度
        print("[步骤2] 计算角速度...")
        for angle_name in ['angle_sew', 'angle_esh', 'angle_shw']:
            angles = angles_df[angle_name].values
            velocities = self.calculate_angular_velocity(angles)
            angles_df[f'velocity_{angle_name.split("_")[1]}'] = velocities

        # Step 3: 平滑处理
        print("[步骤3] 应用 Savitzky-Golay 滤波...")
        for col in angles_df.columns:
            if not angles_df[col].isna().all():
                angles_df[f'{col}_smooth'] = self.smooth_signal(angles_df[col].values)

        # 构建完整特征DataFrame
        features_df = pd.DataFrame({
            'frame_id': df['frame_id'],
            'timestamp': df['timestamp']
        })

        # 保留关键列
        if has_frame_score:
            features_df['frame_score'] = df['frame_score']
        if has_category:
            features_df['player_category'] = df['player_category']

        for col in angles_df.columns:
            if '_smooth' in col:
                new_name = col.replace('_smooth', '')
                features_df[new_name] = angles_df[col]

        # Level 1：整体特征
        print("\n[Level 1] 提取整体统计特征...")
        level1_features = self.extract_level1_features(features_df)

        # 添加元数据
        if has_frame_score:
            level1_features['avg_score'] = np.mean(frame_scores)
        if has_category:
            level1_features['category'] = category

        level1_df = pd.DataFrame([level1_features])
        level1_csv = f'{output_prefix}_level1_global.csv'
        level1_df.to_csv(level1_csv, index=False)
        print(f"   保存至: {level1_csv}")
        print(f"   特征维度: {level1_df.shape[1]}")

        # Level 2：分段特征
        print("\n[Level 2] 提取分段特征...")
        level2_features = self.extract_level2_features(features_df)
        level2_df = pd.DataFrame([level2_features])
        level2_csv = f'{output_prefix}_level2_phases.csv'
        level2_df.to_csv(level2_csv, index=False)
        print(f"   保存至: {level2_csv}")
        print(f"   特征维度: {level2_df.shape[1]}")

        # Level 3：逐帧特征
        print("\n[Level 3] 提取逐帧特征（含异常检测）...")
        level3_df = self.extract_level3_features(features_df)
        level3_csv = f'{output_prefix}_level3_frames.csv'
        level3_df.to_csv(level3_csv, index=False)
        print(f"   保存至: {level3_csv}")
        print(f"   特征维度: {level3_df.shape}")

        # 检测异常帧
        anomaly_cols = [col for col in level3_df.columns if '_anomaly' in col]
        if anomaly_cols:
            anomaly_frames = level3_df[level3_df[anomaly_cols].any(axis=1)]
            print(f"   检测到 {len(anomaly_frames)} 个异常帧 ({len(anomaly_frames) / len(level3_df) * 100:.1f}%)")

        print(f"\n{'=' * 60}")
        print("✅ 多粒度特征提取完成！")
        print(f"{'=' * 60}\n")

        return {
            'level1': level1_df,
            'level2': level2_df,
            'level3': level3_df
        }


# ==================== 主函数 ====================
def main():
    """批量特征提取"""
    import glob
    from pathlib import Path

    print("=" * 60)
    print("批量特征提取")
    print("=" * 60)

    KEYPOINTS_DIR = "../outputs/keypoints"
    FEATURES_DIR = "../outputs/features"

    Path(FEATURES_DIR).mkdir(parents=True, exist_ok=True)

    keypoints_files = sorted(glob.glob(f"{KEYPOINTS_DIR}/keypoints_*.csv"))

    if not keypoints_files:
        print(f"❌ 未找到关键点文件")
        print(f"   期望路径: {KEYPOINTS_DIR}/keypoints_*.csv")
        return

    print(f"✅ 找到 {len(keypoints_files)} 个关键点文件\n")

    extractor = MultiGranularityFeatureExtractor(fps=30.0)

    success_count = 0

    for keypoints_file in keypoints_files:
        basename = os.path.basename(keypoints_file)
        # 提取标识符（例如：pro_000）
        identifier = basename.replace('keypoints_', '').replace('.csv', '')

        output_prefix = f"{FEATURES_DIR}/features_{identifier}"

        # 跳过已处理
        if os.path.exists(f"{output_prefix}_level1_global.csv"):
            print(f"⏭  已处理: {basename}")
            success_count += 1
            continue

        print(f"\n处理: {basename}")

        try:
            results = extractor.process_csv(
                input_csv=keypoints_file,
                output_prefix=output_prefix,
                side='right'
            )
            success_count += 1

        except Exception as e:
            print(f"❌ 处理失败: {str(e)}")

    print("\n" + "=" * 60)
    print(f"✅ 批量特征提取完成: {success_count}/{len(keypoints_files)}")
    print(f"特征文件保存至: {FEATURES_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()