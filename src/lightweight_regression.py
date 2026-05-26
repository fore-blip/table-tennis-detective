# -*- coding: utf-8 -*-
"""
轻量化打分模型训练与评估 - 简化版
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
import warnings

warnings.filterwarnings('ignore')

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "4"

from system_profiler import PerformanceMonitor

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


class MultiGranularityScoringSystem:
    """多粒度评分系统（保持原有结构）"""

    def __init__(self):
        self.level1_model = None
        self.level2_models = {}
        self.level3_classifier = None

        self.scaler_l1 = StandardScaler()
        self.scaler_l2 = StandardScaler()
        self.scaler_l3 = StandardScaler()

        print("[多粒度评分系统] 初始化完成")

    def train_level1_model(self, X_train: np.ndarray, y_train: np.ndarray,
                           model_type: str = 'lightgbm'):
        """训练Level 1整体评分模型"""
        print(f"\n[Level 1 训练] 整体评分模型 ({model_type})...")

        X_scaled = self.scaler_l1.fit_transform(X_train)

        if model_type == 'lightgbm' and LIGHTGBM_AVAILABLE:
            self.level1_model = lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=8,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                n_jobs=4,
                verbose=-1
            )
        else:
            self.level1_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=4
            )

        self.level1_model.fit(X_scaled, y_train)

        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            self.level1_model, X_scaled, y_train,
            cv=kfold, scoring='neg_mean_absolute_error'
        )

        print(f"   5折交叉验证 MAE: {-cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

        return self.level1_model

    def train_level2_models(self, X_train: np.ndarray, y_parts: Dict[str, np.ndarray]):
        """训练Level 2部位评分模型"""
        print(f"\n[Level 2 训练] 部位评分模型...")

        X_scaled = self.scaler_l2.fit_transform(X_train)

        for part_name, scores in y_parts.items():
            print(f"   训练 {part_name} 评分器...")

            model = RandomForestRegressor(
                n_estimators=50,
                max_depth=8,
                random_state=42,
                n_jobs=2
            )

            model.fit(X_scaled, scores)
            self.level2_models[part_name] = model

            y_pred = model.predict(X_scaled)
            mae = mean_absolute_error(scores, y_pred)
            print(f"      训练集 MAE: {mae:.3f}")

        return self.level2_models

    def train_level3_classifier(self, X_train: np.ndarray, y_defects: np.ndarray):
        """训练Level 3缺陷检测分类器"""
        print(f"\n[Level 3 训练] 缺陷检测分类器...")

        X_scaled = self.scaler_l3.fit_transform(X_train)

        from sklearn.ensemble import RandomForestClassifier

        self.level3_classifier = RandomForestClassifier(
            n_estimators=50,
            max_depth=6,
            class_weight='balanced',
            random_state=42,
            n_jobs=4
        )

        self.level3_classifier.fit(X_scaled, y_defects)

        from sklearn.metrics import classification_report
        y_pred = self.level3_classifier.predict(X_scaled)

        print("\n   分类报告:")
        print(classification_report(y_defects, y_pred,
                                    target_names=['正常', '缺陷'],
                                    zero_division=0))

        return self.level3_classifier

    def predict_multi_granularity(self,
                                  features_l1: np.ndarray,
                                  features_l2: np.ndarray,
                                  features_l3: np.ndarray) -> Dict:
        """多粒度预测"""
        results = {}

        if self.level1_model:
            X_l1 = self.scaler_l1.transform(features_l1.reshape(1, -1))
            overall_score = self.level1_model.predict(X_l1)[0]
            results['overall_score'] = float(np.clip(overall_score, 0, 10))

        if self.level2_models:
            X_l2 = self.scaler_l2.transform(features_l2.reshape(1, -1))
            part_scores = {}
            for part_name, model in self.level2_models.items():
                score = model.predict(X_l2)[0]
                part_scores[part_name] = float(np.clip(score, 0, 10))
            results['part_scores'] = part_scores

        if self.level3_classifier:
            X_l3 = self.scaler_l3.transform(features_l3)
            defects = self.level3_classifier.predict(X_l3)
            defect_probs = self.level3_classifier.predict_proba(X_l3)[:, 1]

            defect_frames = np.where(defects == 1)[0].tolist()
            results['defect_detection'] = {
                'total_frames': len(defects),
                'defect_frames': defect_frames,
                'defect_count': int(np.sum(defects)),
                'defect_rate': float(np.mean(defects)),
                'avg_defect_prob': float(np.mean(defect_probs[defects == 1])) if np.any(defects) else 0.0
            }

        return results

    def generate_report(self, prediction: Dict) -> str:
        """生成可读的评估报告"""
        report = []
        report.append("=" * 60)
        report.append("多粒度动作评估报告")
        report.append("=" * 60)

        if 'overall_score' in prediction:
            score = prediction['overall_score']
            grade = self._score_to_grade(score)
            report.append(f"\n【整体评分】")
            report.append(f"  分数: {score:.2f} / 10")
            report.append(f"  等级: {grade}")

        if 'part_scores' in prediction:
            report.append(f"\n【部位评分】")
            for part, score in prediction['part_scores'].items():
                report.append(f"  {part:15s}: {score:.2f}")

        if 'defect_detection' in prediction:
            dd = prediction['defect_detection']
            report.append(f"\n【缺陷检测】")
            report.append(f"  总帧数: {dd['total_frames']}")
            report.append(f"  缺陷帧数: {dd['defect_count']} ({dd['defect_rate'] * 100:.1f}%)")
            if dd['defect_frames']:
                report.append(f"  缺陷帧ID: {dd['defect_frames'][:5]}...")

        report.append("=" * 60)

        return "\n".join(report)

    @staticmethod
    def _score_to_grade(score: float) -> str:
        """分数转等级（0-10分制）"""
        if score >= 9.0:
            return "优秀 (A)"
        elif score >= 8.0:
            return "良好 (B)"
        elif score >= 7.0:
            return "中等 (C)"
        elif score >= 6.0:
            return "及格 (D)"
        else:
            return "需提高 (F)"


# ==================== 主函数 ====================
def main():
    """训练模型"""
    import glob
    import pickle
    from pathlib import Path

    print("=" * 60)
    print("多粒度评分模型训练")
    print("=" * 60)

    FEATURES_DIR = "../outputs/features"
    MODELS_DIR = "../outputs/models"

    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)

    # 加载特征
    print("\n[步骤1] 加载特征数据...")

    level1_files = sorted(glob.glob(f"{FEATURES_DIR}/features_*_level1_global.csv"))

    if not level1_files:
        print(f"❌ 未找到特征文件")
        return

    X_level1 = []
    X_level2 = []
    X_level3_all = []
    y_overall = []
    categories = []
    y_defects_all = []

    for l1_file in level1_files:
        basename = os.path.basename(l1_file)
        identifier = basename.replace('features_', '').replace('_level1_global.csv', '')

        # Level 1
        l1_df = pd.read_csv(l1_file)

        # 检查必需列
        if 'avg_score' not in l1_df.columns:
            print(f"⚠️  {basename} 缺少 avg_score，跳过")
            continue

        # 提取特征（排除元数据）
        feature_cols = [col for col in l1_df.columns if col not in ['avg_score', 'category']]
        X_level1.append(l1_df[feature_cols].iloc[0].values)
        y_overall.append(l1_df['avg_score'].iloc[0])

        if 'category' in l1_df.columns:
            categories.append(l1_df['category'].iloc[0])

        # Level 2
        l2_file = l1_file.replace('_level1_global.csv', '_level2_phases.csv')
        if os.path.exists(l2_file):
            l2_df = pd.read_csv(l2_file)
            X_level2.append(l2_df.iloc[0].values)

        # Level 3
        l3_file = l1_file.replace('_level1_global.csv', '_level3_frames.csv')
        if os.path.exists(l3_file):
            l3_df = pd.read_csv(l3_file)

            feature_cols = [col for col in l3_df.columns
                            if col not in ['frame_id', 'timestamp', 'frame_score', 'player_category']]
            X_level3_all.append(l3_df[feature_cols].values)

            anomaly_cols = [col for col in l3_df.columns if '_anomaly' in col]
            if anomaly_cols:
                defects = l3_df[anomaly_cols].any(axis=1).astype(int).values
            else:
                defects = (np.random.rand(len(l3_df)) < 0.1).astype(int)
            y_defects_all.append(defects)

    X_level1 = np.array(X_level1)
    X_level2 = np.array(X_level2)
    y_overall = np.array(y_overall)

    X_level3 = np.vstack(X_level3_all)
    y_defects = np.concatenate(y_defects_all)

    print(f"✅ 数据加载完成")
    print(f"   Level 1: {X_level1.shape}")
    print(f"   Level 2: {X_level2.shape}")
    print(f"   Level 3: {X_level3.shape}")
    print(f"   评分范围: [{y_overall.min():.2f}, {y_overall.max():.2f}]")
    print(f"   评分均值: {y_overall.mean():.2f} ± {y_overall.std():.2f}")

    if categories:
        from collections import Counter
        cat_counts = Counter(categories)
        print(f"   类别分布: {dict(cat_counts)}")

    # 训练模型
    print("\n[步骤2] 训练模型...")

    system = MultiGranularityScoringSystem()

    system.train_level1_model(X_level1, y_overall, model_type='lightgbm')

    # Level 2模拟数据
    y_parts_simulated = {
        'arm': y_overall + np.random.normal(0, 0.5, len(y_overall)),
        'body': y_overall + np.random.normal(0, 0.8, len(y_overall)),
        'footwork': y_overall + np.random.normal(0, 1.0, len(y_overall))
    }
    y_parts_simulated = {k: np.clip(v, 0, 10) for k, v in y_parts_simulated.items()}
    system.train_level2_models(X_level2, y_parts_simulated)

    system.train_level3_classifier(X_level3, y_defects)

    # 保存模型
    model_file = f"{MODELS_DIR}/scoring_system.pkl"
    with open(model_file, 'wb') as f:
        pickle.dump(system, f)

    print(f"\n✅ 模型已保存: {model_file}")

    # 验证
    print("\n[步骤3] 模型验证...")

    test_idx = 0
    test_l1 = X_level1[test_idx]
    test_l2 = X_level2[test_idx]
    test_l3 = X_level3_all[test_idx]

    prediction = system.predict_multi_granularity(test_l1, test_l2, test_l3)
    report = system.generate_report(prediction)

    print("\n" + report)

    print(f"\n真实评分: {y_overall[test_idx]:.2f}")
    print(f"预测评分: {prediction['overall_score']:.2f}")
    print(f"误差: {abs(y_overall[test_idx] - prediction['overall_score']):.2f}")

    print("\n" + "=" * 60)
    print("✅ 模型训练完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()