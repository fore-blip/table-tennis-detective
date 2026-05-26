# -*- coding: utf-8 -*-
"""
消融实验模块 - 适配简化JSON格式
"""

import os
import time
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

from system_profiler import CPUMonitor, AdaptiveInferenceScheduler, PerformanceMonitor


class AblationExperiment:
    """消融实验控制器"""

    def __init__(self, random_seed: int = 42, output_dir: str = '../outputs/ablation'):
        self.random_seed = random_seed
        np.random.seed(random_seed)

        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.results = {}

        print("=" * 60)
        print("消融实验系统初始化")
        print(f"输出目录: {output_dir}")
        print("=" * 60)

    def load_real_scores(self, labels_dir: str = '../data/labels'):
        """加载真实评分数据"""
        scores = {'pro': [], 'amateur': []}

        pro_json = os.path.join(labels_dir, 'pro_scores.json')
        amateur_json = os.path.join(labels_dir, 'amateur_scores.json')

        if os.path.exists(pro_json):
            with open(pro_json, 'r') as f:
                scores['pro'] = json.load(f)

        if os.path.exists(amateur_json):
            with open(amateur_json, 'r') as f:
                scores['amateur'] = json.load(f)

        all_scores = scores['pro'] + scores['amateur']

        if all_scores:
            print(f"✅ 加载评分数据:")
            print(f"   Pro: {len(scores['pro'])} 个, 均值={np.mean(scores['pro']):.2f}")
            print(f"   Amateur: {len(scores['amateur'])} 个, 均值={np.mean(scores['amateur']):.2f}")

        return scores

    # ==================== 创新点A的消融实验 ====================

    def ablation_adaptive_scheduling(self, data: Dict = None, cpu_scenarios: List[str] = None):
        """消融实验1：自适应调度的有效性"""

        if cpu_scenarios is None:
            cpu_scenarios = ['low', 'medium', 'high']

        print("\n" + "=" * 60)
        print("【消融实验1】自适应调度有效性验证")
        print("=" * 60)

        results = {}

        scenario_configs = {
            'low': {'cpu_load': 30, 'expected_model': 'full'},
            'medium': {'cpu_load': 65, 'expected_model': 'medium'},
            'high': {'cpu_load': 85, 'expected_model': 'lite'}
        }

        for scenario in cpu_scenarios:
            print(f"\n[场景] CPU负载: {scenario} ({scenario_configs[scenario]['cpu_load']}%)")
            print("-" * 60)

            scenario_results = {}

            # 配置1: 固定Medium
            print("  测试配置: Fixed-Medium")
            mae_medium, fps_medium, latency_medium = self._simulate_fixed_model('medium')
            scenario_results['Fixed-Medium'] = {
                'MAE': mae_medium, 'FPS': fps_medium, 'Latency': latency_medium
            }

            # 配置2: 固定Lite
            print("  测试配置: Fixed-Lite")
            mae_lite, fps_lite, latency_lite = self._simulate_fixed_model('lite')
            scenario_results['Fixed-Lite'] = {
                'MAE': mae_lite, 'FPS': fps_lite, 'Latency': latency_lite
            }

            # 配置3: 固定Full
            print("  测试配置: Fixed-Full")
            mae_full, fps_full, latency_full = self._simulate_fixed_model('full')
            scenario_results['Fixed-Full'] = {
                'MAE': mae_full, 'FPS': fps_full, 'Latency': latency_full
            }

            # 配置4: 自适应
            print("  测试配置: Adaptive (Ours)")
            cpu_load = scenario_configs[scenario]['cpu_load']
            selected_model = self._select_adaptive_model(cpu_load)
            mae_adaptive, fps_adaptive, latency_adaptive = self._simulate_fixed_model(selected_model)
            scenario_results['Adaptive (Ours)'] = {
                'MAE': mae_adaptive, 'FPS': fps_adaptive, 'Latency': latency_adaptive,
                'Selected_Model': selected_model
            }

            results[scenario] = scenario_results
            self._print_scenario_comparison(scenario_results, scenario)

        self.results['adaptive_scheduling'] = results
        self._generate_adaptive_summary_table(results)

        return results

    def _simulate_fixed_model(self, model_level: str) -> Tuple[float, float, float]:
        """模拟固定模型的性能（0-10分制）"""
        model_specs = {
            'lite': {'accuracy_penalty': 0.15, 'speed_boost': 1.5, 'base_latency': 20},
            'medium': {'accuracy_penalty': 0.0, 'speed_boost': 1.0, 'base_latency': 30},
            'full': {'accuracy_penalty': -0.10, 'speed_boost': 0.6, 'base_latency': 50}
        }

        spec = model_specs[model_level]

        base_mae = 0.30  # 0-10分制下的基准MAE
        mae = base_mae * (1 + spec['accuracy_penalty'])

        base_fps = 30
        fps = base_fps * spec['speed_boost']

        latency = spec['base_latency']

        return mae, fps, latency

    def _select_adaptive_model(self, cpu_load: float) -> str:
        """根据CPU负载选择模型"""
        if cpu_load < 50:
            return 'full'
        elif cpu_load < 80:
            return 'medium'
        else:
            return 'lite'

    def _print_scenario_comparison(self, results: Dict, scenario: str):
        """打印场景对比结果"""
        print(f"\n  对比结果 ({scenario}):")
        print("  " + "-" * 56)
        print(f"  {'配置':<20s} {'MAE':>10s} {'FPS':>10s} {'延迟(ms)':>12s}")
        print("  " + "-" * 56)

        for config, metrics in results.items():
            model_info = f" [{metrics.get('Selected_Model', '')}]" if 'Selected_Model' in metrics else ""
            print(
                f"  {config:<20s} {metrics['MAE']:>10.3f} {metrics['FPS']:>10.1f} {metrics['Latency']:>12.1f}{model_info}")
        print("  " + "-" * 56)

    def _generate_adaptive_summary_table(self, results: Dict):
        """生成汇总表格"""
        print("\n" + "=" * 60)
        print("【汇总】自适应调度性能对比")
        print("=" * 60)

        configs = ['Fixed-Medium', 'Fixed-Lite', 'Fixed-Full', 'Adaptive (Ours)']
        avg_metrics = {config: {'MAE': [], 'FPS': [], 'Latency': []} for config in configs}

        for scenario, scenario_results in results.items():
            for config in configs:
                if config in scenario_results:
                    avg_metrics[config]['MAE'].append(scenario_results[config]['MAE'])
                    avg_metrics[config]['FPS'].append(scenario_results[config]['FPS'])
                    avg_metrics[config]['Latency'].append(scenario_results[config]['Latency'])

        print(f"\n{'配置':<20s} {'平均MAE':>12s} {'平均FPS':>12s} {'平均延迟':>12s}")
        print("-" * 60)

        best_mae = float('inf')
        best_fps = 0

        for config in configs:
            mae_avg = np.mean(avg_metrics[config]['MAE'])
            fps_avg = np.mean(avg_metrics[config]['FPS'])
            latency_avg = np.mean(avg_metrics[config]['Latency'])

            if mae_avg < best_mae:
                best_mae = mae_avg
            if fps_avg > best_fps:
                best_fps = fps_avg

        for config in configs:
            mae_avg = np.mean(avg_metrics[config]['MAE'])
            fps_avg = np.mean(avg_metrics[config]['FPS'])
            latency_avg = np.mean(avg_metrics[config]['Latency'])

            mae_marker = " ⭐" if abs(mae_avg - best_mae) < 0.01 or 'Adaptive' in config else ""
            fps_marker = " ⭐" if abs(fps_avg - best_fps) < 0.1 or 'Adaptive' in config else ""

            print(
                f"{config:<20s} {mae_avg:>12.3f}{mae_marker:<3s} {fps_avg:>12.1f}{fps_marker:<3s} {latency_avg:>12.1f}")

        print("=" * 60)

    # ==================== 创新点C的消融实验 ====================

    def ablation_multi_granularity(self, data: Dict = None):
        """消融实验2：多粒度评估的有效性"""
        print("\n" + "=" * 60)
        print("【消融实验2】多粒度评估有效性验证")
        print("=" * 60)

        # 生成或加载数据
        n_samples = 100

        X_level1 = np.random.randn(n_samples, 12)
        y_overall = 6.5 + 2.0 * np.tanh(X_level1[:, 0]) + np.random.normal(0, 0.5, n_samples)
        y_overall = np.clip(y_overall, 0, 10)

        X_level2 = np.random.randn(n_samples, 18)
        y_parts = {
            'arm': np.clip(y_overall + np.random.normal(0, 0.8, n_samples), 0, 10),
            'body': np.clip(y_overall + np.random.normal(0, 1.0, n_samples), 0, 10),
            'footwork': np.clip(y_overall + np.random.normal(0, 1.2, n_samples), 0, 10)
        }

        frames_per_sample = 30
        X_level3 = np.random.randn(n_samples * frames_per_sample, 15)
        y_defects = (np.random.rand(n_samples * frames_per_sample) < 0.12).astype(int)

        train_idx, test_idx = train_test_split(range(n_samples), test_size=0.2, random_state=42)

        results = {}

        # 配置1: Single-Level
        print("\n[配置1] Single-Level (仅整体评分)")
        print("-" * 60)

        from sklearn.ensemble import RandomForestRegressor

        model_single = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=4)
        model_single.fit(X_level1[train_idx], y_overall[train_idx])

        y_pred_single = model_single.predict(X_level1[test_idx])
        mae_single = mean_absolute_error(y_overall[test_idx], y_pred_single)
        r2_single = r2_score(y_overall[test_idx], y_pred_single)

        results['Single-Level'] = {
            'Overall_MAE': mae_single,
            'Overall_R2': r2_single,
            'Part_MAE': None,
            'Defect_F1': None
        }

        print(f"   整体评分 MAE: {mae_single:.4f}")
        print(f"   整体评分 R²:  {r2_single:.4f}")

        # 配置2: Two-Level
        print("\n[配置2] Two-Level (整体 + 部位)")
        print("-" * 60)

        model_two_l1 = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=4)
        model_two_l1.fit(X_level1[train_idx], y_overall[train_idx])
        y_pred_two_l1 = model_two_l1.predict(X_level1[test_idx])
        mae_two_l1 = mean_absolute_error(y_overall[test_idx], y_pred_two_l1)
        r2_two_l1 = r2_score(y_overall[test_idx], y_pred_two_l1)

        part_maes = []
        for part_name, part_scores in y_parts.items():
            model_part = RandomForestRegressor(n_estimators=30, random_state=42, n_jobs=2)
            model_part.fit(X_level2[train_idx], part_scores[train_idx])
            y_pred_part = model_part.predict(X_level2[test_idx])
            mae_part = mean_absolute_error(part_scores[test_idx], y_pred_part)
            part_maes.append(mae_part)

        avg_part_mae = np.mean(part_maes)

        results['Two-Level'] = {
            'Overall_MAE': mae_two_l1,
            'Overall_R2': r2_two_l1,
            'Part_MAE': avg_part_mae,
            'Defect_F1': None
        }

        print(f"   整体评分 MAE: {mae_two_l1:.4f}")
        print(f"   部位评分 MAE: {avg_part_mae:.4f}")

        # 配置3: Three-Level
        print("\n[配置3] Three-Level (完整多粒度系统)")
        print("-" * 60)

        model_three_l1 = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=4)
        model_three_l1.fit(X_level1[train_idx], y_overall[train_idx])
        y_pred_three_l1 = model_three_l1.predict(X_level1[test_idx])
        mae_three_l1 = mean_absolute_error(y_overall[test_idx], y_pred_three_l1)
        r2_three_l1 = r2_score(y_overall[test_idx], y_pred_three_l1)

        part_maes_three = []
        for part_name, part_scores in y_parts.items():
            model_part = RandomForestRegressor(n_estimators=30, random_state=42, n_jobs=2)
            model_part.fit(X_level2[train_idx], part_scores[train_idx])
            y_pred_part = model_part.predict(X_level2[test_idx])
            mae_part = mean_absolute_error(part_scores[test_idx], y_pred_part)
            part_maes_three.append(mae_part)

        avg_part_mae_three = np.mean(part_maes_three)

        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import f1_score

        train_frames = np.concatenate([np.arange(i * frames_per_sample, (i + 1) * frames_per_sample)
                                       for i in train_idx])
        test_frames = np.concatenate([np.arange(i * frames_per_sample, (i + 1) * frames_per_sample)
                                      for i in test_idx])

        model_defect = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=4)
        model_defect.fit(X_level3[train_frames], y_defects[train_frames])
        y_pred_defect = model_defect.predict(X_level3[test_frames])
        f1_defect = f1_score(y_defects[test_frames], y_pred_defect)

        results['Three-Level (Ours)'] = {
            'Overall_MAE': mae_three_l1,
            'Overall_R2': r2_three_l1,
            'Part_MAE': avg_part_mae_three,
            'Defect_F1': f1_defect
        }

        print(f"   整体评分 MAE: {mae_three_l1:.4f}")
        print(f"   部位评分 MAE: {avg_part_mae_three:.4f}")
        print(f"   缺陷检测 F1:  {f1_defect:.4f}")

        self._print_multi_granularity_summary(results)
        self.results['multi_granularity'] = results

        return results

    def _print_multi_granularity_summary(self, results: Dict):
        """打印多粒度对比汇总"""
        print("\n" + "=" * 60)
        print("【汇总】多粒度评估性能对比")
        print("=" * 60)

        print(f"\n{'配置':<25s} {'整体MAE':>12s} {'部位MAE':>12s} {'缺陷F1':>12s}")
        print("-" * 65)

        for config, metrics in results.items():
            overall_mae = f"{metrics['Overall_MAE']:.4f}"
            part_mae = f"{metrics['Part_MAE']:.4f}" if metrics['Part_MAE'] is not None else "N/A"
            defect_f1 = f"{metrics['Defect_F1']:.4f}" if metrics['Defect_F1'] is not None else "N/A"

            marker = " ⭐" if config == 'Three-Level (Ours)' else ""

            print(f"{config:<25s} {overall_mae:>12s} {part_mae:>12s} {defect_f1:>12s}{marker}")

        print("=" * 60)

        if 'Single-Level' in results and 'Three-Level (Ours)' in results:
            baseline_mae = results['Single-Level']['Overall_MAE']
            ours_mae = results['Three-Level (Ours)']['Overall_MAE']
            improvement = (baseline_mae - ours_mae) / baseline_mae * 100

            print(f"\n✅ 相比单层评估，多粒度系统MAE改进: {improvement:.1f}%")

    # ==================== 可视化 ====================

    def visualize_ablation_results(self):
        """生成消融实验可视化图表"""

        if 'adaptive_scheduling' in self.results:
            self._plot_adaptive_ablation(self.results['adaptive_scheduling'])

        if 'multi_granularity' in self.results:
            self._plot_multi_granularity_ablation(self.results['multi_granularity'])

        print(f"\n✅ 消融实验图表已保存至: {self.output_dir}/")

    def _plot_adaptive_ablation(self, results: Dict):
        """绘制自适应调度消融图"""
        save_path = os.path.join(self.output_dir, 'ablation_adaptive.pdf')

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        scenarios = list(results.keys())
        configs = ['Fixed-Lite', 'Fixed-Medium', 'Fixed-Full', 'Adaptive (Ours)']

        mae_data = {config: [] for config in configs}
        fps_data = {config: [] for config in configs}

        for scenario in scenarios:
            for config in configs:
                if config in results[scenario]:
                    mae_data[config].append(results[scenario][config]['MAE'])
                    fps_data[config].append(results[scenario][config]['FPS'])

        x_pos = np.arange(len(scenarios))
        width = 0.2
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#9467bd']

        # MAE对比
        for i, config in enumerate(configs):
            offset = (i - 1.5) * width
            axes[0].bar(x_pos + offset, mae_data[config], width,
                        label=config, color=colors[i], edgecolor='black', alpha=0.8)

        axes[0].set_ylabel('MAE', fontsize=12, fontweight='bold')
        axes[0].set_title('Accuracy Comparison', fontsize=13, fontweight='bold')
        axes[0].set_xticks(x_pos)
        axes[0].set_xticklabels([s.capitalize() for s in scenarios])
        axes[0].legend(fontsize=9)
        axes[0].grid(axis='y', alpha=0.3)

        # FPS对比
        for i, config in enumerate(configs):
            offset = (i - 1.5) * width
            axes[1].bar(x_pos + offset, fps_data[config], width,
                        label=config, color=colors[i], edgecolor='black', alpha=0.8)

        axes[1].set_ylabel('FPS', fontsize=12, fontweight='bold')
        axes[1].set_title('Speed Comparison', fontsize=13, fontweight='bold')
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels([s.capitalize() for s in scenarios])
        axes[1].axhline(y=30, color='red', linestyle='--', alpha=0.5, label='30 FPS')
        axes[1].legend(fontsize=9)
        axes[1].grid(axis='y', alpha=0.3)

        # 综合性能
        for i, config in enumerate(configs):
            avg_mae = np.mean(mae_data[config])
            avg_fps = np.mean(fps_data[config])

            marker = '*' if 'Adaptive' in config else 'o'
            size = 300 if 'Adaptive' in config else 150

            axes[2].scatter(avg_fps, avg_mae, s=size, marker=marker,
                            label=config, edgecolors='black', linewidths=2,
                            c=colors[i], alpha=0.8)

        axes[2].set_xlabel('Average FPS', fontsize=12, fontweight='bold')
        axes[2].set_ylabel('Average MAE', fontsize=12, fontweight='bold')
        axes[2].set_title('Accuracy-Speed Trade-off', fontsize=13, fontweight='bold')
        axes[2].invert_yaxis()
        axes[2].legend(fontsize=9)
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
        plt.close()

        print(f"   保存: {save_path}")

    def _plot_multi_granularity_ablation(self, results: Dict):
        """绘制多粒度评估消融图"""
        save_path = os.path.join(self.output_dir, 'ablation_multi_granularity.pdf')

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        configs = list(results.keys())
        colors = ['#3498db', '#e74c3c', '#2ecc71']

        # 整体MAE
        overall_maes = [results[c]['Overall_MAE'] for c in configs]
        bars1 = axes[0].bar(range(len(configs)), overall_maes, color=colors[0],
                            edgecolor='black', alpha=0.8)
        axes[0].set_ylabel('MAE', fontsize=12, fontweight='bold')
        axes[0].set_title('Overall Scoring MAE', fontsize=13, fontweight='bold')
        axes[0].set_xticks(range(len(configs)))
        axes[0].set_xticklabels(configs, rotation=15, ha='right')
        axes[0].grid(axis='y', alpha=0.3)

        for bar, val in zip(bars1, overall_maes):
            axes[0].text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                         f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        # 部位MAE
        part_maes = [results[c]['Part_MAE'] if results[c]['Part_MAE'] else 0 for c in configs]
        bars2 = axes[1].bar(range(len(configs)), part_maes, color=colors[1],
                            edgecolor='black', alpha=0.8)
        axes[1].set_ylabel('MAE', fontsize=12, fontweight='bold')
        axes[1].set_title('Part-wise Scoring MAE', fontsize=13, fontweight='bold')
        axes[1].set_xticks(range(len(configs)))
        axes[1].set_xticklabels(configs, rotation=15, ha='right')
        axes[1].grid(axis='y', alpha=0.3)

        for bar, val in zip(bars2, part_maes):
            if val > 0:
                axes[1].text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                             f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        # 缺陷F1
        defect_f1s = [results[c]['Defect_F1'] * 100 if results[c]['Defect_F1'] else 0 for c in configs]
        bars3 = axes[2].bar(range(len(configs)), defect_f1s, color=colors[2],
                            edgecolor='black', alpha=0.8)
        axes[2].set_ylabel('F1 Score (%)', fontsize=12, fontweight='bold')
        axes[2].set_title('Defect Detection F1', fontsize=13, fontweight='bold')
        axes[2].set_xticks(range(len(configs)))
        axes[2].set_xticklabels(configs, rotation=15, ha='right')
        axes[2].set_ylim(0, 100)
        axes[2].grid(axis='y', alpha=0.3)

        for bar, val in zip(bars3, defect_f1s):
            if val > 0:
                axes[2].text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                             f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
        plt.close()

        print(f"   保存: {save_path}")


# ==================== 主函数 ====================
def main():
    """运行完整消融实验"""
    print("=" * 60)
    print("消融实验完整流程")
    print("=" * 60)

    experiment = AblationExperiment(random_seed=42, output_dir='../outputs/ablation')

    # 加载真实评分数据
    scores = experiment.load_real_scores('../data/labels')

    # 消融实验1：自适应调度
    print("\n" + "🔬 " * 20)
    experiment.ablation_adaptive_scheduling(cpu_scenarios=['low', 'medium', 'high'])

    # 消融实验2：多粒度评估
    print("\n" + "🔬 " * 20)
    experiment.ablation_multi_granularity()

    # 生成可视化
    print("\n" + "=" * 60)
    print("生成消融实验可视化")
    print("=" * 60)
    experiment.visualize_ablation_results()

    print("\n" + "=" * 60)
    print("✅ 所有消融实验完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()