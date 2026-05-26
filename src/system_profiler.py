# -*- coding: utf-8 -*-
"""
系统性能分析器与通用工具类 - 增强版
增加 CPU 负载实时监控和自适应调度功能
"""

import os
import time
import psutil
import tracemalloc
import functools
import numpy as np
from typing import Callable, Dict, Any, List
from collections import deque
from threading import Thread, Lock

# ==================== 全局硬性要求：强制使用CPU ====================
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "4"

print("[系统配置] 已强制设置为纯CPU运行模式")


class CPUMonitor:
    """
    CPU实时监控器
    用于自适应推理框架的决策依据
    """

    def __init__(self, window_size: int = 10):
        """
        初始化CPU监控器

        Args:
            window_size: 滑动窗口大小（用于平滑CPU使用率）
        """
        self.window_size = window_size
        self.cpu_history = deque(maxlen=window_size)
        self.memory_history = deque(maxlen=window_size)
        self.lock = Lock()
        self.monitoring = False
        self.monitor_thread = None

    def start_monitoring(self, interval: float = 0.5):
        """
        启动后台监控线程

        Args:
            interval: 采样间隔（秒）
        """
        if self.monitoring:
            return

        self.monitoring = True

        def _monitor():
            while self.monitoring:
                cpu_percent = psutil.cpu_percent(interval=0.1)
                mem_percent = psutil.virtual_memory().percent

                with self.lock:
                    self.cpu_history.append(cpu_percent)
                    self.memory_history.append(mem_percent)

                time.sleep(interval)

        self.monitor_thread = Thread(target=_monitor, daemon=True)
        self.monitor_thread.start()
        print(f"[CPU监控器] 已启动后台监控线程（采样间隔: {interval}s）")

    def stop_monitoring(self):
        """停止监控"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2)
        print("[CPU监控器] 已停止监控")

    def get_avg_cpu_usage(self) -> float:
        """
        获取平均CPU使用率

        Returns:
            平均CPU使用率百分比（0-100）
        """
        with self.lock:
            if not self.cpu_history:
                return psutil.cpu_percent(interval=0.1)
            return np.mean(list(self.cpu_history))

    def get_avg_memory_usage(self) -> float:
        """获取平均内存使用率"""
        with self.lock:
            if not self.memory_history:
                return psutil.virtual_memory().percent
            return np.mean(list(self.memory_history))

    def get_system_status(self) -> Dict[str, Any]:
        """
        获取系统状态概览

        Returns:
            系统状态字典
        """
        return {
            'cpu_avg': self.get_avg_cpu_usage(),
            'cpu_current': psutil.cpu_percent(interval=0.1),
            'memory_avg': self.get_avg_memory_usage(),
            'memory_current': psutil.virtual_memory().percent,
            'cpu_count': psutil.cpu_count(logical=True),
            'available_memory_gb': psutil.virtual_memory().available / 1024 ** 3
        }

    def is_system_busy(self, cpu_threshold: float = 70.0) -> bool:
        """
        判断系统是否繁忙

        Args:
            cpu_threshold: CPU繁忙阈值

        Returns:
            True 表示系统繁忙
        """
        return self.get_avg_cpu_usage() > cpu_threshold


class PerformanceMonitor:
    """
    性能监控类 - 增强版
    """

    def __init__(self):
        self.latency_records = []
        self.memory_records = []
        self.fps_records = []

    @staticmethod
    def measure_performance(func: Callable) -> Callable:
        """装饰器：测量函数的性能指标"""

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            tracemalloc.start()
            process = psutil.Process(os.getpid())
            mem_before = process.memory_info().rss / 1024 / 1024

            start_time = time.perf_counter()
            result = func(*args, **kwargs)
            end_time = time.perf_counter()

            latency_ms = (end_time - start_time) * 1000
            fps = 1000 / latency_ms if latency_ms > 0 else 0

            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_memory_mb = peak / 1024 / 1024

            mem_after = process.memory_info().rss / 1024 / 1024
            mem_delta = mem_after - mem_before

            print(f"\n{'=' * 60}")
            print(f"[性能分析] 函数名称: {func.__name__}")
            print(f"{'=' * 60}")
            print(f"  ⏱  延迟 (Latency):       {latency_ms:>8.2f} ms")
            print(f"  🚀 吞吐量 (FPS):          {fps:>8.2f} 帧/秒")
            print(f"  💾 峰值内存 (Peak Mem):   {peak_memory_mb:>8.2f} MB")
            print(f"  📊 进程内存增量:          {mem_delta:>8.2f} MB")
            print(f"{'=' * 60}\n")

            return result

        return wrapper

    def record_inference(self, latency_ms: float, memory_mb: float):
        """记录单次推理的性能数据"""
        self.latency_records.append(latency_ms)
        self.memory_records.append(memory_mb)
        fps = 1000 / latency_ms if latency_ms > 0 else 0
        self.fps_records.append(fps)

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        if not self.latency_records:
            return {"error": "没有记录数据"}

        latencies = np.array(self.latency_records)
        fps_array = np.array(self.fps_records)
        memories = np.array(self.memory_records)

        return {
            "平均延迟(ms)": np.mean(latencies),
            "延迟标准差(ms)": np.std(latencies),
            "最小延迟(ms)": np.min(latencies),
            "最大延迟(ms)": np.max(latencies),
            "平均FPS": np.mean(fps_array),
            "FPS标准差": np.std(fps_array),
            "平均内存(MB)": np.mean(memories),
            "峰值内存(MB)": np.max(memories),
            "测量次数": len(self.latency_records)
        }

    def reset(self):
        """重置所有记录"""
        self.latency_records.clear()
        self.memory_records.clear()
        self.fps_records.clear()


class AdaptiveInferenceScheduler:
    """
    【创新点A】CPU感知的自适应推理调度器
    根据系统负载动态选择模型复杂度
    """

    def __init__(self, cpu_monitor: CPUMonitor):
        """
        初始化调度器

        Args:
            cpu_monitor: CPU监控器实例
        """
        self.cpu_monitor = cpu_monitor

        # 定义三档推理策略
        self.strategies = {
            'high_quality': {
                'name': '高质量模式',
                'cpu_threshold': (0, 50),  # CPU使用率 < 50%
                'model_complexity': 'full',
                'target_fps': 20,
                'description': '使用完整模型，追求最高精度'
            },
            'balanced': {
                'name': '平衡模式',
                'cpu_threshold': (50, 80),  # 50% < CPU < 80%
                'model_complexity': 'medium',
                'target_fps': 30,
                'description': '使用中等模型，平衡精度与速度'
            },
            'realtime': {
                'name': '实时模式',
                'cpu_threshold': (80, 100),  # CPU > 80%
                'model_complexity': 'lite',
                'target_fps': 45,
                'description': '使用轻量模型，保证实时性'
            }
        }

        self.current_strategy = 'balanced'
        self.switch_history = []

        print("[自适应调度器] 初始化完成")
        print(f"   默认策略: {self.strategies['balanced']['name']}")

    def select_strategy(self) -> str:
        """
        根据当前CPU负载选择推理策略

        Returns:
            策略名称 ('high_quality', 'balanced', 'realtime')
        """
        cpu_usage = self.cpu_monitor.get_avg_cpu_usage()

        # 决策逻辑
        if cpu_usage < 50:
            selected = 'high_quality'
        elif cpu_usage < 80:
            selected = 'balanced'
        else:
            selected = 'realtime'

        # 记录策略切换
        if selected != self.current_strategy:
            self.switch_history.append({
                'timestamp': time.time(),
                'from': self.current_strategy,
                'to': selected,
                'cpu_usage': cpu_usage
            })
            print(f"[策略切换] {self.strategies[self.current_strategy]['name']} "
                  f"→ {self.strategies[selected]['name']} (CPU: {cpu_usage:.1f}%)")

        self.current_strategy = selected
        return selected

    def get_current_config(self) -> Dict[str, Any]:
        """
        获取当前策略的配置

        Returns:
            配置字典
        """
        strategy = self.select_strategy()
        config = self.strategies[strategy].copy()
        config['cpu_usage'] = self.cpu_monitor.get_avg_cpu_usage()
        return config

    def get_switch_statistics(self) -> Dict[str, Any]:
        """
        获取策略切换统计

        Returns:
            统计信息字典
        """
        if not self.switch_history:
            return {
                'total_switches': 0,
                'message': '尚未发生策略切换'
            }

        strategy_counts = {
            'high_quality': 0,
            'balanced': 0,
            'realtime': 0
        }

        for record in self.switch_history:
            strategy_counts[record['to']] += 1

        return {
            'total_switches': len(self.switch_history),
            'strategy_distribution': strategy_counts,
            'last_switch': self.switch_history[-1]
        }


# ==================== 测试用例 ====================
def main():
    """主测试函数"""
    print("=" * 60)
    print("增强版系统性能分析器测试")
    print("=" * 60)

    # 1. 创建CPU监控器
    cpu_monitor = CPUMonitor(window_size=10)
    cpu_monitor.start_monitoring(interval=0.3)

    # 2. 创建自适应调度器
    scheduler = AdaptiveInferenceScheduler(cpu_monitor)

    # 3. 模拟不同负载下的策略选择
    print("\n[模拟测试] 模拟不同CPU负载场景...\n")

    time.sleep(2)  # 等待监控器采集数据

    for i in range(5):
        config = scheduler.get_current_config()
        print(f"第 {i + 1} 次采样:")
        print(f"  当前CPU: {config['cpu_usage']:.1f}%")
        print(f"  选择策略: {config['name']}")
        print(f"  模型复杂度: {config['model_complexity']}")
        print(f"  目标FPS: {config['target_fps']}")
        print()
        time.sleep(1)

    # 4. 显示系统状态
    status = cpu_monitor.get_system_status()
    print("\n[系统状态]")
    for key, value in status.items():
        print(f"  {key}: {value}")

    # 5. 显示切换统计
    stats = scheduler.get_switch_statistics()
    print("\n[策略切换统计]")
    print(f"  总切换次数: {stats['total_switches']}")

    # 6. 停止监控
    cpu_monitor.stop_monitoring()

    print("\n✅ 测试完成！")


if __name__ == "__main__":
    main()