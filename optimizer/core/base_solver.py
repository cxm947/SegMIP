#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
optimizer/core/base_solver.py
求解器抽象基类（增强版）
- 统一结果字典构造
- 内置计时与异常兜底
- 提供 evaluate_full() 获取更丰富评估信息
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple
import logging
import time


class BaseSolver(ABC):
    """求解器抽象基类"""

    def __init__(self, problem):
        """
        Args:
            problem: HoneypotOptimizationProblem 实例
        """
        self.problem = problem
        self.logger = logging.getLogger(self.__class__.__name__)

    # --------- 子类必须实现 ---------
    @abstractmethod
    def solve(self) -> Dict[str, Any]:
        """
        求解方法 - 子类必须实现

        Returns 标准字段：
        {
            'success': bool,           # 是否求解成功
            'algorithm': str,          # 算法名称（小写，下划线风格）
            'solution': List[int],     # 最优解（节点ID列表，建议int列表）
            'objective_value': float,  # 目标函数值（总风险降低）
            'final_risk_pct': float,   # 风险降低百分比（如可获得）
            'solve_time': float,       # 求解时间（秒）
            'statistics': Dict,        # 算法统计信息
            'error': str,              # 错误信息（失败时）
        }
        """
        raise NotImplementedError

    # --------- 公共工具方法（子类可用） ---------
    def validate_solution(self, solution: List[int]) -> Tuple[bool, str]:
        """验证解的可行性"""
        return self.problem.check_constraints(solution)

    def evaluate_solution(self, solution: List[int]) -> float:
        """评估解的**数值目标**（总风险降低）"""
        return self.problem.objective_function(solution)

    def evaluate_full(self, solution: List[int]) -> Dict[str, Any]:
        """
        评估解的**完整信息**：
        返回 {'success', 'objective_value', 'final_risk_pct', 'raw'}
        """
        return self.problem.evaluate(solution)

    def get_algorithm_name(self) -> str:
        """获取算法名称（标准化：类名转小写+去掉'solver'）"""
        return self.__class__.__name__.lower().replace('solver', '')

    def log_solution_info(self, solution: List[int], objective_value: float) -> None:
        """打印解的简要信息（调试/本地跑用）"""
        if solution:
            is_valid, msg = self.validate_solution(solution)
            print(f"解: {solution}")
            print(f"目标值: {objective_value:.6f}")
            print(f"约束检查: {'✅' if is_valid else '❌'} {msg}")
        else:
            print("空解")

    # --------- 统一的结果封装 ---------
    def _result_success(
        self,
        solution: List[int],
        objective_value: float,
        solve_time: float,
        final_risk_pct: float | None = None,
        statistics: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        return {
            'success': True,
            'algorithm': self.get_algorithm_name(),
            'solution': [int(x) for x in solution],
            'objective_value': float(objective_value),
            'final_risk_pct': float(final_risk_pct) if final_risk_pct is not None else 0.0,
            'solve_time': float(solve_time),
            'statistics': statistics or {},
        }

    def _result_failure(
        self,
        error: str,
        solve_time: float = 0.0,
        statistics: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        return {
            'success': False,
            'algorithm': self.get_algorithm_name(),
            'solution': [],
            'objective_value': -1e18,
            'final_risk_pct': 0.0,
            'solve_time': float(solve_time),
            'statistics': statistics or {},
            'error': str(error),
        }

    # --------- 安全执行包装（可选给子类用） ---------
    def _run_safely(self, fn, *args, **kwargs) -> Dict[str, Any]:
        """
        为简单求解器提供的执行包装：计时 + 异常兜底 + 标准结果。
        子类可以：
          return self._run_safely(self._solve_impl)
        然后把主要逻辑写在 _solve_impl 里。
        """
        t0 = time.time()
        try:
            result = fn(*args, **kwargs)  # 期望返回 result_success/_result_failure 之一
            if not isinstance(result, dict) or 'success' not in result:
                # 子类若直接返回了 (solution, obj, pct, stats) 也帮忙封装下
                try:
                    solution, obj, pct, stats = result  # type: ignore
                    return self._result_success(solution, obj, time.time() - t0, pct, stats)
                except Exception:
                    return self._result_failure("invalid solver return format", time.time() - t0)
            return result
        except Exception as e:
            self.logger.exception(f"{self.get_algorithm_name()} failed with exception")
            return self._result_failure(str(e), time.time() - t0)
