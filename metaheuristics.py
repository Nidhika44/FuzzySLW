"""
algorithms/metaheuristics.py

Baseline Optimization Algorithms.
Contains the serial implementations of legacy scattering algorithms (FPA)
and modern consolidation heuristics (Firefly, SLWO, WOA-MFO) for benchmarking.
"""

import numpy as np
from typing import List, Optional
from config import ALGORITHM
from workload import Task
from environment import PhysicalMachine
from fitness import CloudFitnessEvaluator

class BaselineOptimizer:
    """Abstract base class for all serial metaheuristic baselines."""
    def __init__(self, fitness_evaluator: CloudFitnessEvaluator):
        self.fitness = fitness_evaluator
        self.pop_size = ALGORITHM.POPULATION_SIZE
        self.max_iter = ALGORITHM.MAX_ITERATIONS
        self.rng = np.random.default_rng()

    def optimize(self, task: Task, pm_pool: List[PhysicalMachine]) -> Optional[PhysicalMachine]:
        raise NotImplementedError("Subclasses must implement the optimize method.")


class SerialSLWO(BaselineOptimizer):
    """
    Serial implementation of SLWO (Variant A in the Ablation Study).
    Lacks the Spark distribution and the Fuzzy Pre-Filter.
    """
    def optimize(self, task: Task, pm_pool: List[PhysicalMachine]) -> Optional[PhysicalMachine]:
        valid_pms = [pm for pm in pm_pool if pm.can_host(task)]
        num_candidates = len(valid_pms)
        if num_candidates == 0: return None
        
        population = self.rng.integers(0, num_candidates, size=self.pop_size)
        global_best_idx = population[0]
        global_best_fitness = -float('inf')

        for t in range(self.max_iter):
            for i in range(self.pop_size):
                # Stochastic trigger: 50% Whale, 50% Lion
                if self.rng.random() < 0.5:
                    distance = abs(global_best_idx - population[i])
                    step = int(distance * np.cos(2 * np.pi * self.rng.random()))
                    population[i] = (global_best_idx + step) % num_candidates
                else:
                    step = self.rng.integers(-2, 3)
                    population[i] = (population[i] + step) % num_candidates
                    
                # Serial fitness bottleneck (executes sequentially)
                fit_val = self.fitness.evaluate(valid_pms[population[i]], task)
                if fit_val > global_best_fitness:
                    global_best_fitness = fit_val
                    global_best_idx = population[i]

        return valid_pms[global_best_idx]


class FPA(BaselineOptimizer):
    """
    Flower Pollination Algorithm (Load-Scattering Baseline).
    Uses Lévy flights for global pollination without strong consolidation pressure.
    """
    def optimize(self, task: Task, pm_pool: List[PhysicalMachine]) -> Optional[PhysicalMachine]:
        valid_pms = [pm for pm in pm_pool if pm.can_host(task)]
        num_candidates = len(valid_pms)
        if num_candidates == 0: return None
        
        population = self.rng.integers(0, num_candidates, size=self.pop_size)
        global_best_idx = population[0]
        global_best_fitness = -float('inf')
        
        p_switch = 0.8  # Switch probability between global and local pollination

        for t in range(self.max_iter):
            for i in range(self.pop_size):
                if self.rng.random() < p_switch:
                    # Global pollination using Lévy flight approximation
                    levy_step = int(self.rng.standard_cauchy() * 5) 
                    population[i] = (global_best_idx + levy_step) % num_candidates
                else:
                    # Local pollination
                    j, k = self.rng.choice(self.pop_size, 2, replace=False)
                    step = int(self.rng.random() * (population[j] - population[k]))
                    population[i] = (population[i] + step) % num_candidates
                    
                fit_val = self.fitness.evaluate(valid_pms[population[i]], task)
                if fit_val > global_best_fitness:
                    global_best_fitness = fit_val
                    global_best_idx = population[i]

        return valid_pms[global_best_idx]