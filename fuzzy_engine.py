"""
fuzzy_engine.py

Mamdani Fuzzy Inference Pre-Filter Module.
Classifies and prunes the physical machine search space down to high-relevance,
hardware-tier-compatible candidate pools using linear triangular arithmetic.
"""

import numpy as np
from typing import List, Dict
from config import FUZZY, HARDWARE
from workload import Task
from environment import PhysicalMachine

class FuzzyEngine:
    """
    Implements the 4-stage Mamdani Fuzzy Rule-Based System (FRBS):
    Fuzzification, Rule Evaluation, Aggregation, and Centroid Defuzzification.
    """

    def __init__(self):
        self.centers = FUZZY.CENTERS
        self.w = FUZZY.HALF_WIDTH
        self.weights = FUZZY.SINGLETON_WEIGHTS
        
        # Max boundaries for scaling normalized inputs [0, 1]
        self.max_ram = max(HARDWARE.RAM_TIERS_GB)
        self.max_disk = max(HARDWARE.DISK_TIERS_GB)

    def _triangular_mf(self, x: float, center: float) -> float:
        """Calculates the Mamdani triangular membership degree (Equation 1)."""
        return float(max(0.0, 1.0 - abs(x - center) / self.w))

    def _get_membership_degrees(self, normalized_val: float) -> Dict[str, float]:
        """Maps a normalized scalar input to Low, Medium, High linguistic terms."""
        return {
            "Low": self._triangular_mf(normalized_val, self.centers[0]),
            "Medium": self._triangular_mf(normalized_val, self.centers[1]),
            "High": self._triangular_mf(normalized_val, self.centers[2])
        }

    def _compute_rad(self, mu: Dict[str, float]) -> float:
        """Computes Resource Allocation Decision (RAD) via centroid defuzzification (Equation 2)."""
        numerator = (self.weights[0] * mu["Low"] + 
                     self.weights[1] * mu["Medium"] + 
                     self.weights[2] * mu["High"])
        denominator = mu["Low"] + mu["Medium"] + mu["High"]
        
        return numerator / denominator if denominator > 0.0 else 0.0

    def get_pm_score(self, pm: PhysicalMachine) -> float:
        """Computes the static average membership value 'n' for a Physical Machine (Equation 3)."""
        norm_ram = pm.max_ram / self.max_ram
        norm_disk = pm.max_disk / self.max_disk
        
        mu_ram = self._get_membership_degrees(norm_ram)
        mu_disk = self._get_membership_degrees(norm_disk)
        
        rad_ram = self._compute_compute_rad = self._compute_rad(mu_ram)
        rad_disk = self._compute_rad(mu_disk)
        
        return (rad_ram + rad_disk) / 2.0

    def filter_candidate_pool(self, task: Task, pm_pool: List[PhysicalMachine]) -> List[PhysicalMachine]:
        """
        Applies Rules 1-4 (Table 1) to select an optimal, tier-matched candidate pool.
        Prunes the search landscape by ~66.6% down to valid targets.
        """
        # Map incoming task demands to calculate its target execution tier rule boundary
        norm_task_ram = task.ram_gb / self.max_ram
        norm_task_disk = task.disk_gb / self.max_disk
        
        task_n = (self._compute_rad(self._get_membership_degrees(norm_task_ram)) + 
                  self._compute_rad(self._get_membership_degrees(norm_task_disk))) / 2.0

        filtered_candidates = []
        for pm in pm_pool:
            # Skip instantly if the space-shared capacity bounds cannot accommodate the task
            if not pm.can_host(task):
                continue
                
            pm_n = self.get_pm_score(pm)
            
            # Evaluate Monotone Rule Mapping boundaries (Table 1)
            is_matched = False
            if 0.00 <= task_n < 0.25 and 0.00 <= pm_n < 0.25:    # Rule 1
                is_matched = True
            elif 0.25 <= task_n < 0.50 and 0.25 <= pm_n < 0.50:  # Rule 2
                is_matched = True
            elif 0.50 <= task_n < 0.75 and 0.50 <= pm_n < 0.75:  # Rule 3
                is_matched = True
            elif 0.75 <= task_n <= 1.00 and 0.75 <= pm_n <= 1.00: # Rule 4
                is_matched = True
                
            if is_matched:
                filtered_candidates.append(pm)
                
        # Graceful fallback: if tier constraints are too rigid under high load, return all valid PMs
        return filtered_candidates if filtered_candidates else [pm for pm in pm_pool if pm.can_host(task)]