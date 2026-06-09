"""
workload.py

Generates mathematically rigorous task distributions.
Implements the Standardized Uniform Benchmark and the heavy-tailed 
Google Cluster Trace (2019) approximation.
"""

import numpy as np
from typing import List
from dataclasses import dataclass
from config import HARDWARE, TASK

@dataclass
class Task:
    """Represents a discrete microservice task request."""
    task_id: int
    ram_gb: float
    disk_gb: float
    mips_required: float
    length_mi: float = TASK.TASK_LENGTH_MI


class WorkloadGenerator:
    """Generates task populations based on defined statistical distributions."""

    def __init__(self, random_seed: int = 42):
        self.rng = np.random.default_rng(random_seed)
        
        # Max capacities used for normalization bounds
        self.max_pm_ram = max(HARDWARE.RAM_TIERS_GB)
        self.max_pm_disk = max(HARDWARE.DISK_TIERS_GB)

    def generate_uniform_benchmark(self, num_tasks: int) -> List[Task]:
        """
        Generates tasks uniformly sampled from [20%, 80%] of PM domain maxima.
        Simulates peak capacity stress testing.
        """
        tasks = []
        for i in range(num_tasks):
            ram = self.rng.uniform(
                TASK.RAM_MIN_PCT * self.max_pm_ram, 
                TASK.RAM_MAX_PCT * self.max_pm_ram
            )
            disk = self.rng.uniform(
                TASK.DISK_MIN_PCT * self.max_pm_disk, 
                TASK.DISK_MAX_PCT * self.max_pm_disk
            )
            mips = self.rng.choice(HARDWARE.MIPS_TIERS)
            
            tasks.append(Task(task_id=i, ram_gb=ram, disk_gb=disk, mips_required=mips))
            
        return tasks

    def generate_google_trace(self, num_tasks: int) -> List[Task]:
        """
        Generates heavy-tailed task requests approximating the Google Cluster Trace (2019).
        Normalized RAM follows LogNormal(ln(0.05), 0.6).
        """
        tasks = []
        mu = np.log(0.05)
        sigma = 0.6
        
        for i in range(num_tasks):
            # Generate log-normal fraction, clip to prevent impossible >1.0 requests
            ram_fraction = min(self.rng.lognormal(mean=mu, sigma=sigma), 1.0)
            ram = ram_fraction * self.max_pm_ram
            
            # Disk and MIPS maintain standard heterogeneity
            disk = self.rng.uniform(
                TASK.DISK_MIN_PCT * self.max_pm_disk, 
                TASK.DISK_MAX_PCT * self.max_pm_disk
            )
            mips = self.rng.choice(HARDWARE.MIPS_TIERS)
            
            tasks.append(Task(task_id=i, ram_gb=ram, disk_gb=disk, mips_required=mips))
            
        return tasks