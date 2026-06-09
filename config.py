"""
config.py

Centralized configuration module for the Fuzzy-SLW framework.
Contains all hyperparameters, hardware specifications, and simulation constraints
derived directly from the empirical setup (Table 3 and Section 4).
No magic numbers should be utilized outside of this file.
"""

from dataclasses import dataclass
from typing import List, Tuple

# ==========================================
# 1. PHYSICAL MACHINE (PM) SPECIFICATIONS
# ==========================================
@dataclass(frozen=True)
class HardwareConfig:
    NUM_PMS: int = 800
    
    # Capacity Tiers
    RAM_TIERS_GB: Tuple[float, ...] = (1024.0, 2048.0, 4096.0)
    DISK_TIERS_GB: Tuple[float, ...] = (10000.0, 15000.0, 20000.0)
    MIPS_TIERS: Tuple[float, ...] = (183.0, 367.0, 550.0)
    BANDWIDTH_GB: float = 1_000_000.0
    
    # Power Model Boundaries (Beloglazov Linear Model)
    POWER_MIN_W: float = 73.0
    POWER_MAX_W: float = 95.0
    RAM_ENERGY_MIN_W: float = 3.0
    RAM_ENERGY_MAX_W: float = 4.5
    STORAGE_ENERGY_MIN_W: float = 0.6
    STORAGE_ENERGY_MAX_W: float = 2.8

# ==========================================
# 2. TASK / WORKLOAD SPECIFICATIONS
# ==========================================
@dataclass(frozen=True)
class TaskConfig:
    # Standardized Uniform Benchmark Limits
    TASK_LENGTH_MI: float = 50.0
    SLA_DEADLINE_S: float = 0.500  # 500 ms SLA constraint
    
    # Uniform generation bounds (20% to 80% of max PM capacity)
    RAM_MIN_PCT: float = 0.20
    RAM_MAX_PCT: float = 0.80
    DISK_MIN_PCT: float = 0.20
    DISK_MAX_PCT: float = 0.80

# ==========================================
# 3. ALGORITHM HYPERPARAMETERS
# ==========================================
@dataclass(frozen=True)
class AlgorithmConfig:
    POPULATION_SIZE: int = 20
    MAX_ITERATIONS: int = 30
    SPARK_PARTITIONS: int = 4
    NUM_RUNS: int = 30  # Independent statistical seeds

# ==========================================
# 4. FUZZY PRE-FILTER CONFIGURATION
# ==========================================
@dataclass(frozen=True)
class FuzzyConfig:
    # Normalized Centers for Triangular MFs [Low, Medium, High]
    CENTERS: Tuple[float, float, float] = (0.25, 0.50, 1.00)
    HALF_WIDTH: float = 0.25
    
    # Output Singleton Weights for Defuzzification
    SINGLETON_WEIGHTS: Tuple[float, float, float] = (0.25, 0.50, 0.75)

# ==========================================
# 5. FITNESS & OBJECTIVE WEIGHTS
# ==========================================
@dataclass(frozen=True)
class FitnessConfig:
    # 9-Dimensional Multi-Objective Weights
    # (Delay, Power, Resource, Storage, Efficiency, Bandwidth, CPU, Memory, Availability)
    WEIGHTS: Tuple[float, float, float, float, float, float, float, float, float] = (
        0.12, 0.13, 0.13, 0.10, 0.13, 0.10, 0.11, 0.10, 0.08
    )

# ==========================================
# 6. SIMULATION PHYSICS & LIMITS
# ==========================================
@dataclass(frozen=True)
class PhysicsConfig:
    # Beloglazov Static Threshold
    CPU_OVERLOAD_THRESHOLD: float = 0.80
    
    # 10 Gbps ToR Network Assumption (s/GB)
    MIGRATION_LATENCY_PER_GB: float = 0.8


# Instantiate global configuration accessors
HARDWARE = HardwareConfig()
TASK = TaskConfig()
ALGORITHM = AlgorithmConfig()
FUZZY = FuzzyConfig()
FITNESS = FitnessConfig()
PHYSICS = PhysicsConfig()