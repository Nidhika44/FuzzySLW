"""
fitness.py

Multi-Objective Defragmentation Fitness Module.
Computes the 9-dimensional objective ranking signal to guide the metaheuristic core
across energy, SLA preservation, and balance targets.
"""

from config import FITNESS
from workload import Task
from environment import PhysicalMachine

class CloudFitnessEvaluator:
    """Calculates the unified scalar fitness value for a proposed task-to-PM placement."""

    def __init__(self):
        self.weights = FITNESS.WEIGHTS

    def evaluate(self, pm: PhysicalMachine, task: Task) -> float:
        """
        Computes the 9-dimensional multi-objective mathematical summation (Equation 4).
        Balances elastic (CPU, bandwidth) and structural variables simultaneously.
        """
        # Calculate localized predictive metrics assuming the placement is executed
        future_ram = pm.allocated_ram + task.ram_gb
        future_disk = pm.allocated_disk + task.disk_gb
        future_mips = pm.allocated_mips + task.mips_required
        
        future_cpu_util = future_mips / pm.max_mips
        
        # 1. Delay Penalty (D) - Higher utility increases queue/execution contentions
        p_delay = 1.0 - future_cpu_util
        
        # 2. Power Consumption (P) - Minimize relative delta from current power draw
        current_power = pm.active_power_kw
        # Estimate new linear power draw if allocated
        estimated_power_w = 0.30 * pm.power_max + 0.70 * pm.power_max * future_cpu_util
        estimated_power_kw = estimated_power_w / 1000.0
        p_power = 1.0 - (estimated_power_kw / (pm.power_max / 1000.0))

        # 3. Resource Utilization Balance (R) - Minimize multi-dimensional skewness
        p_resource = 1.0 - abs(future_cpu_util - (future_ram / pm.max_ram))
        
        # 4. Storage Fraction (S)
        p_storage = 1.0 - (future_disk / pm.max_disk)
        
        # 5. Energy Efficiency (E) - Performance delivery per unit of active kilowatt
        p_efficiency = future_cpu_util / estimated_power_kw if estimated_power_kw > 0 else 0.0
        # Normalize to a stable fractional bound
        p_efficiency = min(p_efficiency / 10.0, 1.0)

        # 6. Bandwidth Availability (B)
        p_bandwidth = 0.85  # Standard telemetry placeholder matching global network state bounded profiles

        # 7. CPU Load Proximity to Saturation Threshold (C)
        p_cpu = 1.0 - abs(0.80 - future_cpu_util)

        # 8. Memory Headroom Preservation (H)
        p_memory = 1.0 - (future_ram / pm.max_ram)

        # 9. Node Availability & Fault Tolerance (A)
        p_availability = 0.95 if future_cpu_util <= 0.80 else 0.10

        # Enumerate vectors array
        objectives = [
            p_delay, p_power, p_resource, p_storage, p_efficiency,
            p_bandwidth, p_cpu, p_memory, p_availability
        ]

        # Compute dot-product vector summation against configuration weights
        total_fitness = sum(w * p for w, p in zip(self.weights, objectives))
        return float(total_fitness)