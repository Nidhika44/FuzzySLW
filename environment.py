"""
environment.py

Strict space-shared discrete-event physics engine.
Enforces rigid hardware boundaries to prevent the time-shared 
oversubscription artifacts commonly found in legacy simulators.
"""

from typing import List, Optional
from config import HARDWARE, PHYSICS
from workload import Task

class PhysicalMachine:
    """
    Represents a space-shared physical server.
    Enforces strict RAM and Disk capacity boundaries.
    """

    def __init__(self, pm_id: int, ram_gb: float, disk_gb: float, mips: float, power_max: float):
        self.pm_id = pm_id
        
        # Absolute Hardware Capacities
        self.max_ram = ram_gb
        self.max_disk = disk_gb
        self.max_mips = mips
        self.power_max = power_max
        
        # Dynamic State Variables
        self.allocated_ram = 0.0
        self.allocated_disk = 0.0
        self.allocated_mips = 0.0
        self.hosted_tasks: List[Task] = []

    def can_host(self, task: Task) -> bool:
        """
        Evaluates space-shared physical constraints.
        Returns False instantly if non-compressible boundaries are breached.
        """
        if self.allocated_ram + task.ram_gb > self.max_ram:
            return False
        if self.allocated_disk + task.disk_gb > self.max_disk:
            return False
        if self.allocated_mips + task.mips_required > self.max_mips:
            return False
        return True

    def allocate(self, task: Task) -> bool:
        """Assigns a task to the PM if physical constraints permit."""
        if not self.can_host(task):
            return False
            
        self.allocated_ram += task.ram_gb
        self.allocated_disk += task.disk_gb
        self.allocated_mips += task.mips_required
        self.hosted_tasks.append(task)
        return True

    def deallocate(self, task_id: int) -> None:
        """Removes a task and frees up rigid space-shared resources."""
        for task in self.hosted_tasks:
            if task.task_id == task_id:
                self.allocated_ram -= task.ram_gb
                self.allocated_disk -= task.disk_gb
                self.allocated_mips -= task.mips_required
                self.hosted_tasks.remove(task)
                break

    @property
    def cpu_utilization(self) -> float:
        """Returns CPU utilization fraction [0, 1]."""
        return self.allocated_mips / self.max_mips if self.max_mips > 0 else 0.0

    @property
    def is_overloaded(self) -> bool:
        """Checks if PM exceeds the Beloglazov static threshold."""
        return self.cpu_utilization > PHYSICS.CPU_OVERLOAD_THRESHOLD

    @property
    def active_power_kw(self) -> float:
        """
        Computes power draw using the Beloglazov linear power model.
        Returns 0.0 if the machine is completely idle (shut down).
        """
        if not self.hosted_tasks:
            return 0.0
        # P(u) = 0.3 * P_max + 0.7 * P_max * utilization
        power_w = 0.30 * self.power_max + 0.70 * self.power_max * self.cpu_utilization
        return power_w / 1000.0  # Convert to kW


class Datacenter:
    """Manages the cluster of heterogeneous Physical Machines."""

    def __init__(self):
        self.pms: List[PhysicalMachine] = []
        self._initialize_heterogeneous_cluster()

    def _initialize_heterogeneous_cluster(self) -> None:
        """Instantiates 800 PMs evenly distributed across the 3 hardware tiers."""
        num_tiers = len(HARDWARE.RAM_TIERS_GB)
        pms_per_tier = HARDWARE.NUM_PMS // num_tiers
        
        pm_id = 0
        for tier_idx in range(num_tiers):
            ram = HARDWARE.RAM_TIERS_GB[tier_idx]
            disk = HARDWARE.DISK_TIERS_GB[tier_idx]
            mips = HARDWARE.MIPS_TIERS[tier_idx]
            
            # Interpolate power max between min (73W) and max (95W) based on tier
            power_max = HARDWARE.POWER_MIN_W + (tier_idx * (HARDWARE.POWER_MAX_W - HARDWARE.POWER_MIN_W) / (num_tiers - 1))
            
            for _ in range(pms_per_tier):
                self.pms.append(PhysicalMachine(pm_id, ram, disk, mips, power_max))
                pm_id += 1

    def get_total_active_power(self) -> float:
        """Returns total cluster power draw in kW."""
        return sum(pm.active_power_kw for pm in self.pms)
        
    def reset(self) -> None:
        """Clears all tasks to prepare for a new independent simulation run."""
        self.pms.clear()
        self._initialize_heterogeneous_cluster()