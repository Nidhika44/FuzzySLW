"""
run_experiments.py

Master Execution Script.
Orchestrates the 30-run statistical evaluation across the dual-dataset workloads
(Standardized Uniform Benchmark and Google Cluster Trace).
Outputs all results to a reproducible CSV format.
"""

import csv
import numpy as np
from pyspark import SparkContext, SparkConf
from config import ALGORITHM
from workload import WorkloadGenerator
from environment import Datacenter
from fuzzy_engine import FuzzyEngine
from fitness import CloudFitnessEvaluator
from algorithms.fuzzy_slw import FuzzySLWOptimizer
from algorithms.metaheuristics import SerialSLWO, FPA
from algorithms.drl_agents import DeepDQN, DeepA2C

def calculate_cslav(datacenter: Datacenter) -> float:
    """Computes the Composite SLA Violation (CSLAV) percentage."""
    overload_time = sum(1 for pm in datacenter.pms if pm.is_overloaded)
    total_active = sum(1 for pm in datacenter.pms if len(pm.hosted_tasks) > 0)
    
    slatah = (overload_time / total_active) if total_active > 0 else 0.0
    return slatah * 100.0

def main():
    # 1. Initialize Apache Spark
    conf = SparkConf().setAppName("FuzzySLW-Evaluation").setMaster(f"local[{ALGORITHM.SPARK_PARTITIONS}]")
    sc = SparkContext(conf=conf)
    sc.setLogLevel("ERROR")

    # 2. Setup Framework Components
    datacenter = Datacenter()
    fuzzy_filter = FuzzyEngine()
    fitness_eval = CloudFitnessEvaluator()
    
    # 3. Define Algorithms to Benchmark
    schedulers = {
        "Fuzzy-SLW": FuzzySLWOptimizer(sc, fitness_eval),
        "SLWO": SerialSLWO(fitness_eval),
        "FPA": FPA(fitness_eval),
        "Deep-DQN": DeepDQN(),
        "Deep-A2C": DeepA2C()
    }

    # 4. Define Evaluation Parameters
    workload_scales = [1000, 3000, 5000]
    datasets = ["Uniform", "GoogleTrace"]
    
    # Prepare CSV Output
    with open('simulation_results.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Dataset", "Algorithm", "Scale", "Run", "VM_Utilization_Pct", "Active_Power_kW", "CSLAV_Pct"])

        # ==========================================
        # 5. Master Simulation Loop
        # ==========================================
        for dataset in datasets:
            for scale in workload_scales:
                for alg_name, scheduler in schedulers.items():
                    print(f"Running {alg_name} on {dataset} with {scale} tasks...")
                    
                    vm_utils, powers, cslavs = [], [], []

                    for run in range(ALGORITHM.NUM_RUNS):
                        # Generate repeatable workloads based on the current seed
                        wl_gen = WorkloadGenerator(random_seed=42 + run)
                        tasks = wl_gen.generate_uniform_benchmark(scale) if dataset == "Uniform" else wl_gen.generate_google_trace(scale)
                        
                        datacenter.reset()
                        admitted_tasks = 0
                        
                        # Task placement phase
                        for task in tasks:
                            # Apply Fuzzy Pre-filter ONLY for Fuzzy-SLW
                            if alg_name == "Fuzzy-SLW":
                                candidate_pool = fuzzy_filter.filter_candidate_pool(task, datacenter.pms)
                            else:
                                candidate_pool = datacenter.pms
                                
                            best_pm = scheduler.optimize(task, candidate_pool)
                            if best_pm is not None:
                                best_pm.allocate(task)
                                admitted_tasks += 1

                        # Collect end-of-episode metrics
                        total_ram_allocated = sum(pm.allocated_ram for pm in datacenter.pms)
                        total_ram_capacity = sum(pm.max_ram for pm in datacenter.pms if len(pm.hosted_tasks) > 0)
                        
                        util_pct = (total_ram_allocated / total_ram_capacity * 100.0) if total_ram_capacity > 0 else 0.0
                        power_kw = datacenter.get_total_active_power()
                        cslav_pct = calculate_cslav(datacenter)

                        writer.writerow([dataset, alg_name, scale, run, round(util_pct, 2), round(power_kw, 2), round(cslav_pct, 2)])

    sc.stop()
    print("Simulation complete. Results written to simulation_results.csv")

if __name__ == "__main__":
    main()