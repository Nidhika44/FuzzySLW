"""
algorithms/fuzzy_slw.py

Parallel Spark Lion Whale Optimization (SLWO) Core.
Executes the population-based search over the fuzzy-filtered candidate space
using Apache Spark Resilient Distributed Datasets (RDDs) for sub-linear scalability.
"""

import numpy as np
from pyspark import SparkContext
from typing import List, Tuple, Optional
from config import ALGORITHM
from workload import Task
from environment import PhysicalMachine
from fitness import CloudFitnessEvaluator

class FuzzySLWOptimizer:
    """
    Spark-enabled metaheuristic core.
    Executes parallel bubble-net (Whale) and territory-search (Lion) steps.
    """

    def __init__(self, spark_context: SparkContext, fitness_evaluator: CloudFitnessEvaluator):
        self.sc = spark_context
        self.fitness = fitness_evaluator
        self.pop_size = ALGORITHM.POPULATION_SIZE
        self.max_iter = ALGORITHM.MAX_ITERATIONS
        self.num_partitions = ALGORITHM.SPARK_PARTITIONS
        self.rng = np.random.default_rng()

    def _partition_search_step(self, partition_population: List[int], global_best_idx: int, 
                               num_candidates: int, iteration: int) -> Tuple[int, float]:
        """
        Executes the Whale and Lion mathematical updates locally on a Spark worker node.
        Returns the best local candidate index and its fitness score.
        """
        best_local_idx = partition_population[0]
        best_local_fitness = -float('inf')
        
        a = 2.0 - iteration * (2.0 / self.max_iter) # Linear decrease for Whale exploration
        
        for i in range(len(partition_population)):
            current_idx = partition_population[i]
            
            # Stochastic trigger: 50% Whale (Exploration), 50% Lion (Exploitation)
            if self.rng.random() < 0.5:
                # Whale Spiral Bubble-net update
                distance = abs(global_best_idx - current_idx)
                # Simplified discrete mapping for position update
                step = int(distance * np.exp(1.0) * np.cos(2 * np.pi * self.rng.random()))
                new_idx = (global_best_idx + step) % num_candidates
            else:
                # Lion Territory refinement (Local search)
                step = self.rng.integers(-2, 3) # Search immediate neighbors in hardware tier
                new_idx = (current_idx + step) % num_candidates
                
            partition_population[i] = new_idx
            
            # Note: Fitness evaluation is deferred to the main loop to avoid passing 
            # the entire Datacenter state to workers, optimizing Spark serialization.
            
        return partition_population

    def optimize(self, task: Task, candidate_pool: List[PhysicalMachine]) -> Optional[PhysicalMachine]:
        """
        Runs the distributed optimization loop.
        Returns the single best PhysicalMachine for task placement.
        """
        num_candidates = len(candidate_pool)
        if num_candidates == 0:
            return None
        if num_candidates == 1:
            return candidate_pool[0]

        # Initialize population as random indices mapping to the filtered candidate pool
        population = self.rng.integers(0, num_candidates, size=self.pop_size).tolist()
        
        # Initial Global Best calculation
        fitness_scores = [self.fitness.evaluate(candidate_pool[idx], task) for idx in population]
        global_best_idx = population[np.argmax(fitness_scores)]
        global_best_fitness = max(fitness_scores)

        for t in range(self.max_iter):
            # 1. Distribute population across Spark RDD partitions
            rdd = self.sc.parallelize(population, self.num_partitions)
            
            # 2. Execute parallel Lion/Whale updates
            # mapPartitions processes the sub-population entirely within the worker memory
            updated_rdd = rdd.mapPartitions(
                lambda partition: [self._partition_search_step(list(partition), global_best_idx, num_candidates, t)]
            )
            
            # 3. Collect updated population back to driver
            updated_population_blocks = updated_rdd.collect()
            population = [idx for block in updated_population_blocks for idx in block]
            
            # 4. Evaluate fitness on driver and update global best
            fitness_scores = [self.fitness.evaluate(candidate_pool[idx], task) for idx in population]
            current_best_val = max(fitness_scores)
            
            if current_best_val > global_best_fitness:
                global_best_fitness = current_best_val
                global_best_idx = population[np.argmax(fitness_scores)]

        return candidate_pool[global_best_idx]