import threading
import os
import json
import time

from hybrid import hybrid_ga_aco
from genetic_algorithm import genetic_algorithm
from simulated_annealing import simulated_annealing
from particle_swarm import PSO

def execute_algorithm(name, func, results):
    start_time = time.time()
    try:
        solution, fitness = func()
        end_time = time.time()
        results[name] = {
            "algorithm": name,
            "bestRoute": solution,
            "fitness": fitness,
            "time": round(end_time - start_time, 4)
        }
    except Exception as e:
        results[name] = {
            "algorithm": name,
            "error": str(e)
        }

for i in range(1, 3):
    for _ in range(10):
        print(f"--- Running test case {i} ---")
        data = json.load(open(f"input/{i}.json"))

        depot = data['depot']
        packages = data['packages']
        cars = data['cars']
        algorithms = [
            ("Hybrid GA-ACO", lambda packages=packages, cars=cars, depot=depot:
             hybrid_ga_aco(packages, cars, depot)),

            ("GA", lambda packages=packages, cars=cars, depot=depot:
             genetic_algorithm(packages, cars, depot)),

            ("Simulated Annealing", lambda packages=packages, cars=cars, depot=depot:
             simulated_annealing(packages, cars, depot)),

            ("PSO", lambda packages=packages, cars=cars, depot=depot:
             PSO(packages, cars, depot).optimize())
        ]

        results = {}
        threads = []
        for name, func in algorithms:
            t = threading.Thread(target=execute_algorithm, name=name, args=(name, func, results))
            t.start()
            threads.append(t)

        for t in threads:
            t.join()

        for algo_name, res in results.items():
            if "error" in res:
                print(f"{algo_name} failed with error: {res['error']}")
            else:
                print(f"{algo_name}: {res['fitness']} {res['time']}")

        valid_results = [res for res in results.values() if "fitness" in res]
    
        best = min(valid_results, key=lambda x: x["fitness"])
        print(f"Best solution by {best['algorithm']}: {best['fitness']} in {best['time']}s\n")

