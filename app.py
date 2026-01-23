import time
from flask import Flask, request, jsonify
from codecarbon import EmissionsTracker
import threading
import os
import signal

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


app = Flask(__name__)
@app.route('/api/solver', methods=['POST'])
def solve():
    data = request.get_json()
    print("Received data:", data)
    depot = data['depot']
    packages = data['packages']
    cars = data['cars']
    print('\n')
    algorithms = [
        ("Hybrid GA-ACO", lambda: hybrid_ga_aco(packages, cars, depot)),
        ("GA", lambda: genetic_algorithm(packages, cars, depot)),
        ("Simulated Annealing", lambda: simulated_annealing(packages, cars, depot)),
        ("PSO", lambda: PSO(packages, cars, depot).optimize())
    ]

    tracker = EmissionsTracker(
        project_name="vrp",
        output_dir="./metrics",
        measure_power_secs=5
    )
    tracker.start()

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
    if not valid_results:
        return jsonify({"error": "All algorithms failed"}), 500

    best = min(valid_results, key=lambda x: x["fitness"])
    print(f"Best solution by {best['algorithm']}: {best['fitness']} in {best['time']}s\n")

    tracker.stop()

    return jsonify(best), 200

def handle_exit(signum, frame):
    print("Shutting down gracefully...")
    os._exit(0)

if __name__ == '__main__':
    os.makedirs("results", exist_ok=True)
    os.makedirs("metrics", exist_ok=True) 
    app.run(host='0.0.0.0', port=5001)
