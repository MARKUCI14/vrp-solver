import random
from flask import Flask, request, jsonify
import threading

from hybrid import hybrid_ga_aco
from genetic_algorithm import genetic_algorithm
from simulated_annealing import simulated_annealing
from particle_swarm import PSO


def execute_algorithm(name, func, results):
    try:
        solution, fitness = func()
        results[name] = {
            "algorithm": name,
            "bestRoute": solution,
            "fitness": fitness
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
    depot = data['depot']
    packages = data['packages']
    cars = data['cars']

    algorithms = [
        ("Hybrid GA-ACO", lambda: hybrid_ga_aco(packages, cars, depot)),
        ("GA", lambda: genetic_algorithm(packages, cars, depot)),
        ("Simulated Annealing", lambda: simulated_annealing(packages, cars, depot)),
        ("PSO", lambda: PSO(packages, cars, depot).optimize())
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
            print(f"{algo_name}: {res['fitness']}")

    valid_results = [res for res in results.values() if "fitness" in res]
    if not valid_results:
        return jsonify({"error": "All algorithms failed"}), 500

    best = min(valid_results, key=lambda x: x["fitness"])

    return jsonify(best), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
