import random
from flask import Flask, request, jsonify

from hybrid import hybrid_ga_aco
from genetic_algorithm import genetic_algorithm
from simulated_annealing import simulated_annealing
from particle_swarm import PSO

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

    # Pick one algorithm randomly
    chosen_name, chosen_func = random.choice(algorithms)
    solution, fitness = chosen_func()

    print(f"Chosen: {chosen_name}")
    print(f"Fitness: {fitness}")
    print(f"Solution: {solution}")

    return jsonify({
        "algorithm": chosen_name,
        "bestRoute": solution,
        "fitness": fitness
    }), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
