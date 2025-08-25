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

    solutions = []

    best_solution_hybrid, fitness_hybrid = hybrid_ga_aco(packages, cars, depot)
    solutions.append(("Hybrid GA-ACO", best_solution_hybrid, fitness_hybrid))

    best_solution_ga, fitness_ga = genetic_algorithm(packages, cars, depot)
    solutions.append(("GA", best_solution_ga, fitness_ga))

    solution_sa, fitness_sa = simulated_annealing(packages, cars, depot)
    solutions.append(("Simulated Annealing", solution_sa, fitness_sa))

    pso = PSO(packages, cars, depot)
    best_solution_pso, fitness_pso = pso.optimize()
    solutions.append(("PSO", best_solution_pso, fitness_pso))

    bestAlgorithm, bestRoute, bestFitness = min(solutions, key=lambda x: x[2])

    print(bestAlgorithm)
    print(bestFitness)
    print(bestRoute)

    return jsonify({"bestRoute": bestRoute}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
