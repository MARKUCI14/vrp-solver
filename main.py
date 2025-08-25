from genetic_algorithm import execute_ga
from hybrid import execute_hybrid_ga_aco
from particle_swarm import execute_pso
from simulated_annealing import execute_sa
import ast


def extract_fitness_and_route(filename):
    """Extract the fitness value and best route from the output file."""
    with open(filename, "r") as file:
        lines = file.readlines()
        fitness = None

        for line in lines:
            # Extract fitness value
            if line.startswith("Best fitness:"):
                fitness = float(line.split(":")[1].strip())

        return fitness


def run():
    for i in range(20):
        execute_ga("vrp_" + str(i + 1), pop_size=50, generations=1000)
        execute_hybrid_ga_aco("vrp_" + str(i + 1), pop_size=50, generations=100)
        execute_pso("vrp_" + str(i + 1), num_particles=30, num_iterations=100, w=0.5, c1=1.5, c2=1.5)
        execute_sa("vrp_" + str(i + 1), initial_temp=1500, final_temp=0.1, iterations=2000)
        print()

run()

genetic_fitness = []
pso_fitness = []
hybrid_fitness = []
sa_fitness = []

genetic_routes = []
pso_routes = []
hybrid_routes = []
sa_routes = []

for i in range(20):
    filename1 = "genetic_algorithm/vrp_" + str(i + 1) + ".out"
    filename2 = "particle_swarm/vrp_" + str(i + 1) + ".out"
    filename3 = "hybrid_ga_aco/vrp_" + str(i + 1) + ".out"
    filename4 = "simulated_annealing/vrp_" + str(i + 1) + ".out"

    f1 = extract_fitness_and_route(filename1)
    f2 = extract_fitness_and_route(filename2)
    f3 = extract_fitness_and_route(filename3)
    f4 = extract_fitness_and_route(filename4)

    genetic_fitness.append(f1)
    pso_fitness.append(f2)
    hybrid_fitness.append(f3)
    sa_fitness.append(f4)

cnt_sa = 0
cnt_ga = 0
cnt_ga_aco = 0
cnt_pso = 0

for i in range(20):
    # Print the fitness for each algorithm
    print(f"Iteration {i + 1}:")
    print(f"Genetic Algorithm Fitness: {genetic_fitness[i]}")
    print(f"PSO Fitness: {pso_fitness[i]}")
    print(f"Hybrid GA-ACO Fitness: {hybrid_fitness[i]}")
    print(f"Simulated Annealing Fitness: {sa_fitness[i]}")

    # Find the best fitness in this iteration
    best_fitness = min(genetic_fitness[i], pso_fitness[i], hybrid_fitness[i], sa_fitness[i])
    if best_fitness == genetic_fitness[i]:
        cnt_ga += 1
        print("Best Fitness Algorithm: Genetic Algorithm")
    elif best_fitness == pso_fitness[i]:
        cnt_pso += 1
        print("Best Fitness Algorithm: PSO")
    elif best_fitness == hybrid_fitness[i]:
        cnt_ga_aco += 1
        print("Best Fitness Algorithm: Hybrid GA-ACO")
    elif best_fitness == sa_fitness[i]:
        cnt_sa += 1
        print("Best Fitness Algorithm: Simulated Annealing")

    print()


print("Statistics:")
print("Genetic Algorithm: " + str(cnt_ga))
print("PSO: " + str(cnt_pso))
print("Hybrid GA-ACO: " + str(cnt_ga_aco))
print("Simulated Annealing: " + str(cnt_sa))


