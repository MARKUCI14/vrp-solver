import json
import random
import math
from plot import plot_route


# Function to read input data from a given JSON file
def read_input_data(filename):
    with open(filename) as f:
        data = json.load(f)
    return data['packages'], data['cars'], data['depot']


# Precompute the distance matrix (including depot and package locations)
def generate_distance_matrix(packages, depot):
    locations = [depot['depot_coordinates']] + [pkg['coordinates'] for pkg in packages]
    distance_matrix = {}

    for i, loc1 in enumerate(locations):
        distance_matrix[i] = {}
        for j, loc2 in enumerate(locations):
            if i != j:
                distance_matrix[i][j] = calculate_distance(loc1, loc2)
            else:
                distance_matrix[i][j] = 0

    return distance_matrix


# Function to calculate Euclidean distance
def calculate_distance(coord1, coord2):
    return math.sqrt((coord2[0] - coord1[0]) ** 2 + (coord2[1] - coord1[1]) ** 2)


# Calculate total distance and fuel consumption of a given route using the distance matrix
def calculate_fitness(route, distance_matrix, packages, cars):
    total_distance = 0
    total_fuel = 0
    total_weight = 0
    assigned_packages = set()

    for car_id, car_route in route.items():
        if not car_route:
            continue

        car = next(car for car in cars if car['car_id'] == car_id)
        car_capacity = car['max_supported_weight']
        car_fuel_consumption = car['fuel_consumption']

        # Calculate distance for the car's route
        current_location = 0  # Start from the depot (index 0 in distance_matrix)
        for i in range(len(car_route)):
            current_package = car_route[i]
            assigned_packages.add(current_package)
            if i == 0:
                total_distance += distance_matrix[0][current_package]
            else:
                total_distance += distance_matrix[car_route[i - 1]][current_package]

        # Calculate weight and fuel usage
        for package_id in car_route:
            total_weight += packages[package_id - 1]['weight']

        total_fuel += (total_distance / 100) * car_fuel_consumption

    # Penalize if not all packages are delivered
    if len(assigned_packages) != len(packages):
        total_distance += 10000  # Add a large penalty

    return total_distance + total_fuel


# Generate initial population of random solutions
def generate_initial_population(pop_size, distance_matrix, packages, cars):
    population = []

    for _ in range(pop_size):
        route = {car['car_id']: [] for car in cars}
        available_packages = set(range(1, len(packages) + 1))

        for car in cars:
            car_capacity = car['max_supported_weight']
            current_location = 0
            car_weight = 0

            while available_packages:
                closest_package = min(available_packages,
                                      key=lambda pkg_id: distance_matrix[current_location][pkg_id])
                package_weight = packages[closest_package - 1]['weight']

                if car_weight + package_weight <= car_capacity:
                    route[car['car_id']].append(closest_package)
                    available_packages.remove(closest_package)
                    car_weight += package_weight
                    current_location = closest_package
                else:
                    break

        population.append(route)

    return population


# Selection method (Tournament selection)
def tournament_selection(population, distance_matrix, packages, cars):
    tournament_size = 5
    selected = random.sample(population, tournament_size)
    selected = sorted(selected, key=lambda route: calculate_fitness(route, distance_matrix, packages, cars))
    return selected[0]


# Crossover operator (one-point crossover)
def crossover(parent1, parent2, cars, packages):
    child = {car['car_id']: [] for car in cars}

    for car_id in parent1.keys():
        if car_id in parent2:
            route1 = parent1[car_id]
            route2 = parent2[car_id]
            crossover_point = random.randint(0, len(route1))
            child[car_id] = route1[:crossover_point] + [pkg for pkg in route2 if pkg not in route1[:crossover_point]]

    # Ensure all packages are assigned to some car
    all_assigned = set(pkg for route in child.values() for pkg in route)
    unassigned_packages = set(range(1, len(packages) + 1)) - all_assigned
    if unassigned_packages:
        # Reassign unassigned packages to cars in a simple manner
        for pkg_id in unassigned_packages:
            car_id = random.choice(list(child.keys()))
            child[car_id].append(pkg_id)

    return child


# Mutation to transfer packages between cars or shuffle within a route
def mutate(route, packages, cars):
    car_ids = [car_id for car_id in route.keys() if route[car_id]]  # Only include cars with non-empty routes
    if len(car_ids) < 2:  # Check if there are at least two cars with packages
        return route  # If not, return the route unchanged

    if random.random() < 0.5:  # Swap between cars
        car1, car2 = random.sample(car_ids, 2)
        if route[car1] and route[car2]:
            pkg1 = random.choice(route[car1])
            pkg2 = random.choice(route[car2])
            route[car1].remove(pkg1)
            route[car2].remove(pkg2)
            route[car1].append(pkg2)
            route[car2].append(pkg1)
    else:  # Shuffle within a car
        car_id = random.choice(car_ids)
        if len(route[car_id]) > 1:
            random.shuffle(route[car_id])

    # Ensure all packages are assigned
    all_assigned = set(pkg for route_list in route.values() for pkg in route_list)
    unassigned_packages = set(range(1, len(packages) + 1)) - all_assigned
    if unassigned_packages:
        for pkg_id in unassigned_packages:
            car_id = random.choice(list(route.keys()))
            route[car_id].append(pkg_id)

    return route


# ACO pheromone update
def update_pheromones(pheromones, route, fitness):
    evaporation_rate = 0.5
    contribution = 1.0 / fitness

    for car_id, car_route in route.items():
        for i in range(len(car_route) - 1):
            pheromones[car_route[i]][car_route[i + 1]] *= (1 - evaporation_rate)
            pheromones[car_route[i]][car_route[i + 1]] += contribution

    return pheromones


# Ant Colony Optimization solution improvement
def aco_improvement(route, distance_matrix, pheromones):
    alpha = 1.0
    beta = 2.0
    improved_route = {car_id: [] for car_id in route.keys()}

    for car_id, car_route in route.items():
        if not car_route:
            continue

        current_location = 0
        remaining_packages = set(car_route)

        while remaining_packages:
            probabilities = []
            for pkg in remaining_packages:
                tau = pheromones[current_location][pkg]
                eta = 1.0 / (distance_matrix[current_location][pkg] + 1e-6)
                probabilities.append((pkg, (tau ** alpha) * (eta ** beta)))

            total_prob = sum(p[1] for p in probabilities)
            probabilities = [(pkg, prob / total_prob) for pkg, prob in probabilities]
            probabilities.sort(key=lambda x: x[1], reverse=True)

            next_package = probabilities[0][0]
            improved_route[car_id].append(next_package)
            remaining_packages.remove(next_package)
            current_location = next_package

    return improved_route


# Hybrid GA + ACO algorithm
def hybrid_ga_aco(file, pop_size, generations):
    # Read input data
    filename = "test/" + file + ".json"
    packages, cars, depot = read_input_data(filename)

    distance_matrix = generate_distance_matrix(packages, depot)
    pheromones = {i: {j: 1.0 for j in range(len(packages) + 1)} for i in range(len(packages) + 1)}

    population = generate_initial_population(pop_size, distance_matrix, packages, cars)
    best_fitness = float('inf')
    best_solution = None

    for generation in range(generations):
        new_population = []

        for _ in range(pop_size):
            parent1 = tournament_selection(population, distance_matrix, packages, cars)
            parent2 = tournament_selection(population, distance_matrix, packages, cars)
            child = crossover(parent1, parent2, cars, packages)

            if random.random() < 0.1:  # Mutation rate
                child = mutate(child, packages, cars)

            child = aco_improvement(child, distance_matrix, pheromones)
            new_population.append(child)

        population = new_population
        best_solution = min(population, key=lambda route: calculate_fitness(route, distance_matrix, packages, cars))
        best_fitness = calculate_fitness(best_solution, distance_matrix, packages, cars)

        pheromones = update_pheromones(pheromones, best_solution, best_fitness)

    output_file = "hybrid_ga_aco/" + file + ".out"

    # Save the best fitness and route to a file
    with open(output_file, 'w') as f:
        f.write(f"Best fitness: {best_fitness}\n")
        f.write(f"Best route: {best_solution}\n")

    # Plot the best route and save it as an image
    image_output = "hybrid_ga_aco/" + file + ".png"
    plot_route(best_solution, {"packages": packages, "cars": cars, "depot": depot}, save_as=image_output)
    print("Executed Hybrid GA + ACO for test " + file)


# Run the Hybrid GA + ACO with the specified file
def execute_hybrid_ga_aco(file, pop_size=50, generations=1000):
    hybrid_ga_aco(file, pop_size, generations)

