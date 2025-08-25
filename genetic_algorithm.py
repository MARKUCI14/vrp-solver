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


# Generate initial population of random solutions (distribute by proximity)
def generate_initial_population(pop_size, distance_matrix, packages, cars):
    population = []

    for _ in range(pop_size):
        route = {}
        assigned_packages = set()
        available_packages = list(range(1, len(packages) + 1))  # List of all available packages

        # Sort cars by their capacity (descending) to allocate the most capacity first
        sorted_cars = sorted(cars, key=lambda car: car['max_supported_weight'], reverse=True)

        # Distribute packages to cars based on proximity to the depot and each other
        for car in sorted_cars:
            if available_packages:
                car_route = []
                car_capacity = car['max_supported_weight']
                current_location = 0  # Start from the depot (index 0 in distance_matrix)

                # Assign packages to car based on closeness to current location and capacity limit
                while available_packages and sum(packages[pkg_id - 1]['weight'] for pkg_id in car_route) < car_capacity:
                    # Find the closest package to the current location
                    closest_package = min(available_packages, key=lambda pkg_id: distance_matrix[current_location][pkg_id])
                    package_weight = packages[closest_package - 1]['weight']
                    current_weight = sum(packages[pkg_id - 1]['weight'] for pkg_id in car_route)

                    # Ensure weight does not exceed car capacity
                    if current_weight + package_weight <= car_capacity:
                        car_route.append(closest_package)
                        assigned_packages.add(closest_package)
                        available_packages.remove(closest_package)
                        current_location = closest_package
                    else:
                        break

                route[car['car_id']] = car_route

        # If there are unassigned packages, assign them to any car
        for car_id in route:
            while available_packages:
                car_route = route[car_id]
                car_route.append(available_packages.pop())
                route[car_id] = car_route

        population.append(route)

    return population


# Selection method (Tournament selection)
def tournament_selection(population, distance_matrix, packages, cars):
    tournament_size = 5
    selected = random.sample(population, tournament_size)
    selected = sorted(selected, key=lambda route: calculate_fitness(route, distance_matrix, packages, cars))
    return selected[0]


# Crossover operator (one-point crossover)
def crossover(parent1, parent2, distance_matrix, packages, cars):
    crossover_point = random.randint(1, len(packages) - 1)
    child = {}

    assigned_packages = set()

    for car_id in parent1:
        parent1_route = parent1.get(car_id, [])  # Default to empty list if car_id is not in parent1
        parent2_route = parent2.get(car_id, [])  # Default to empty list if car_id is not in parent2

        # Crossover by combining parent1 and parent2
        child_route = parent1_route[:crossover_point] + parent2_route[crossover_point:]

        # Ensure no duplication of packages in the child route
        child_route = list(dict.fromkeys(child_route))  # Remove duplicates

        for package in child_route:
            assigned_packages.add(package)

        child[car_id] = child_route

    return child


# Mutation to swap two packages within the same car, ensuring no capacity violations
def mutate(route, distance_matrix, packages, cars):
    car_id = random.choice(list(route.keys()))
    car_route = route[car_id]

    if len(car_route) > 1:
        idx1, idx2 = random.sample(range(len(car_route)), 2)
        car_route[idx1], car_route[idx2] = car_route[idx2], car_route[idx1]

    # Ensure that the mutation does not cause a violation of car capacity
    total_weight = sum(packages[pkg_id - 1]['weight'] for pkg_id in car_route)
    car_capacity = next(car['max_supported_weight'] for car in cars if car['car_id'] == car_id)

    # If mutation violates the capacity, revert it
    if total_weight > car_capacity:
        return route

    # Remove duplicates after mutation
    route[car_id] = list(dict.fromkeys(car_route))  # Remove duplicates

    return route


# Ensure that the route does not violate the car capacities
def validate_route_capacity(route, packages, cars):
    for car_id, car_route in route.items():
        total_weight = sum(packages[pkg_id - 1]['weight'] for pkg_id in car_route)
        car_capacity = next(car['max_supported_weight'] for car in cars if car['car_id'] == car_id)

        if total_weight > car_capacity:
            # Correct the over capacity
            # print(f"Car {car_id} exceeds capacity! Adjusting route.")
            excess_weight = total_weight - car_capacity
            while excess_weight > 0 and car_route:
                removed_package = car_route.pop()
                excess_weight -= packages[removed_package - 1]['weight']
            # print(f"Adjusted route for Car {car_id}: {car_route}")

    return route


# Genetic Algorithm
def genetic_algorithm(file, pop_size, generations):
    # Read input data
    filename = "test/" + file + ".json"
    packages, cars, depot = read_input_data(filename)

    distance_matrix = generate_distance_matrix(packages, depot)
    population = generate_initial_population(pop_size, distance_matrix, packages, cars)

    best_fitness = float('inf')
    best_solution = None

    for generation in range(generations):
        new_population = []

        for _ in range(pop_size):
            parent1 = tournament_selection(population, distance_matrix, packages, cars)
            parent2 = tournament_selection(population, distance_matrix, packages, cars)
            child = crossover(parent1, parent2, distance_matrix, packages, cars)

            if random.random() < 0.1:  # Mutation rate
                child = mutate(child, distance_matrix, packages, cars)

            # Validate and adjust route to ensure no capacity violations
            child = validate_route_capacity(child, packages, cars)

            new_population.append(child)

        population = new_population
        best_solution = min(population, key=lambda route: calculate_fitness(route, distance_matrix, packages, cars))
        best_fitness = calculate_fitness(best_solution, distance_matrix, packages, cars)
        # print(f'Generation {generation}: Best fitness = {best_fitness}')

    output_file = "genetic_algorithm/" + file + ".out"

    # Save the best fitness and route to a file
    with open(output_file, 'w') as f:
        f.write(f"Best fitness: {best_fitness}\n")
        f.write(f"Best route: {best_solution}\n")

    # Plot the best route and save it as an image
    image_output = "genetic_algorithm/" + file + ".png"
    plot_route(best_solution, {"packages": packages, "cars": cars, "depot": depot}, save_as=image_output)
    print("Executed GA for test " + file)


# Run the GA with the specified file
def execute_ga(file, pop_size, generations):
    genetic_algorithm(file, pop_size, generations)

