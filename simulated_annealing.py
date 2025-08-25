import random
import math
import json
import numpy as np
import copy
from plot import plot_route


# Read the input data from JSON file
def load_input(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data


# Calculate Euclidean distance between two points
def euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


# Calculate total distance (fitness) of a given solution
def calculate_fitness(route, distance_matrix, packages, cars):
    total_distance = 0
    total_fuel = 0
    total_weight = 0
    assigned_packages = set()

    for car_id, car_route in route.items():
        if not car_route:
            continue

        # Debugging line to check the car_id being used

        # Find the car dictionary using car_id
        car = next((car for car in cars if car['car_id'] == car_id), None)

        if car is None:
            continue  # Skip this car if no match is found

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


# Temperature schedule for simulated annealing
def temperature_schedule(initial_temp, final_temp, iteration):
    return initial_temp * (final_temp / initial_temp) ** (iteration / 1000)


# Function to generate an initial random solution (simple random assignment of packages to cars)
def generate_initial_solution(packages, cars):
    car_routes = {car['car_id']: [] for car in cars}
    random.shuffle(packages)

    for i, package in enumerate(packages):
        car_id = random.choice([car['car_id'] for car in cars])
        car_routes[car_id].append(package['package_id'])

    return car_routes


# Function to swap two packages between two cars in the route (a simple mutation)
def mutate_solution(solution, packages, cars):
    car_ids = list(solution.keys())
    car1_id, car2_id = random.sample(car_ids, 2)
    if solution[car1_id] and solution[car2_id]:
        package1 = random.choice(solution[car1_id])
        package2 = random.choice(solution[car2_id])
        solution[car1_id].remove(package1)
        solution[car2_id].remove(package2)
        solution[car1_id].append(package2)
        solution[car2_id].append(package1)
    return solution


# Simulated Annealing algorithm with added parameters
def simulated_annealing(packages, cars, depot, initial_temp=1000, final_temp=1, iterations=1000):
    # Calculate distance matrix (example: Euclidean distance between points)
    distance_matrix = [[0] * (len(packages) + 1) for _ in range(len(packages) + 1)]
    for i in range(len(packages)):
        for j in range(len(packages)):
            if i != j:
                dist = math.sqrt((packages[i]['coordinates'][0] - packages[j]['coordinates'][0]) ** 2 +
                                 (packages[i]['coordinates'][1] - packages[j]['coordinates'][1]) ** 2)
                distance_matrix[i + 1][j + 1] = dist
    for i in range(len(packages)):
        depot_distance = math.sqrt((packages[i]['coordinates'][0] - depot['depot_coordinates'][0]) ** 2 +
                                   (packages[i]['coordinates'][1] - depot['depot_coordinates'][1]) ** 2)
        distance_matrix[0][i + 1] = depot_distance
        distance_matrix[i + 1][0] = depot_distance

    # Initial solution
    current_solution = generate_initial_solution(packages, cars)
    current_fitness = calculate_fitness(current_solution, distance_matrix, packages, cars)

    # Initial temperature and cooling schedule
    temperature = initial_temp
    best_solution = copy.deepcopy(current_solution)
    best_fitness = current_fitness

    # Simulated Annealing process
    for i in range(iterations):
        # Create a neighboring solution by mutation
        new_solution = mutate_solution(copy.deepcopy(current_solution), packages, cars)
        new_fitness = calculate_fitness(new_solution, distance_matrix, packages, cars)

        # Calculate the change in fitness
        fitness_change = new_fitness - current_fitness

        # Acceptance criteria (Metropolis criterion)
        if fitness_change < 0 or random.random() < math.exp(-fitness_change / temperature):
            current_solution = new_solution
            current_fitness = new_fitness

        # Update the best solution found
        if current_fitness < best_fitness:
            best_solution = copy.deepcopy(current_solution)
            best_fitness = current_fitness

        # Decrease the temperature
        temperature = temperature_schedule(initial_temp, final_temp, i)

    return best_solution, best_fitness


# Main function to run the algorithm
def execute_sa(file, initial_temp=1500, final_temp=0.1, iterations=2000):
    # Load the input data
    filename = "test/" + file + ".json"
    data = load_input(filename)

    # Extract data
    packages = data['packages']
    cars = data['cars']
    depot = data['depot']

    # Run Simulated Annealing
    best_solution, best_fitness = simulated_annealing(packages, cars, depot, initial_temp, final_temp, iterations)

    output_file = "simulated_annealing/" + file + ".out"

    # Save the best fitness and route to a file
    with open(output_file, 'w') as f:
        f.write(f"Best fitness: {best_fitness}\n")
        f.write(f"Best route: {best_solution}\n")

    image_output = "simulated_annealing/" + file + ".png"
    plot_route(best_solution, {"cars": cars, "depot": data["depot"], "packages": packages}, image_output)
    print("Executed SA for test " + file)

