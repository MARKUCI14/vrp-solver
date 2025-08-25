import json
import random
import numpy as np
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from plot import plot_route


# Function to read input data from a given JSON file
def read_input_data(filename):
    with open(filename) as f:
        data = json.load(f)
    return data['packages'], data['cars'], data['depot']


# Precompute the distance matrix (including depot and package locations)
def generate_distance_matrix(packages, depot):
    locations = [depot['depot_coordinates']] + [pkg['coordinates'] for pkg in packages]
    distance_matrix = np.zeros((len(locations), len(locations)))

    for i, loc1 in enumerate(locations):
        for j, loc2 in enumerate(locations):
            if i != j:
                distance_matrix[i, j] = calculate_distance(loc1, loc2)

    return distance_matrix


# Function to calculate Euclidean distance
def calculate_distance(coord1, coord2):
    return np.sqrt((coord2[0] - coord1[0]) ** 2 + (coord2[1] - coord1[1]) ** 2)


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
                total_distance += distance_matrix[0, current_package]
            else:
                total_distance += distance_matrix[car_route[i - 1], current_package]

        # Calculate weight and fuel usage
        for package_id in car_route:
            total_weight += packages[package_id - 1]['weight']

        total_fuel += (total_distance / 100) * car_fuel_consumption

    # Penalize if not all packages are delivered
    if len(assigned_packages) != len(packages):
        total_distance += 10000  # Add a large penalty

    return total_distance + total_fuel


# PSO Class
class PSO:
    def __init__(self, num_particles, num_iterations, w, c1, c2, packages, cars, distance_matrix):
        self.num_particles = num_particles
        self.num_iterations = num_iterations
        self.w = w  # Inertia weight
        self.c1 = c1  # Cognitive weight
        self.c2 = c2  # Social weight
        self.packages = packages
        self.cars = cars
        self.distance_matrix = distance_matrix
        self.particles = self.initialize_particles()
        self.global_best_position = None
        self.global_best_fitness = float('inf')

    def initialize_particles(self):
        particles = []
        for _ in range(self.num_particles):
            particle = self.create_random_solution()
            fitness = calculate_fitness(particle, self.distance_matrix, self.packages, self.cars)
            particles.append({
                'position': particle,
                'fitness': fitness,
                'velocity': self.initialize_velocity(),
                'best_position': particle,
                'best_fitness': fitness
            })
        return particles

    def initialize_velocity(self):
        velocity = {car['car_id']: np.random.uniform(-1, 1, len(self.packages)) for car in self.cars}
        return velocity

    def create_random_solution(self):
        solution = {}
        available_packages = set(range(1, len(self.packages) + 1))  # Track available packages as a set
        assigned_packages = set()  # To track assigned packages globally

        # Assign packages to cars
        for car in self.cars:
            car_capacity = car['max_supported_weight']
            assigned_packages_car = []  # Track assigned packages for this car
            total_weight = 0

            while available_packages and total_weight < car_capacity:
                # Randomly select a package from the available ones
                package_id = random.choice(list(available_packages))  # Convert to list to sample
                package_weight = self.packages[package_id - 1]['weight']

                # If the package can fit in the car, assign it
                if total_weight + package_weight <= car_capacity:
                    assigned_packages_car.append(package_id)
                    total_weight += package_weight
                    assigned_packages.add(package_id)  # Mark this package as assigned
                    available_packages.remove(package_id)  # Remove from available packages
                else:
                    # If the package doesn't fit, skip it and try again
                    break

            # Store the assigned packages for this car
            solution[car['car_id']] = assigned_packages_car

        # After all cars have been assigned packages, check if all packages are delivered
        if len(assigned_packages) != len(self.packages):
            # If some packages are not assigned, reassign them randomly
            remaining_packages = list(set(range(1, len(self.packages) + 1)) - assigned_packages)
            for package_id in remaining_packages:
                # Randomly assign remaining packages to any car with available capacity
                for car in self.cars:
                    car_capacity = car['max_supported_weight']
                    if sum(self.packages[pid - 1]['weight'] for pid in solution[car['car_id']]) < car_capacity:
                        solution[car['car_id']].append(package_id)
                        assigned_packages.add(package_id)
                        break

        return solution

    def update_velocity(self, particle, global_best_position):
        for car_id in particle['velocity']:
            if car_id in global_best_position:
                for i in range(len(particle['velocity'][car_id])):
                    if i < len(particle['position'][car_id]) and i < len(global_best_position[car_id]):
                        cognitive_component = self.c1 * random.random() * (
                                particle['best_position'][car_id][i] - particle['position'][car_id][i])
                        social_component = self.c2 * random.random() * (
                                global_best_position[car_id][i] - particle['position'][car_id][i])
                        particle['velocity'][car_id][i] = self.w * particle['velocity'][car_id][
                            i] + cognitive_component + social_component

    def update_position(self, particle):
        for car_id in particle['position']:
            for i in range(len(particle['position'][car_id])):
                particle['position'][car_id][i] = int(particle['position'][car_id][i] + particle['velocity'][car_id][i])
                if particle['position'][car_id][i] < 1:
                    particle['position'][car_id][i] = 1
                if particle['position'][car_id][i] > len(self.packages):
                    particle['position'][car_id][i] = len(self.packages)

    def optimize(self):
        with ThreadPoolExecutor() as executor:
            for _ in range(self.num_iterations):
                futures = []
                for particle in self.particles:
                    futures.append(executor.submit(self.evaluate_fitness, particle))

                for future in futures:
                    future.result()  # Ensure completion

                for particle in self.particles:
                    self.update_velocity(particle, self.global_best_position)
                    self.update_position(particle)

        return self.global_best_position, self.global_best_fitness

    def evaluate_fitness(self, particle):
        fitness = calculate_fitness(particle['position'], self.distance_matrix, self.packages, self.cars)
        if fitness < particle['best_fitness']:
            particle['best_fitness'] = fitness
            particle['best_position'] = deepcopy(particle['position'])

        if fitness < self.global_best_fitness:
            self.global_best_fitness = fitness
            self.global_best_position = deepcopy(particle['position'])


# Main function to load data and run the optimization
def main(file, num_particles=30, num_iterations=100, w=0.5, c1=1.5, c2=1.5):
    filename = "test/" + file + ".json"
    packages, cars, depot = read_input_data(filename)
    distance_matrix = generate_distance_matrix(packages, depot)

    # Initialize PSO and optimize
    pso = PSO(num_particles, num_iterations, w, c1, c2, packages, cars, distance_matrix)
    best_position, best_fitness = pso.optimize()

    output_file = "particle_swarm/" + file + ".out"

    # Save the best fitness and route to a file
    with open(output_file, 'w') as f:
        f.write(f"Best fitness: {best_fitness}\n")
        f.write(f"Best route: {best_position}\n")

    image_output = "particle_swarm/" + file + ".png"
    plot_route(best_position, {"cars": cars, "depot": depot, "packages": packages}, image_output)
    print("Executed PSO for test " + file)


def execute_pso(file, num_particles, num_iterations, w, c1, c2):
    main(file, num_particles, num_iterations, w, c1, c2)


