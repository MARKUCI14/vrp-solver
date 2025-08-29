import random
import numpy as np
from copy import deepcopy
import requests

# --- Distance Calculation ---
def get_distance(start, end):

    url = f"https://router.project-osrm.org/route/v1/driving/{start[0]},{start[1]};{end[0]},{end[1]}?geometries=geojson"
    response = requests.get(url)
    data = response.json()
    if "routes" in data and len(data["routes"]) > 0:
        return data["routes"][0]["distance"]
    else:
        return float('inf')

def generate_distance_matrix(packages, depot):
    locations = [depot] + packages
    n = len(locations)
    distance_matrix = np.zeros((n, n))
    for i in range(n):
        start = (locations[i]["latitude"], locations[i]["longitude"])
        for j in range(n):
            if i != j:
                end = (locations[j]["latitude"], locations[j]["longitude"])
                distance_matrix[i, j] = get_distance(start, end)
    return distance_matrix

# --- Fitness Function ---
def calculate_fitness(route, distance_matrix, packages, cars):
    # Map package id → package info
    package_dict = {pkg['id']: pkg for pkg in packages}
    # Map package id → index in distance_matrix (1-based, depot is 0)
    package_index = {pkg['id']: i + 1 for i, pkg in enumerate(packages)}

    total_distance = 0
    total_fuel = 0
    assigned_packages = set()

    for car_id, car_route in route.items():
        if not car_route:
            continue

        car = next(c for c in cars if c['id'] == car_id)
        car_capacity = car['maxWeight']
        car_fuel = car['consumption']

        route_distance = 0
        current_index = 0  # depot index

        for pkg_id in car_route:
            assigned_packages.add(pkg_id)
            pkg_idx = package_index[pkg_id]
            route_distance += distance_matrix[current_index][pkg_idx]
            current_index = pkg_idx

        # Add distance back to depot
        route_distance += distance_matrix[current_index][0]

        total_distance += route_distance
        total_weight = sum(package_dict[pkg_id]['weight'] for pkg_id in car_route)
        total_fuel += (route_distance / 100) * car_fuel

        # Overload penalty
        if total_weight > car_capacity:
            total_distance += 10000000000

    # Undelivered packages penalty
    if len(assigned_packages) != len(packages):
        total_distance += 10000000000

    return total_distance + total_fuel


# --- Random Solution ---
def create_random_solution(packages, cars):
    package_ids = [pkg['id'] for pkg in packages]
    solution = {car['id']: [] for car in cars}
    available_packages = package_ids.copy()

    # Random assignment respecting capacity
    for car in cars:
        car_capacity = car['maxWeight']
        car_route = []
        current_weight = 0
        while available_packages:
            pkg_id = random.choice(available_packages)
            pkg_weight = next(p['weight'] for p in packages if p['id'] == pkg_id)
            if current_weight + pkg_weight <= car_capacity:
                car_route.append(pkg_id)
                current_weight += pkg_weight
                available_packages.remove(pkg_id)
            else:
                break
        solution[car['id']] = car_route

    # Assign remaining packages randomly
    for pkg_id in available_packages:
        car_id = random.choice(list(solution.keys()))
        solution[car_id].append(pkg_id)

    return solution

# --- PSO Algorithm ---
class PSO:
    def __init__(self, packages, cars, depot, num_particles=30, iterations=100, w=0.5, c1=1.5, c2=1.5):
        self.packages = packages
        self.cars = cars
        self.depot = depot
        self.distance_matrix = generate_distance_matrix(self.packages, self.depot)
        self.num_particles = num_particles
        self.iterations = iterations
        self.w, self.c1, self.c2 = w, c1, c2

        self.particles = []
        self.global_best_position = None
        self.global_best_fitness = float('inf')
        self.initialize_particles()

    def initialize_particles(self):
        for _ in range(self.num_particles):
            position = create_random_solution(self.packages, self.cars)
            fitness = calculate_fitness(position, self.distance_matrix, self.packages, self.cars)
            particle = {
                'position': position,
                'fitness': fitness,
                'best_position': deepcopy(position),
                'best_fitness': fitness
            }
            self.particles.append(particle)
            if fitness < self.global_best_fitness:
                self.global_best_fitness = fitness
                self.global_best_position = deepcopy(position)

    def get_neighbor(self, solution):
        # Swap packages between two random cars
        neighbor = deepcopy(solution)
        car_ids = list(neighbor.keys())
        car1, car2 = random.sample(car_ids, 2)
        if neighbor[car1] and neighbor[car2]:
            idx1 = random.randint(0, len(neighbor[car1])-1)
            idx2 = random.randint(0, len(neighbor[car2])-1)
            neighbor[car1][idx1], neighbor[car2][idx2] = neighbor[car2][idx2], neighbor[car1][idx1]
        return neighbor

    def optimize(self):
        for _ in range(self.iterations):
            for particle in self.particles:
                # Generate neighbor as new position
                new_position = self.get_neighbor(particle['position'])
                new_fitness = calculate_fitness(new_position, self.distance_matrix, self.packages, self.cars)

                # Update personal best
                if new_fitness < particle['best_fitness']:
                    particle['best_position'] = deepcopy(new_position)
                    particle['best_fitness'] = new_fitness

                # Update global best
                if new_fitness < self.global_best_fitness:
                    self.global_best_position = deepcopy(new_position)
                    self.global_best_fitness = new_fitness

                # Move particle towards personal and global best (simplified discrete PSO)
                if random.random() < 0.5:
                    particle['position'] = deepcopy(particle['best_position'])
                else:
                    particle['position'] = deepcopy(self.global_best_position)

        return self.global_best_position, self.global_best_fitness
