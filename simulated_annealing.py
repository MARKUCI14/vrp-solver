import requests
import random
import math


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
    distance_matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        start = (locations[i]["latitude"], locations[i]["longitude"])
        for j in range(n):
            if i != j:
                end = (locations[j]["latitude"], locations[j]["longitude"])
                distance_matrix[i][j] = get_distance(start, end)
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



# --- Initial Solution ---
def generate_initial_solution(packages, cars):
    package_ids = [pkg['id'] for pkg in packages]
    solution = {car['id']: [] for car in cars}

    # Randomly assign packages to cars
    for pkg_id in package_ids:
        car_id = random.choice(list(solution.keys()))
        solution[car_id].append(pkg_id)
    return solution


# --- Neighbor Function ---
def get_neighbor(route):
    new_route = {car_id: route_list.copy() for car_id, route_list in route.items()}
    car_ids = list(new_route.keys())
    car1, car2 = random.sample(car_ids, 2)
    if new_route[car1] and new_route[car2]:
        idx1 = random.randint(0, len(new_route[car1]) - 1)
        idx2 = random.randint(0, len(new_route[car2]) - 1)
        new_route[car1][idx1], new_route[car2][idx2] = new_route[car2][idx2], new_route[car1][idx1]
    return new_route


# --- Simulated Annealing ---
def simulated_annealing(packages, cars, depot, initial_temp=10000, cooling_rate=0.995, iterations=1000):
    distance_matrix = generate_distance_matrix(packages, depot)
    current_solution = generate_initial_solution(packages, cars)
    current_fitness = calculate_fitness(current_solution, distance_matrix, packages, cars)

    best_solution = current_solution
    best_fitness = current_fitness
    temp = initial_temp

    for _ in range(iterations):
        neighbor = get_neighbor(current_solution)
        neighbor_fitness = calculate_fitness(neighbor, distance_matrix, packages, cars)

        delta = neighbor_fitness - current_fitness
        if delta < 0 or random.random() < math.exp(-delta / temp):
            current_solution = neighbor
            current_fitness = neighbor_fitness

            if current_fitness < best_fitness:
                best_solution = current_solution
                best_fitness = current_fitness

        temp *= cooling_rate

    return best_solution, best_fitness
