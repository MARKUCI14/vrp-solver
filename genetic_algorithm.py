import requests
import random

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
    distance_matrix = [[0]*n for _ in range(n)]
    for i in range(n):
        start = (locations[i]["latitude"], locations[i]["longitude"])
        for j in range(n):
            if i != j:
                end = (locations[j]["latitude"], locations[j]["longitude"])
                distance_matrix[i][j] = get_distance(start, end)
    return distance_matrix


# --- Fitness Calculation ---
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


# --- Initial Population ---
def generate_initial_population(pop_size, distance_matrix, packages, cars):
    package_dict = {pkg['id']: pkg for pkg in packages}
    package_ids = list(package_dict.keys())
    population = []

    for _ in range(pop_size):
        route = {}
        available_packages = package_ids.copy()
        sorted_cars = sorted(cars, key=lambda c: c['maxWeight'], reverse=True)

        for car in sorted_cars:
            car_route = []
            car_capacity = car['maxWeight']
            current_index = 0
            while available_packages and sum(package_dict[pkg]['weight'] for pkg in car_route) < car_capacity:
                closest_pkg = min(
                    available_packages,
                    key=lambda pkg: distance_matrix[current_index][package_ids.index(pkg)+1]
                )
                pkg_weight = package_dict[closest_pkg]['weight']
                if sum(package_dict[pkg]['weight'] for pkg in car_route) + pkg_weight <= car_capacity:
                    car_route.append(closest_pkg)
                    available_packages.remove(closest_pkg)
                    current_index = package_ids.index(closest_pkg) + 1
                else:
                    break
            route[car['id']] = car_route

        # Assign remaining packages randomly
        for pkg_id in available_packages:
            car_id = random.choice(list(route.keys()))
            route[car_id].append(pkg_id)

        population.append(route)

    return population

# --- Selection / Crossover / Mutation ---
def tournament_selection(population, distance_matrix, packages, cars):
    tournament_size = min(5, len(population))
    selected = random.sample(population, tournament_size)
    selected.sort(key=lambda r: calculate_fitness(r, distance_matrix, packages, cars))
    return selected[0]

def crossover(parent1, parent2, distance_matrix, packages, cars):
    package_ids = [pkg['id'] for pkg in packages]
    crossover_point = random.randint(1, len(package_ids)-1)
    child = {}
    for car_id in parent1:
        p1_route = parent1.get(car_id, [])
        p2_route = parent2.get(car_id, [])
        combined = list(dict.fromkeys(p1_route[:crossover_point] + p2_route[crossover_point:]))
        child[car_id] = combined
    return child

def mutate(route, distance_matrix, packages, cars):
    package_dict = {pkg['id']: pkg for pkg in packages}
    car_id = random.choice(list(route.keys()))
    car_route = route[car_id]
    if len(car_route) > 1:
        idx1, idx2 = random.sample(range(len(car_route)), 2)
        car_route[idx1], car_route[idx2] = car_route[idx2], car_route[idx1]
    total_weight = sum(package_dict[pkg_id]['weight'] for pkg_id in car_route)
    car_capacity = next(c['maxWeight'] for c in cars if c['id'] == car_id)
    if total_weight <= car_capacity:
        route[car_id] = car_route
    return route

def validate_route_capacity(route, packages, cars):
    package_dict = {pkg['id']: pkg for pkg in packages}
    for car_id, car_route in route.items():
        total_weight = sum(package_dict[pkg_id]['weight'] for pkg_id in car_route)
        car_capacity = next(c['maxWeight'] for c in cars if c['id'] == car_id)
        while total_weight > car_capacity and car_route:
            removed = car_route.pop()
            total_weight -= package_dict[removed]['weight']
    return route

# --- GA Execution ---
def genetic_algorithm(packages, cars, depot, pop_size=20, generations=50):
    distance_matrix = generate_distance_matrix(packages, depot)
    population = generate_initial_population(pop_size, distance_matrix, packages, cars)

    best_solution = None
    best_fitness = float('inf')

    for _ in range(generations):
        new_population = []
        for _ in range(pop_size):
            parent1 = tournament_selection(population, distance_matrix, packages, cars)
            parent2 = tournament_selection(population, distance_matrix, packages, cars)
            child = crossover(parent1, parent2, distance_matrix, packages, cars)
            if random.random() < 0.1:
                child = mutate(child, distance_matrix, packages, cars)
            child = validate_route_capacity(child, packages, cars)
            new_population.append(child)

        population = new_population
        candidate = min(population, key=lambda r: calculate_fitness(r, distance_matrix, packages, cars))
        candidate_fitness = calculate_fitness(candidate, distance_matrix, packages, cars)
        if candidate_fitness < best_fitness:
            best_solution = candidate
            best_fitness = candidate_fitness

    return best_solution, best_fitness
