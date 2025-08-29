import random
import requests

# --- Distance Calculation (OSRM API) ---
def get_distance(start, end):
    url = f"https://router.project-osrm.org/route/v1/driving/{start[0]},{start[1]};{end[0]},{end[1]}?geometries=geojson"
    response = requests.get(url)
    data = response.json()
    if "routes" in data and len(data["routes"]) > 0:
        return data["routes"][0]["distance"]
    return float("inf")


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
    package_ids = [pkg['id'] for pkg in packages]

    population = []
    for _ in range(pop_size):
        route = {car['id']: [] for car in cars}
        available_packages = package_ids.copy()
        sorted_cars = sorted(cars, key=lambda c: c['maxWeight'], reverse=True)

        for car in sorted_cars:
            car_route = []
            car_capacity = car['maxWeight']
            current_index = 0

            while available_packages:
                closest_pkg = min(
                    available_packages,
                    key=lambda pkg_id: distance_matrix[current_index][package_ids.index(pkg_id)+1]
                )
                pkg_weight = package_dict[closest_pkg]['weight']
                if sum(package_dict[p]['weight'] for p in car_route) + pkg_weight <= car_capacity:
                    car_route.append(closest_pkg)
                    available_packages.remove(closest_pkg)
                    current_index = package_ids.index(closest_pkg) + 1
                else:
                    break
            route[car['id']] = car_route

        # assign remaining packages randomly
        for pkg_id in available_packages:
            car_id = random.choice(list(route.keys()))
            route[car_id].append(pkg_id)

        population.append(route)
    return population


# --- Selection / Crossover / Mutation ---
def tournament_selection(population, distance_matrix, packages, cars):
    tournament_size = min(5, len(population))
    selected = random.sample(population, tournament_size)
    return min(selected, key=lambda r: calculate_fitness(r, distance_matrix, packages, cars))


def crossover(parent1, parent2, cars, packages):
    package_ids = [pkg['id'] for pkg in packages]
    child = {car['id']: [] for car in cars}
    for car_id in parent1.keys():
        r1 = parent1[car_id]
        r2 = parent2.get(car_id, [])
        if r1 and r2:
            cp = random.randint(0, len(r1))
            child[car_id] = r1[:cp] + [p for p in r2 if p not in r1[:cp]]
    # assign unassigned packages
    all_assigned = set(pkg for r in child.values() for pkg in r)
    unassigned = set(package_ids) - all_assigned
    for pkg in unassigned:
        car_id = random.choice(list(child.keys()))
        child[car_id].append(pkg)
    return child


def mutate(route, packages, cars):
    package_ids = [pkg['id'] for pkg in packages]
    car_ids = [cid for cid in route.keys() if route[cid]]
    if not car_ids:
        return route
    if random.random() < 0.5 and len(car_ids) >= 2:
        car1, car2 = random.sample(car_ids, 2)
        if route[car1] and route[car2]:
            p1 = random.choice(route[car1])
            p2 = random.choice(route[car2])
            route[car1].remove(p1)
            route[car2].remove(p2)
            route[car1].append(p2)
            route[car2].append(p1)
    else:
        car_id = random.choice(car_ids)
        if len(route[car_id]) > 1:
            random.shuffle(route[car_id])
    return route


# --- ACO ---
def update_pheromones(pheromones, route, fitness, packages):
    package_ids = [pkg['id'] for pkg in packages]
    evaporation = 0.5
    contribution = 1.0 / fitness
    for car_route in route.values():
        current = 0  # start at depot
        for pkg_id in car_route:
            pkg_index = package_ids.index(pkg_id) + 1
            pheromones[current][pkg_index] *= (1-evaporation)
            pheromones[current][pkg_index] += contribution
            current = pkg_index
    return pheromones


def aco_improvement(route, distance_matrix, pheromones, packages):
    alpha, beta = 1.0, 2.0
    improved = {cid: [] for cid in route.keys()}
    package_ids = [pkg['id'] for pkg in packages]

    for cid, car_route in route.items():
        if not car_route:
            continue
        current = 0  # depot index
        remaining = set(car_route)
        while remaining:
            probs = []
            for pkg_id in remaining:
                pkg_index = package_ids.index(pkg_id) + 1
                tau = pheromones[current][pkg_index]
                eta = 1.0 / (distance_matrix[current][pkg_index] + 1e-6)
                probs.append((pkg_id, (tau**alpha)*(eta**beta)))
            total = sum(p[1] for p in probs)
            probs = [(pkg, p/total) for pkg, p in probs]
            probs.sort(key=lambda x: x[1], reverse=True)
            next_pkg = probs[0][0]
            improved[cid].append(next_pkg)
            remaining.remove(next_pkg)
            current = package_ids.index(next_pkg) + 1
    return improved


# --- Hybrid GA + ACO ---
def hybrid_ga_aco(packages, cars, depot, pop_size=50, generations=100):
    distance_matrix = generate_distance_matrix(packages, depot)
    package_ids = [pkg['id'] for pkg in packages]
    n = len(packages)
    # pheromones indexed by distance-matrix indices (0=depot, 1..n=packages)
    pheromones = {i: {j: 1.0 for j in range(n+1)} for i in range(n+1)}

    population = generate_initial_population(pop_size, distance_matrix, packages, cars)
    best_solution = None
    best_fitness = float("inf")

    for _ in range(generations):
        new_population = []
        for _ in range(pop_size):
            p1 = tournament_selection(population, distance_matrix, packages, cars)
            p2 = tournament_selection(population, distance_matrix, packages, cars)
            child = crossover(p1, p2, cars, packages)
            if random.random() < 0.1:
                child = mutate(child, packages, cars)
            child = aco_improvement(child, distance_matrix, pheromones, packages)
            new_population.append(child)

        population = new_population
        candidate = min(population, key=lambda r: calculate_fitness(r, distance_matrix, packages, cars))
        cand_fit = calculate_fitness(candidate, distance_matrix, packages, cars)
        if cand_fit < best_fitness:
            best_solution, best_fitness = candidate, cand_fit
        pheromones = update_pheromones(pheromones, best_solution, best_fitness, packages)

    return best_solution, best_fitness
