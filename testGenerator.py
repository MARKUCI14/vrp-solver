import os
import random
import json


def generate_test_case(num_packages=10, num_cars=3, depot_coords=(0, 0), max_weight=100, max_fuel=10):
    test_case = {}

    # Calculate the total weight capacity of all cars
    total_car_capacity = sum(random.randint(50, 350) for _ in range(num_cars))

    packages = []
    total_package_weight = 0
    for i in range(num_packages):
        weight = random.randint(1, max_weight)
        # Accumulate weight until we reach the total_car_capacity
        if total_package_weight + weight > total_car_capacity:
            weight = total_car_capacity - total_package_weight
        total_package_weight += weight

        coords = (random.randint(-100, 100), random.randint(-100, 100))
        packages.append({
            "package_id": i + 1,
            "weight": weight,
            "coordinates": coords
        })

    cars = []
    for i in range(num_cars):
        max_supported_weight = random.randint(50, 350)
        fuel_consumption = random.uniform(5, max_fuel)
        cars.append({
            "car_id": i + 1,
            "max_supported_weight": max_supported_weight,
            "fuel_consumption": fuel_consumption
        })

    depot = {
        "depot_coordinates": depot_coords
    }

    test_case["packages"] = packages
    test_case["cars"] = cars
    test_case["depot"] = depot

    return test_case


def generate_20_case():
    for i in range(20):
        num_packages = random.randint(10, 100)
        num_cars = random.randint(1, 20)
        depot_coords = (0, 0)
        test_case = generate_test_case(num_packages, num_cars, depot_coords)
        name = "vrp_" + str(i + 1) + ".json"
        save_test_case(test_case, "test/" + name)


def save_test_case(test_case, filename="test.json"):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w') as f:
        json.dump(test_case, f, indent=4)


# Example usage
num_packages = 10
num_cars = 5
depot_coords = (0, 0)  # Default depot coordinates at origin

