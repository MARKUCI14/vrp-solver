import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


def plot_route(best_route, data, save_as):
    packages = data['packages']
    cars = data['cars']
    depot = data['depot']

    depot_x, depot_y = depot['depot_coordinates']
    plt.scatter(depot_x, depot_y, c='red', marker='x', label="Depot")

    for package in packages:
        package_x, package_y = package['coordinates']
        plt.scatter(package_x, package_y, c='blue',
                    label=f"Package {package['package_id']}" if package['package_id'] == 1 else "")
        plt.text(package_x, package_y, f"  {package['package_id']}", fontsize=12, ha='left', color='black')

    for car_id, deliveries in best_route.items():
        car = cars[car_id - 1]
        car_x, car_y = depot_x, depot_y
        route_x, route_y = [car_x], [car_y]

        for package_id in deliveries:
            package = next(p for p in packages if p['package_id'] == package_id)
            package_x, package_y = package['coordinates']
            route_x.append(package_x)
            route_y.append(package_y)
            car_x, car_y = package_x, package_y

        route_x.append(depot_x)
        route_y.append(depot_y)

        plt.plot(route_x, route_y, label=f"Car {car_id}", marker='o', markersize=4)

    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title('Best Routes for Vehicle Routing Problem (VRP)')
    # plt.legend()
    plt.grid(True)

    # Save the plot as an image
    plt.savefig(save_as, format='png')
    plt.clf()
    # Optionally, show the plot
    # plt.show()
