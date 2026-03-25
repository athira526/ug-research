from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.app_core import ensure_runtime_paths
from src.blockchain_layer import WasteLedgerService

from .osrm import OSRMClient
from .priority import score_priorities


def _aggregate_confirmed_bins(df: pd.DataFrame) -> pd.DataFrame:
    confirmed = df[df["confirmed_for_routing"] == True].copy()
    if confirmed.empty:
        return confirmed
    grouped = (
        confirmed.groupby("bin_id", as_index=False)
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            predicted_label=("predicted_label", lambda values: values.mode().iloc[0]),
            confidence=("confidence", "max"),
            estimated_weight_kg=("estimated_weight_kg", "sum"),
            estimated_fill_level=("estimated_fill_level", "max"),
            num_detections=("detection_id", "count"),
        )
    )
    max_weight = max(float(grouped["estimated_weight_kg"].max()), 1.0)
    grouped["priority_target"] = (
        0.5 * grouped["estimated_fill_level"].astype(float)
        + 0.3 * grouped["confidence"].astype(float)
        + 0.2 * (grouped["estimated_weight_kg"].astype(float) / max_weight)
    )
    return grouped


def _solve_cvrp(
    stops: list[dict],
    distance_matrix_km: list[list[float]],
    vehicle_count: int,
    vehicle_capacity_kg: float,
) -> list[list[int]]:
    try:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except ImportError:
        return _solve_greedy_fallback(stops, vehicle_count=vehicle_count, vehicle_capacity_kg=vehicle_capacity_kg)

    data = {
        "distance_matrix": [[int(distance * 1000) for distance in row] for row in distance_matrix_km],
        "demands": [0] + [int(round(stop["estimated_weight_kg"] * 1000)) for stop in stops[1:]],
        "vehicle_capacities": [int(round(vehicle_capacity_kg * 1000))] * vehicle_count,
        "num_vehicles": vehicle_count,
        "depot": 0,
    }

    manager = pywrapcp.RoutingIndexManager(
        len(data["distance_matrix"]), data["num_vehicles"], data["depot"]
    )
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return data["distance_matrix"][from_node][to_node]

    transit_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_index)

    def demand_callback(from_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        return data["demands"][from_node]

    demand_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_index,
        0,
        data["vehicle_capacities"],
        True,
        "Capacity",
    )

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_parameters.time_limit.seconds = 5

    solution = routing.SolveWithParameters(search_parameters)
    if solution is None:
        return []

    routes = []
    for vehicle_id in range(data["num_vehicles"]):
        index = routing.Start(vehicle_id)
        route = []
        while not routing.IsEnd(index):
            route.append(manager.IndexToNode(index))
            index = solution.Value(routing.NextVar(index))
        route.append(manager.IndexToNode(index))
        if len(route) > 2:
            routes.append(route)
    return routes


def _solve_greedy_fallback(stops: list[dict], vehicle_count: int, vehicle_capacity_kg: float) -> list[list[int]]:
    if len(stops) <= 1:
        return []

    customer_indices = list(range(1, len(stops)))
    customer_indices.sort(key=lambda idx: stops[idx].get("priority_score", 0.0), reverse=True)

    routes = []
    cursor = 0
    for _vehicle_id in range(vehicle_count):
        remaining_capacity = float(vehicle_capacity_kg)
        route = [0]
        while cursor < len(customer_indices):
            idx = customer_indices[cursor]
            demand = float(stops[idx].get("estimated_weight_kg", 0.0))
            if demand <= remaining_capacity or len(route) == 1:
                route.append(idx)
                remaining_capacity -= demand
                cursor += 1
            else:
                break
        route.append(0)
        if len(route) > 2:
            routes.append(route)

    while cursor < len(customer_indices):
        if not routes:
            routes.append([0, customer_indices[cursor], 0])
        else:
            routes[-1].insert(-1, customer_indices[cursor])
        cursor += 1

    return routes


def plan_routes(
    project_root: str | Path,
    routed_metadata_csv: str | Path,
    vehicle_count: int = 3,
    vehicle_capacity_kg: float = 25.0,
    depot_latitude: float = 12.9716,
    depot_longitude: float = 77.5946,
    osrm_base_url: str | None = None,
    ledger_backend: str = "local",
) -> dict[str, str]:
    runtime_paths = ensure_runtime_paths(project_root)
    routed = pd.read_csv(routed_metadata_csv)
    aggregated = _aggregate_confirmed_bins(routed)
    if aggregated.empty:
        raise ValueError("No high-confidence confirmed detections are available for route planning.")

    prioritized = score_priorities(aggregated)
    client = OSRMClient(base_url=osrm_base_url)

    depot = {
        "bin_id": "DEPOT",
        "latitude": float(depot_latitude),
        "longitude": float(depot_longitude),
        "estimated_weight_kg": 0.0,
        "priority_score": 0.0,
    }
    stop_records = [depot] + prioritized.to_dict(orient="records")
    distance_matrix = client.build_distance_matrix(stop_records)
    routes = _solve_cvrp(
        stops=stop_records,
        distance_matrix_km=distance_matrix,
        vehicle_count=vehicle_count,
        vehicle_capacity_kg=vehicle_capacity_kg,
    )

    route_payloads = []
    total_distance_km = 0.0
    for vehicle_id, route in enumerate(routes, start=1):
        ordered_stops = [stop_records[index] for index in route]
        resolved = client.resolve_route(ordered_stops)
        total_distance_km += float(resolved["distance_km"])
        route_payloads.append(
            {
                "vehicle_id": f"VEH-{vehicle_id:02d}",
                "stop_bin_ids": [stop.get("bin_id", "DEPOT") for stop in ordered_stops],
                "priority_sum": float(sum(stop.get("priority_score", 0.0) for stop in ordered_stops)),
                "estimated_load_kg": float(sum(stop.get("estimated_weight_kg", 0.0) for stop in ordered_stops)),
                "distance_km": float(resolved["distance_km"]),
                "duration_min": float(resolved.get("duration_min", 0.0)),
                "geometry": resolved["geometry"],
            }
        )

    collection_rate = float(len(prioritized) / max(len(aggregated), 1))
    estimated_cost = round(total_distance_km * 18.0 + sum(item["estimated_load_kg"] for item in route_payloads) * 1.5, 2)
    summary = {
        "num_candidate_bins": int(len(aggregated)),
        "num_routed_bins": int(sum(max(len(route["stop_bin_ids"]) - 2, 0) for route in route_payloads)),
        "num_routes": int(len(route_payloads)),
        "total_distance_km": float(total_distance_km),
        "estimated_cost": float(estimated_cost),
        "collection_rate": collection_rate,
        "vehicle_capacity_kg": float(vehicle_capacity_kg),
    }

    prioritized_path = runtime_paths.routes_dir / "prioritized_bins.csv"
    routes_path = runtime_paths.routes_dir / "planned_routes.json"
    summary_path = runtime_paths.routes_dir / "route_summary.json"
    prioritized.to_csv(prioritized_path, index=False)
    routes_path.write_text(json.dumps(route_payloads, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ledger = WasteLedgerService(project_root, backend=ledger_backend)
    for route_payload in route_payloads:
        ledger.log_collection_scheduled(route_payload)
        ledger.log_vehicle_dispatched(route_payload)

    return {
        "prioritized_bins_csv": str(prioritized_path.resolve()),
        "planned_routes_json": str(routes_path.resolve()),
        "route_summary_json": str(summary_path.resolve()),
    }
