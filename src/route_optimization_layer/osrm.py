from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import requests


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_km = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(d_lon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return earth_radius_km * c


class OSRMClient:
    def __init__(self, base_url: Optional[str] = None, timeout_s: int = 10) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.timeout_s = timeout_s

    def build_distance_matrix(self, stops: list[dict]) -> list[list[float]]:
        if self.base_url:
            try:
                coordinates = ";".join(f"{stop['longitude']},{stop['latitude']}" for stop in stops)
                response = requests.get(
                    f"{self.base_url}/table/v1/driving/{coordinates}",
                    params={"annotations": "distance"},
                    timeout=self.timeout_s,
                )
                response.raise_for_status()
                distances = response.json()["distances"]
                return [[float(value or 0.0) / 1000.0 for value in row] for row in distances]
            except Exception:
                pass

        matrix = []
        for origin in stops:
            row = []
            for destination in stops:
                row.append(
                    haversine_km(
                        origin["latitude"],
                        origin["longitude"],
                        destination["latitude"],
                        destination["longitude"],
                    )
                )
            matrix.append(row)
        return matrix

    def resolve_route(self, stops: list[dict]) -> dict:
        if len(stops) < 2:
            return {"distance_km": 0.0, "geometry": [(stops[0]["latitude"], stops[0]["longitude"])] if stops else []}

        if self.base_url:
            try:
                coordinates = ";".join(f"{stop['longitude']},{stop['latitude']}" for stop in stops)
                response = requests.get(
                    f"{self.base_url}/route/v1/driving/{coordinates}",
                    params={"overview": "simplified", "geometries": "geojson"},
                    timeout=self.timeout_s,
                )
                response.raise_for_status()
                route = response.json()["routes"][0]
                geometry = [(coord[1], coord[0]) for coord in route["geometry"]["coordinates"]]
                return {
                    "distance_km": float(route["distance"]) / 1000.0,
                    "duration_min": float(route["duration"]) / 60.0,
                    "geometry": geometry,
                }
            except Exception:
                pass

        total_distance = 0.0
        geometry = []
        for idx in range(len(stops) - 1):
            a = stops[idx]
            b = stops[idx + 1]
            total_distance += haversine_km(a["latitude"], a["longitude"], b["latitude"], b["longitude"])
            geometry.append((a["latitude"], a["longitude"]))
        geometry.append((stops[-1]["latitude"], stops[-1]["longitude"]))
        return {
            "distance_km": total_distance,
            "duration_min": total_distance * 3.0,
            "geometry": geometry,
        }
