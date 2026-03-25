from __future__ import annotations

from pathlib import Path
from typing import Any

from .backends import FabricLedgerBackend, LocalLedgerBackend


class WasteLedgerService:
    def __init__(self, project_root: str | Path, backend: str = "local") -> None:
        if backend == "fabric":
            self.backend = FabricLedgerBackend(project_root)
        else:
            self.backend = LocalLedgerBackend(project_root)

    def log_detection(self, record: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "detection_id": record["detection_id"],
            "bin_id": record["bin_id"],
            "predicted_label": record["predicted_label"],
            "confidence": record["confidence"],
            "latitude": record["latitude"],
            "longitude": record["longitude"],
            "status": record.get("status", "detected"),
        }
        return self.backend.append_event("detection_logged", payload)

    def log_collection_scheduled(self, route_record: dict[str, Any]) -> dict[str, Any]:
        return self.backend.append_event("collection_scheduled", route_record)

    def log_vehicle_dispatched(self, route_record: dict[str, Any]) -> dict[str, Any]:
        return self.backend.append_event("vehicle_dispatched", route_record)

    def log_waste_collected(self, collection_record: dict[str, Any]) -> dict[str, Any]:
        return self.backend.append_event("waste_collected", collection_record)

    def log_facility_received(self, facility_record: dict[str, Any]) -> dict[str, Any]:
        return self.backend.append_event("facility_received", facility_record)

    def log_disposed_or_recycled(self, disposal_record: dict[str, Any]) -> dict[str, Any]:
        return self.backend.append_event("disposed_or_recycled", disposal_record)

    def list_events(self) -> list[dict[str, Any]]:
        return self.backend.read_events()

    def stats(self) -> dict[str, Any]:
        return self.backend.stats()
