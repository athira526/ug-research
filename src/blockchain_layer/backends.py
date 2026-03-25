from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.app_core import append_jsonl, ensure_runtime_paths, load_jsonl


class LocalLedgerBackend:
    def __init__(self, project_root: str | Path) -> None:
        self.paths = ensure_runtime_paths(project_root)
        self.ledger_path = self.paths.ledger_dir / "local_ledger.jsonl"

    def append_event(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        existing = load_jsonl(self.ledger_path)
        previous_hash = existing[-1]["hash"] if existing else "0" * 64
        event = {
            "index": len(existing),
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
            "previous_hash": previous_hash,
        }
        event["hash"] = hashlib.sha256(json.dumps(event, sort_keys=True).encode("utf-8")).hexdigest()
        append_jsonl(self.ledger_path, [event])
        return event

    def read_events(self) -> list[dict[str, Any]]:
        return load_jsonl(self.ledger_path)

    def stats(self) -> dict[str, Any]:
        events = self.read_events()
        counts = {}
        for event in events:
            counts[event["event_type"]] = counts.get(event["event_type"], 0) + 1
        return {
            "num_events": len(events),
            "event_counts": counts,
            "ledger_path": str(self.ledger_path.resolve()),
        }


class FabricLedgerBackend:
    def __init__(self, *args, **kwargs) -> None:
        self.config = {"args": args, "kwargs": kwargs}

    def append_event(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError(
            "Hyperledger Fabric integration requires external network configuration and credentials. "
            "The local prototype uses LocalLedgerBackend by default."
        )

    def read_events(self) -> list[dict[str, Any]]:
        return []

    def stats(self) -> dict[str, Any]:
        return {
            "num_events": 0,
            "event_counts": {},
            "mode": "fabric_stub",
        }
