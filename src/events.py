from dataclasses import dataclass, asdict
from typing import Dict, Tuple

@dataclass
class Event:
    timestamp_s: float
    track_id: int
    zone_id: str
    event_type: str
    dwell_s: float
    confidence: float

    def to_dict(self):
        return asdict(self)

class ZoneEventEngine:
    def __init__(self, dwell_threshold: float, deep_dwell_threshold: float):
        self.dwell_threshold = dwell_threshold
        self.deep_dwell_threshold = deep_dwell_threshold
        self.entered: Dict[Tuple[int, str], float] = {}
        self.emitted_dwell = set()
        self.emitted_deep = set()

    def update(self, timestamp_s: float, track_id: int, zone_id: str, inside: bool):
        key = (track_id, zone_id)
        out = []

        if inside:
            if key not in self.entered:
                self.entered[key] = timestamp_s
                out.append(Event(timestamp_s, track_id, zone_id, "EXPOSED", 0.0, 1.0))
                out.append(Event(timestamp_s, track_id, zone_id, "APPROACHED", 0.0, 0.85))

            dwell = max(0.0, timestamp_s - self.entered[key])

            if dwell >= self.dwell_threshold and key not in self.emitted_dwell:
                self.emitted_dwell.add(key)
                out.append(Event(timestamp_s, track_id, zone_id, "DWELL", dwell, 0.95))
                out.append(Event(timestamp_s, track_id, zone_id, "INTERACTED_PROXY", dwell, 0.60))

            if dwell >= self.deep_dwell_threshold and key not in self.emitted_deep:
                self.emitted_deep.add(key)
                out.append(Event(timestamp_s, track_id, zone_id, "DEEP_DWELL", dwell, 0.90))
        else:
            if key in self.entered:
                dwell = max(0.0, timestamp_s - self.entered.pop(key))
                out.append(Event(timestamp_s, track_id, zone_id, "LEFT_ZONE", dwell, 1.0))
                self.emitted_dwell.discard(key)
                self.emitted_deep.discard(key)

        return out
