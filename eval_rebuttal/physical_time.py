"""Physical-time mapping that refuses to infer undocumented timesteps."""

import json
from pathlib import Path


def validate_time_entry(system, entry):
    dt = entry.get("dt")
    durations = entry.get("durations", {})
    if dt is None and not durations:
        return
    if dt is not None and dt <= 0:
        raise ValueError("{} dt must be positive".format(system))
    if not entry.get("unit"):
        raise ValueError("{} physical-time unit is required".format(system))
    if not entry.get("source"):
        raise ValueError("{} physical-time source is required".format(system))
    for lead, duration in durations.items():
        if int(lead) < 1:
            raise ValueError("{} duration lead must be positive".format(system))
        values = duration if isinstance(duration, list) else [duration]
        if len(values) not in (1, 2) or any(value <= 0 for value in values):
            raise ValueError("{} duration must be positive".format(system))
        if len(values) == 2 and values[0] > values[1]:
            raise ValueError("{} duration bounds must be ordered".format(system))


def physical_duration(entry, lead):
    if lead < 1:
        raise ValueError("lead must be at least 1")
    documented = entry.get("durations", {}).get(str(lead))
    if documented is not None:
        return documented
    if entry.get("dt") is None:
        return None
    return float(entry["dt"]) * lead


def format_physical_duration(entry, lead):
    duration = physical_duration(entry, lead)
    if duration is None:
        return None
    if isinstance(duration, list):
        value = "–".join("{:g}".format(number) for number in duration)
    else:
        value = "{:g}".format(duration)
    return "{} {}".format(value, entry["unit"])


def load_time_manifest(path=None):
    if path is None:
        path = Path(__file__).with_name("physical_time.json")
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    for system, entry in payload.items():
        validate_time_entry(system, entry)
    return payload
