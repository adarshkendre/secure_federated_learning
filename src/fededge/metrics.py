"""Accumulate public counts and modeled costs, including aborted attempts."""


def add_attempt(summary: dict, row: dict) -> None:
    for key in (
        "invited",
        "eligible",
        "accepted",
        "recovery_responders",
        "early_dropouts",
        "upload_dropouts",
        "recovery_dropouts",
    ):
        summary[key] = summary.get(key, 0) + row[key]
    if row["status"] == "aborted":
        failures = summary.setdefault("aborts_by_phase", {})
        phase = row.get("failure_phase", "unknown")
        failures[phase] = failures.get(phase, 0) + 1
    total = summary.setdefault("modeled", {})
    for key, value in row["modeled"].items():
        if key == "peak_client_memory_bytes":
            total[key] = max(total.get(key, 0), value)
        elif key == "phase_s":
            phases = total.setdefault(key, {})
            for name, seconds in value.items():
                phases[name] = phases.get(name, 0) + seconds
        else:
            total[key] = total.get(key, 0) + value
    classes = summary.setdefault("by_class", {})
    for label, counts in row["by_class"].items():
        group = classes.setdefault(label, {"population": counts["population"]})
        for key in ("eligible", "selected", "accepted", "included"):
            group[key] = group.get(key, 0) + counts[key]
        slots = group["population"] * summary["attempted"]
        group["selection_rate"] = group["selected"] / slots
        group["inclusion_rate"] = group["included"] / slots
    summary["abort_rate"] = summary["aborted"] / summary["attempted"]
    summary["upload_loss_rate"] = (
        1 - summary["accepted"] / summary["invited"] if summary["invited"] else None
    )
