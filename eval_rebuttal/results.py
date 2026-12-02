"""Result collection with explicit cross-system denominators."""

from collections import defaultdict
import json
from pathlib import Path


class ResultLedger:
    """Collect batch metrics and summarize them uniformly over systems."""

    SCHEMA_VERSION = 1

    def __init__(self, experiment, metadata=None):
        self.experiment = experiment
        self.metadata = dict(metadata or {})
        self._batches = []

    def add_batch(self, system, model, lead, metric, value, n_samples):
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        self._batches.append(
            {
                "system": system,
                "model": model,
                "lead": int(lead),
                "metric": metric,
                "value": float(value),
                "n_samples": int(n_samples),
            }
        )

    @property
    def metric_names(self):
        return tuple(sorted({batch["metric"] for batch in self._batches}))

    @property
    def batch_rows(self):
        """Return defensive copies of raw batch-level result rows."""
        return tuple(dict(batch) for batch in self._batches)

    def system_means(self, metric):
        """Return batch-weighted means without pooling different systems."""
        by_system = defaultdict(lambda: [0.0, 0])
        for batch in self._batches:
            if batch["metric"] != metric:
                continue
            key = (batch["system"], batch["model"], batch["lead"])
            by_system[key][0] += batch["value"] * batch["n_samples"]
            by_system[key][1] += batch["n_samples"]

        return [
            {
                "system": system,
                "model": model,
                "lead": lead,
                "metric": metric,
                "mean": weighted_sum / n_samples,
                "n_samples": n_samples,
            }
            for (system, model, lead), (
                weighted_sum,
                n_samples,
            ) in sorted(by_system.items())
        ]

    def summarize(self, metric, expected_systems_by_lead=None):
        rows = self.system_means(metric)

        groups = defaultdict(list)
        for row in rows:
            groups[(row["model"], row["lead"])].append(
                (row["system"], row["mean"], row["n_samples"])
            )

        summaries = []
        for (model, lead), system_values in sorted(groups.items()):
            system_names = sorted(system for system, _, _ in system_values)
            row = {
                "model": model,
                "lead": lead,
                "metric": metric,
                "mean": sum(value for _, value, _ in system_values)
                / len(system_values),
                "n_systems": len(system_values),
                "n_samples": sum(count for _, _, count in system_values),
            }
            if expected_systems_by_lead is not None:
                expected = sorted(expected_systems_by_lead.get(lead, ()))
                row["expected_n_systems"] = len(expected)
                row["missing_systems"] = sorted(set(expected) - set(system_names))
                row["unexpected_systems"] = sorted(
                    set(system_names) - set(expected)
                )
                row["complete"] = (
                    not row["missing_systems"] and not row["unexpected_systems"]
                )
            summaries.append(row)
        return summaries

    def save(self, path):
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "experiment": self.experiment,
            "metadata": self.metadata,
            "batches": self._batches,
        }
        Path(path).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError("unsupported result-ledger schema")
        ledger = cls(payload["experiment"], metadata=payload.get("metadata"))
        ledger._batches = list(payload.get("batches", ()))
        return ledger
