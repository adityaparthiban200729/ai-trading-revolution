"""Agent memory: every decision is logged with its outcome, so the agent
(and Aditya) can audit what it predicted vs what actually happened.
"""
from __future__ import annotations

import csv
import json
import os


class AgentMemory:
    def __init__(self):
        self.records: list = []

    def log(self, date, generation, ticker, prediction, selected, weight,
            actual_return, features):
        self.records.append({
            "date": str(pd_date(date)),
            "generation": generation,
            "ticker": ticker,
            "prediction_next5d": round(prediction, 6),
            "selected": selected,
            "weight": round(weight, 4),
            "actual_next5d": (None if actual_return is None
                              else round(actual_return, 6)),
            "direction_correct": (None if actual_return is None
                                  else bool((prediction > 0) == (actual_return > 0))),
            "features": features,
        })

    def summary(self) -> dict:
        scored = [r for r in self.records if r["direction_correct"] is not None]
        picked = [r for r in scored if r["selected"]]
        def acc(rows):
            return round(100 * sum(r["direction_correct"] for r in rows) / len(rows), 1) if rows else None
        return {
            "decisions_logged": len(self.records),
            "direction_accuracy_all_pct": acc(scored),
            "direction_accuracy_selected_pct": acc(picked),
            "avg_actual_return_selected_pct": (
                round(100 * sum(r["actual_next5d"] for r in picked) / len(picked), 3)
                if picked else None),
        }

    def save(self, folder: str):
        csv_path = os.path.join(folder, "agent_memory.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["date", "generation", "ticker", "prediction_next5d",
                             "selected", "weight", "actual_next5d",
                             "direction_correct"])
            for r in self.records:
                writer.writerow([r["date"], r["generation"], r["ticker"],
                                 r["prediction_next5d"], r["selected"],
                                 r["weight"], r["actual_next5d"],
                                 r["direction_correct"]])
        with open(os.path.join(folder, "agent_memory.json"), "w") as f:
            json.dump(self.records, f, indent=1, default=str)
        return csv_path


def pd_date(date):
    return date.date() if hasattr(date, "date") else date
