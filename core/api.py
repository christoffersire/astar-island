# core/api.py
"""Shared API client for the Astar Island competition."""
import os
import time
import numpy as np
import requests

BASE_URL = "https://api.ainm.no"

class AstarAPI:
    def __init__(self, token: str | None = None, base_url: str = BASE_URL):
        self.base_url = base_url
        self.session = requests.Session()
        token = token or os.environ.get("AINM_TOKEN", "")
        self.session.headers["Authorization"] = f"Bearer {token}"

    def get_active_round(self) -> dict:
        resp = self.session.get(f"{self.base_url}/astar-island/rounds")
        resp.raise_for_status()
        for r in resp.json():
            if r.get("status") == "active":
                return r
        raise RuntimeError("No active round found")

    def get_round_detail(self, round_id: str) -> dict:
        resp = self.session.get(f"{self.base_url}/astar-island/rounds/{round_id}")
        resp.raise_for_status()
        return resp.json()

    def get_budget(self) -> dict:
        resp = self.session.get(f"{self.base_url}/astar-island/budget")
        resp.raise_for_status()
        return resp.json()

    def simulate(self, round_id: str, seed_index: int,
                 vx: int, vy: int, vw: int = 15, vh: int = 15) -> dict:
        for attempt in range(5):
            resp = self.session.post(f"{self.base_url}/astar-island/simulate", json={
                "round_id": round_id, "seed_index": seed_index,
                "viewport_x": vx, "viewport_y": vy,
                "viewport_w": vw, "viewport_h": vh,
            })
            if resp.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()

    def submit(self, round_id: str, seed_index: int, prediction: np.ndarray) -> dict:
        for attempt in range(5):
            resp = self.session.post(f"{self.base_url}/astar-island/submit", json={
                "round_id": round_id, "seed_index": seed_index,
                "prediction": prediction.tolist(),
            })
            if resp.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()

    def save_and_submit(self, round_id: str, seed_index: int,
                        prediction: np.ndarray, save_dir: str = "predictions") -> dict:
        save_path = os.path.join(save_dir, round_id)
        os.makedirs(save_path, exist_ok=True)
        np.save(os.path.join(save_path, f"seed_{seed_index}.npy"), prediction)
        return self.submit(round_id, seed_index, prediction)
