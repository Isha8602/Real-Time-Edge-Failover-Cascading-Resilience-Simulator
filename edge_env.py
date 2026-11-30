import random
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

MODEL_VARIANTS = {
    "lite":   {"mem_gb": 1.5, "cpu_cost": 1.0, "load_ms": 120.0, "accuracy": 0.92, "power_w": 35.0},
    "medium": {"mem_gb": 3.5, "cpu_cost": 1.8, "load_ms": 440.0, "accuracy": 0.97, "power_w": 65.0},
    "full":   {"mem_gb": 7.0, "cpu_cost": 3.0, "load_ms": 1450.0, "accuracy": 1.00, "power_w": 110.0},
}

@dataclass
class Task:
    task_id: int
    arrival_slot: int
    priority: int
    cpu_demand: float
    data_mb: float
    deadline_s: float
    assigned_node: int = -1
    variant: str = "full"
    completed: bool = False
    dropped: bool = False
    delay_s: float = 0.0

class EdgeCascadeEnv:
    def __init__(self, seed: int = 42, scenario: str = "combo_crisis"):
        self.rng = np.random.default_rng(seed)
        random.seed(seed)
        self.scenario = scenario
        self.num_edges = 8
        self.T = 100
        self.dt = 0.050
        self.Q_max = 20
        self.alpha = 0.60
        self.beta = 0.55
        self.gamma_psu = 0.08
        self.theta_stress = 0.38
        self.theta_fail = 0.60
        self.p_recov = 0.02
        self.p_reboot = 0.05
        self.neighbors = {
            0: [1, 2, 3], 1: [0, 2, 4], 2: [0, 1, 5], 3: [0, 4, 6],
            4: [1, 3, 5, 7], 5: [2, 4, 7], 6: [3, 7], 7: [4, 5, 6],
        }
        self.reset()

    def reset(self):
        self.t = 0
        self.cpu_cap = self.rng.uniform(12.0, 28.0, size=self.num_edges)
        self.mem_cap = np.full(self.num_edges, 16.0)
        self.stress = self.rng.uniform(0.05, 0.15, size=self.num_edges)
        self.state_sir = np.zeros(self.num_edges, dtype=int)
        self.queues: List[List[Task]] = [[] for _ in range(self.num_edges)]
        self.cloud_queue: List[Task] = []
        self.h_psu = 1.0
        self.task_counter = 0
        self.warm_replicas: Dict[int, List[str]] = {i: [] for i in range(self.num_edges)}
        self.metrics = {
            "mttr_samples_ms": [],
            "total_tasks": 0,
            "key_tasks_total": 0,
            "key_tasks_completed": 0,
            "key_tasks_after_crisis": 0,
            "key_tasks_after_total": 0,
            "dropped_tasks": 0,
            "energy_joules": 0.0,
            "failed_node_slots": 0,
            "accuracy_sum": 0.0,
            "completed_tasks": 0,
        }
        return self.get_obs()

    def inject_faults(self) -> float:
        lam = 4.0
        if self.scenario == "single_crash":
            if self.t == 40:
                self.state_sir[2] = 2
                self.stress[2] = 1.0
        elif self.scenario == "dual_failure":
            if self.t == 40:
                for n in [1, 3]:
                    self.state_sir[n] = 2
                    self.stress[n] = 1.0
            elif self.t == 70:
                for n in [1, 3]:
                    self.state_sir[n] = 0
                    self.stress[n] = 0.20
        elif self.scenario == "combo_crisis":
            if 30 <= self.t < 70:
                lam = 10.0
            if self.t == 50:
                self.state_sir[0] = 2
                self.stress[0] = 1.0
            elif self.t == 70:
                self.state_sir[0] = 0
                self.stress[0] = 0.25
        return lam

    def generate_tasks(self, lam: float) -> List[Task]:
        num_arrivals = self.rng.poisson(lam)
        tasks = []
        for _ in range(num_arrivals):
            self.task_counter += 1
            prio = 1 if self.rng.random() < 0.20 else int(self.rng.integers(2, 5))
            tasks.append(Task(
                task_id=self.task_counter,
                arrival_slot=self.t,
                priority=prio,
                cpu_demand=float(self.rng.uniform(1.0, 3.0)),
                data_mb=float(self.rng.uniform(0.5, 5.0)),
                deadline_s=float(self.rng.uniform(0.6, 1.6)),
            ))
        return tasks

    def get_obs(self) -> Tuple[np.ndarray, np.ndarray]:
        node_feats = np.zeros((self.num_edges, 4), dtype=np.float32)
        for i in range(self.num_edges):
            q_occ = len(self.queues[i]) / self.Q_max
            cpu_u = min(1.0, sum(t.cpu_demand for t in self.queues[i]) / self.cpu_cap[i])
            is_failed = 1.0 if self.state_sir[i] == 2 else 0.0
            node_feats[i] = [self.stress[i], q_occ, cpu_u, is_failed]
        failed_ratio = np.mean(self.state_sir == 2)
        global_feats = np.array([
            self.beta, self.h_psu, failed_ratio, len(self.cloud_queue) / 50.0, self.t / self.T
        ], dtype=np.float32)
        return node_feats, global_feats

    def step(self, routing_decisions: List[Tuple[Task, int, str, float]]):
        slot_energy_w = 0.0
        for task, node, variant, failover_ms in routing_decisions:
            self.metrics["total_tasks"] += 1
            if task.priority == 1:
                self.metrics["key_tasks_total"] += 1
                if self.t >= 70:
                    self.metrics["key_tasks_after_total"] += 1
            if failover_ms > 0:
                self.metrics["mttr_samples_ms"].append(failover_ms)
            if node == -1 or (0 <= node < self.num_edges and self.state_sir[node] == 2):
                task.dropped = True
                self.metrics["dropped_tasks"] += 1
                continue
            task.assigned_node = node
            task.variant = variant
            task.delay_s += failover_ms / 1000.0
            if node == self.num_edges:
                self.cloud_queue.append(task)
            else:
                if len(self.queues[node]) >= self.Q_max:
                    self.queues[node].sort(key=lambda x: x.priority)
                    evicted = self.queues[node].pop()
                    evicted.dropped = True
                    self.metrics["dropped_tasks"] += 1
                self.queues[node].append(task)

        for i in range(self.num_edges):
            if self.state_sir[i] == 2:
                self.metrics["failed_node_slots"] += 1
                while self.queues[i]:
                    orphan = self.queues[i].pop(0)
                    orphan.dropped = True
                    self.metrics["dropped_tasks"] += 1
                continue
            warm_power = sum(MODEL_VARIANTS[v]["power_w"] * 0.25 for v in self.warm_replicas[i])
            slot_energy_w += 25.0 + warm_power
            eff_cap = self.cpu_cap[i] * max(0.1, (1.0 - self.stress[i]))
            budget = eff_cap * self.dt * 10.0
            while self.queues[i] and budget > 0:
                cur = self.queues[i][0]
                v_spec = MODEL_VARIANTS[cur.variant]
                cost = cur.cpu_demand * v_spec["cpu_cost"]
                if cost <= budget:
                    budget -= cost
                    self.queues[i].pop(0)
                    cur.delay_s += (cost / eff_cap)
                    slot_energy_w += v_spec["power_w"]
                    if cur.delay_s <= cur.deadline_s:
                        cur.completed = True
                        self.metrics["completed_tasks"] += 1
                        self.metrics["accuracy_sum"] += v_spec["accuracy"]
                        if cur.priority == 1:
                            self.metrics["key_tasks_completed"] += 1
                            if self.t >= 70:
                                self.metrics["key_tasks_after_crisis"] += 1
                    else:
                        cur.dropped = True
                        self.metrics["dropped_tasks"] += 1
                else:
                    break

        cloud_budget = 15.0
        while self.cloud_queue and cloud_budget > 0:
            cur = self.cloud_queue.pop(0)
            cloud_budget -= cur.cpu_demand
            cur.delay_s += 0.45 + (len(self.cloud_queue) * 0.04)
            if cur.delay_s <= cur.deadline_s:
                cur.completed = True
                self.metrics["completed_tasks"] += 1
                self.metrics["accuracy_sum"] += 1.0
                if cur.priority == 1:
                    self.metrics["key_tasks_completed"] += 1
                    if self.t >= 70:
                        self.metrics["key_tasks_after_crisis"] += 1
            else:
                cur.dropped = True
                self.metrics["dropped_tasks"] += 1

        self.metrics["energy_joules"] += slot_energy_w * self.dt
        self.h_psu = max(0.75, self.h_psu - 0.001)
        prev_stress = self.stress.copy()
        for i in range(self.num_edges):
            if self.state_sir[i] == 2:
                if self.rng.random() < self.p_reboot:
                    self.state_sir[i] = 1
                    self.stress[i] = 0.45
                continue
            local_load = len(self.queues[i]) / self.Q_max
            nbr_stress = np.mean([prev_stress[n] for n in self.neighbors[i]])
            noise = self.rng.normal(0, 0.01)
            new_s = self.alpha * local_load + self.beta * nbr_stress + self.gamma_psu * (1.0 - self.h_psu) + noise
            self.stress[i] = float(np.clip(new_s, 0.0, 1.0))
            if self.stress[i] >= self.theta_fail:
                self.state_sir[i] = 2
            elif self.stress[i] >= self.theta_stress:
                self.state_sir[i] = 1
            elif self.state_sir[i] == 1 and self.stress[i] < 0.6 * self.theta_stress:
                if self.rng.random() < self.p_recov:
                    self.state_sir[i] = 0

        self.t += 1
        return self.get_obs(), self.t >= self.T

    def summary(self, name: str) -> dict:
        m = self.metrics
        return {
            "Strategy": name,
            "Scenario": self.scenario,
            "MTTR (ms)": round(float(np.mean(m["mttr_samples_ms"])) if m["mttr_samples_ms"] else 0.0, 2),
            "Data Loss (%)": round(100.0 * m["dropped_tasks"] / max(1, m["total_tasks"]), 2),
            "Power Usage (J)": round(m["energy_joules"], 2),
            "Cascade Failed Slots": m["failed_node_slots"],
            "Post-Crisis KR (%)": round(100.0 * m["key_tasks_after_crisis"] / max(1, m["key_tasks_after_total"]), 2),
            "Avg Accuracy (%)": round(100.0 * m["accuracy_sum"] / max(1, m["completed_tasks"]), 2),
        }
