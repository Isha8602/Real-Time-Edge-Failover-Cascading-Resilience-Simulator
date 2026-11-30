from typing import Dict, List, Tuple
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from edge_env import EdgeCascadeEnv, MODEL_VARIANTS, Task

class PlanA_FailLite:
    def __init__(self, env: EdgeCascadeEnv, alpha_reserve: float = 0.1):
        self.env = env
        self.alpha_reserve = alpha_reserve
        self.warm_map: Dict[int, int] = {}
        self._proactive_ilp_placement()

    def _proactive_ilp_placement(self):
        N = self.env.num_edges
        c = np.zeros(N * N)
        for i in range(N):
            for k in range(N):
                c[i * N + k] = -(MODEL_VARIANTS["lite"]["accuracy"] * self.env.cpu_cap[k])
        A_eq, b_eq = [], []
        for i in range(N):
            row = np.zeros(N * N)
            for k in range(N):
                if k != i:
                    row[i * N + k] = 1.0
            A_eq.append(row)
            b_eq.append(1.0)
        A_ub, b_ub = [], []
        lite_mem = MODEL_VARIANTS["lite"]["mem_gb"]
        for k in range(N):
            row = np.zeros(N * N)
            for i in range(N):
                row[i * N + k] = lite_mem
            A_ub.append(row)
            b_ub.append((1.0 - self.alpha_reserve) * self.env.mem_cap[k] * 0.5)
        res = milp(
            c=c,
            integrality=np.ones(N * N),
            bounds=Bounds(0, 1),
            constraints=[
                LinearConstraint(np.array(A_eq), b_eq, b_eq),
                LinearConstraint(np.array(A_ub), -np.inf, b_ub),
            ],
        )
        if res.success:
            sol = np.round(res.x).reshape(N, N)
            for i in range(N):
                targets = np.where(sol[i] == 1)[0]
                backup = int(targets[0]) if len(targets) > 0 else (i + 1) % N
                self.warm_map[i] = backup
                self.env.warm_replicas[backup].append("lite")

    def decide(self, tasks: List[Task]) -> List[Tuple[Task, int, str, float]]:
        decisions = []
        healthy_nodes = [i for i in range(self.env.num_edges) if self.env.state_sir[i] != 2]
        for task in tasks:
            preferred = task.task_id % self.env.num_edges
            if self.env.state_sir[preferred] != 2:
                variant = "full" if self.env.stress[preferred] < 0.35 else "medium"
                decisions.append((task, preferred, variant, 0.0))
            else:
                if task.priority == 1:
                    b_node = self.warm_map.get(preferred, -1)
                    if b_node in healthy_nodes:
                        decisions.append((task, b_node, "lite", 9.0))
                    elif healthy_nodes:
                        target = min(healthy_nodes, key=lambda n: len(self.env.queues[n]))
                        decisions.append((task, target, "lite", MODEL_VARIANTS["lite"]["load_ms"]))
                    else:
                        decisions.append((task, self.env.num_edges, "full", 50.0))
                else:
                    if healthy_nodes:
                        target = min(healthy_nodes, key=lambda n: len(self.env.queues[n]))
                        decisions.append((task, target, "lite", MODEL_VARIANTS["lite"]["load_ms"]))
                    else:
                        decisions.append((task, self.env.num_edges, "full", 50.0))
        return decisions

if __name__ == "__main__":
    for scen in ["single_crash", "dual_failure", "combo_crisis"]:
        env = EdgeCascadeEnv(seed=42, scenario=scen)
        agent = PlanA_FailLite(env)
        done = False
        while not done:
            lam = env.inject_faults()
            _, done = env.step(agent.decide(env.generate_tasks(lam)))
        print(env.summary("Plan A (FailLite)"))
