from typing import List, Tuple
from edge_env import EdgeCascadeEnv, Task

class PlanB_PrePlannedRoute:
    def __init__(self, env: EdgeCascadeEnv):
        self.env = env
        self.static_backup = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6}
        for b_node in [1, 3, 5, 7]:
            self.env.warm_replicas[b_node].append("full")

    def decide(self, tasks: List[Task]) -> List[Tuple[Task, int, str, float]]:
        decisions = []
        for task in tasks:
            preferred = task.task_id % self.env.num_edges
            if self.env.state_sir[preferred] != 2:
                decisions.append((task, preferred, "full", 0.0))
            else:
                b_node = self.static_backup[preferred]
                if self.env.state_sir[b_node] != 2 and len(self.env.queues[b_node]) < self.env.Q_max:
                    decisions.append((task, b_node, "full", 10.0))
                else:
                    decisions.append((task, self.env.num_edges, "full", 250.0))
        return decisions

if __name__ == "__main__":
    for scen in ["single_crash", "dual_failure", "combo_crisis"]:
        env = EdgeCascadeEnv(seed=42, scenario=scen)
        agent = PlanB_PrePlannedRoute(env)
        done = False
        while not done:
            lam = env.inject_faults()
            _, done = env.step(agent.decide(env.generate_tasks(lam)))
        print(env.summary("Plan B (Pre-Planned)"))
