import os
import random
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from edge_env import EdgeCascadeEnv, Task

class CERONetwork(nn.Module):
    def __init__(self, num_nodes: int = 8):
        super().__init__()
        self.num_nodes = num_nodes
        self.node_enc = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.global_enc = nn.Sequential(nn.Linear(5, 64), nn.ReLU())
        self.val_stream = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        self.adv_stream = nn.Sequential(nn.Linear(64 + 32, 64), nn.ReLU(), nn.Linear(64, 1))
        self.cloud_adv = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, node_feats: torch.Tensor, global_feats: torch.Tensor) -> torch.Tensor:
        h_n = self.node_enc(node_feats)
        h_g = self.global_enc(global_feats)
        v = self.val_stream(h_g)
        h_g_exp = h_g.unsqueeze(1).expand(-1, self.num_nodes, -1)
        edge_adv = self.adv_stream(torch.cat([h_g_exp, h_n], dim=-1)).squeeze(-1)
        c_adv = self.cloud_adv(h_g)
        adv = torch.cat([edge_adv, c_adv], dim=-1)
        return v + (adv - adv.mean(dim=-1, keepdim=True))

class PlanC_CERO:
    def __init__(self, env: EdgeCascadeEnv, weights_path: str = "cero_weights.pt", train_episodes: int = 80):
        self.env = env
        self.weights_path = weights_path
        self.net = CERONetwork(num_nodes=env.num_edges)
        self.target_net = CERONetwork(num_nodes=env.num_edges)
        self.target_net.load_state_dict(self.net.state_dict())
        self.optimizer = optim.Adam(self.net.parameters(), lr=1e-3)
        if os.path.exists(weights_path):
            self.net.load_state_dict(torch.load(weights_path, weights_only=True))
        else:
            self.train_adversarial(episodes=train_episodes)
            torch.save(self.net.state_dict(), weights_path)

    def _potential(self, node_feats: np.ndarray) -> float:
        health = (
            0.4 * (1 - node_feats[:, 0])
            + 0.3 * (1 - node_feats[:, 1])
            + 0.2 * (1 - node_feats[:, 2])
            + 0.1 * (1 - node_feats[:, 3])
        )
        return float(np.sum(health))

    def train_adversarial(self, episodes: int = 80):
        gamma, lambda_pbrs, eps = 0.97, 0.4, 0.9
        buffer = []
        for ep in range(episodes):
            train_env = EdgeCascadeEnv(seed=100 + ep, scenario="combo_crisis")
            node_f, glob_f = train_env.reset()
            done = False
            while not done:
                lam = train_env.inject_faults()
                tasks = train_env.generate_tasks(lam)
                if random.random() < eps:
                    action = random.randint(0, train_env.num_edges)
                else:
                    with torch.no_grad():
                        q_vals = self.net(torch.tensor(node_f).unsqueeze(0), torch.tensor(glob_f).unsqueeze(0))
                        action = int(torch.argmax(q_vals, dim=-1).item())
                (next_nf, next_gf), done = train_env.step([(t, action, "medium", 0.0) for t in tasks])
                r = 1.0 - 0.5 * np.sum(next_nf[:, 3]) - 0.8 * np.mean(next_nf[:, 0])
                r_shaped = r + lambda_pbrs * (gamma * self._potential(next_nf) - self._potential(node_f))
                buffer.append((node_f, glob_f, action, r_shaped, next_nf, next_gf, float(done)))
                if len(buffer) > 10000:
                    buffer.pop(0)
                if len(buffer) >= 128:
                    batch = random.sample(buffer, 128)
                    b_nf = torch.tensor(np.array([b[0] for b in batch]))
                    b_gf = torch.tensor(np.array([b[1] for b in batch]))
                    b_act = torch.tensor([b[2] for b in batch], dtype=torch.long)
                    b_rew = torch.tensor([b[3] for b in batch], dtype=torch.float32)
                    b_nnf = torch.tensor(np.array([b[4] for b in batch]))
                    b_ngf = torch.tensor(np.array([b[5] for b in batch]))
                    b_done = torch.tensor([b[6] for b in batch], dtype=torch.float32)
                    with torch.no_grad():
                        q_nom = self.target_net(b_nnf, b_ngf).max(dim=-1)[0]
                        adv1_nf = b_nnf.clone()
                        adv1_nf[:, :, 0] = torch.clamp(adv1_nf[:, :, 0] + 0.08, 0.0, 1.0)
                        q_adv1 = self.target_net(adv1_nf, b_ngf).max(dim=-1)[0]
                        adv2_nf = b_nnf.clone()
                        for idx, a in enumerate(b_act):
                            if a < train_env.num_edges:
                                adv2_nf[idx, a, 0] = torch.clamp(adv2_nf[idx, a, 0] + 0.10, 0.0, 1.0)
                        q_adv2 = self.target_net(adv2_nf, b_ngf).max(dim=-1)[0]
                        y = b_rew + gamma * torch.min(q_nom, torch.min(q_adv1, q_adv2)) * (1.0 - b_done)
                    q_pred = self.net(b_nf, b_gf).gather(1, b_act.unsqueeze(1)).squeeze(1)
                    loss = nn.MSELoss()(q_pred, y)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                node_f, glob_f = next_nf, next_gf
            eps = max(0.05, eps * 0.95)
            if ep % 10 == 0:
                self.target_net.load_state_dict(self.net.state_dict())

    def decide(self, tasks: List[Task]) -> List[Tuple[Task, int, str, float]]:
        decisions = []
        node_f, glob_f = self.env.get_obs()
        with torch.no_grad():
            q_vals = self.net(torch.tensor(node_f).unsqueeze(0), torch.tensor(glob_f).unsqueeze(0)).squeeze(0).numpy()
        for i in range(self.env.num_edges):
            if self.env.state_sir[i] == 2:
                q_vals[i] = -1e9
        best_target = int(np.argmax(q_vals))
        for task in tasks:
            target = best_target
            if target < self.env.num_edges and len(self.env.queues[target]) >= self.env.Q_max - 2:
                healthy = [i for i in range(self.env.num_edges) if self.env.state_sir[i] != 2]
                target = min(healthy, key=lambda n: self.env.stress[n]) if healthy else self.env.num_edges
            variant = "medium" if (target < self.env.num_edges and self.env.stress[target] > 0.30) else "full"
            preferred = task.task_id % self.env.num_edges
            overhead = 25.0 if self.env.state_sir[preferred] == 2 else 0.45
            decisions.append((task, target, variant, overhead))
        return decisions

if __name__ == "__main__":
    for scen in ["single_crash", "dual_failure", "combo_crisis"]:
        env = EdgeCascadeEnv(seed=42, scenario=scen)
        agent = PlanC_CERO(env)
        done = False
        while not done:
            lam = env.inject_faults()
            _, done = env.step(agent.decide(env.generate_tasks(lam)))
        print(env.summary("Plan C (CERO)"))
