import copy
import csv
import io
import os
import threading
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from edge_env import EdgeCascadeEnv
from live_telemetry import LiveSystemAdapter
from plan_a_faillite import PlanA_FailLite
from plan_b_preplanned import PlanB_PrePlannedRoute
from plan_c_cero import PlanC_CERO


ROOT = Path(__file__).resolve().parent
PLAN_NAMES = (
    "Plan A (FailLite)",
    "Plan B (Pre-Planned)",
    "Plan C (CERO)",
)
SIR_LABELS = ("Healthy", "Stressed", "Failed")
HISTORY_FIELDS = [
    "Tick",
    "Arrival_Rate",
    "Host_CPU_%",
    "Host_RAM_%",
    "Host_Network_Packets_Per_Sec",
]
for plan_name in PLAN_NAMES:
    HISTORY_FIELDS.extend(
        [
            f"{plan_name}_MTTR",
            f"{plan_name}_Loss",
            f"{plan_name}_Energy",
            f"{plan_name}_KR",
        ]
    )


BATCH_FIELDS = ["Tick", "Arrival_Rate"]
for plan_name in PLAN_NAMES:
    BATCH_FIELDS.extend(
        [
            f"{plan_name}_MTTR",
            f"{plan_name}_Loss",
            f"{plan_name}_Energy",
            f"{plan_name}_KR",
        ]
    )


def create_simulation(seed=42):
    envs = {
        plan_name: EdgeCascadeEnv(seed=seed, scenario="normal")
        for plan_name in PLAN_NAMES
    }
    agents = {
        PLAN_NAMES[0]: PlanA_FailLite(envs[PLAN_NAMES[0]]),
        PLAN_NAMES[1]: PlanB_PrePlannedRoute(envs[PLAN_NAMES[1]]),
        PLAN_NAMES[2]: PlanC_CERO(
            envs[PLAN_NAMES[2]],
            weights_path=str(ROOT / "cero_weights.pt"),
        ),
    }
    return envs, agents


def run_batch_scenario(scenario_mode, horizon=100, seed=42):
    envs, agents = create_simulation(seed)
    history = []
    surge_ticks = 0

    for tick in range(horizon):
        if scenario_mode == "single_crash" and tick == 35:
            for env in envs.values():
                env.state_sir[0] = 2
                env.stress[0] = 1.0
        elif scenario_mode == "combo_crisis" and tick == 35:
            for env in envs.values():
                env.state_sir[0] = 2
                env.stress[0] = 1.0
            surge_ticks = 25

        arrival_rate = 10.0 if surge_ticks > 0 else 4.0
        if surge_ticks > 0:
            surge_ticks -= 1

        base_tasks = envs[PLAN_NAMES[0]].generate_tasks(arrival_rate)
        row = {"Tick": tick, "Arrival_Rate": arrival_rate}
        for plan_name, env in envs.items():
            if plan_name == PLAN_NAMES[2]:
                agents[plan_name].env = env
            decisions = agents[plan_name].decide(copy.deepcopy(base_tasks))
            env.step(decisions)
            metrics = env.metrics
            row[f"{plan_name}_MTTR"] = (
                float(np.mean(metrics["mttr_samples_ms"]))
                if metrics["mttr_samples_ms"]
                else 0.0
            )
            row[f"{plan_name}_Loss"] = (
                100.0 * metrics["dropped_tasks"] / max(1, metrics["total_tasks"])
            )
            row[f"{plan_name}_Energy"] = metrics["energy_joules"]
            row[f"{plan_name}_KR"] = (
                100.0
                * metrics["key_tasks_completed"]
                / max(1, metrics["key_tasks_total"])
            )
        history.append(row)

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=BATCH_FIELDS)
    writer.writeheader()
    writer.writerows(history)
    return output.getvalue()


class SimulationService:
    def __init__(self):
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.tick_delay = 0.12
        self._reset_locked()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _reset_locked(self):
        self.envs, self.agents = create_simulation()
        self.tick = 0
        self.history = []
        self.running = False
        self.surge_ticks = 0
        self.manual_crash_node = None
        self.telemetry = LiveSystemAdapter()

    def reset(self):
        with self.lock:
            self._reset_locked()
            return self._state_locked()

    def set_running(self, running):
        with self.lock:
            self.running = running
            return self._state_locked()

    def set_speed(self, delay):
        with self.lock:
            self.tick_delay = delay
            return self._state_locked()

    def crash_node(self, node):
        with self.lock:
            self.manual_crash_node = node
            return self._state_locked()

    def trigger_surge(self, combo=False):
        with self.lock:
            self.surge_ticks = 25 if combo else 20
            if combo:
                self.manual_crash_node = 0
            return self._state_locked()

    def _step_locked(self):
        if self.manual_crash_node is not None:
            node = self.manual_crash_node
            for env in self.envs.values():
                env.state_sir[node] = 2
                env.stress[node] = 1.0
            self.manual_crash_node = None

        arrival_rate = 10.0 if self.surge_ticks > 0 else 4.0
        if self.surge_ticks > 0:
            self.surge_ticks -= 1

        host_cpu, host_ram, packets_per_second = (
            self.telemetry.sample_host_metrics()
        )
        base_tasks = self.envs[PLAN_NAMES[0]].generate_tasks(arrival_rate)
        row = {
            "Tick": self.tick,
            "Arrival_Rate": arrival_rate,
            "Host_CPU_%": host_cpu * 100.0,
            "Host_RAM_%": host_ram * 100.0,
            "Host_Network_Packets_Per_Sec": packets_per_second,
        }

        for plan_name, env in self.envs.items():
            if plan_name == PLAN_NAMES[2]:
                self.agents[plan_name].env = env
            decisions = self.agents[plan_name].decide(copy.deepcopy(base_tasks))
            env.step(decisions)
            metrics = env.metrics
            row[f"{plan_name}_MTTR"] = (
                float(np.mean(metrics["mttr_samples_ms"]))
                if metrics["mttr_samples_ms"]
                else 0.0
            )
            row[f"{plan_name}_Loss"] = (
                100.0 * metrics["dropped_tasks"] / max(1, metrics["total_tasks"])
            )
            row[f"{plan_name}_Energy"] = metrics["energy_joules"]
            row[f"{plan_name}_KR"] = (
                100.0
                * metrics["key_tasks_completed"]
                / max(1, metrics["key_tasks_total"])
            )

        self.history.append(row)
        self.tick += 1

    def _run(self):
        while not self.stop_event.is_set():
            with self.lock:
                delay = self.tick_delay
            if self.stop_event.wait(delay):
                break
            with self.lock:
                if self.running:
                    self._step_locked()

    def state(self):
        with self.lock:
            return self._state_locked()

    def _state_locked(self):
        plans = {}
        for plan_name, env in self.envs.items():
            metrics = env.metrics
            plans[plan_name] = {
                "mttr_ms": (
                    float(np.mean(metrics["mttr_samples_ms"]))
                    if metrics["mttr_samples_ms"]
                    else 0.0
                ),
                "data_loss_pct": (
                    100.0
                    * metrics["dropped_tasks"]
                    / max(1, metrics["total_tasks"])
                ),
                "energy_joules": metrics["energy_joules"],
                "key_completion_pct": (
                    100.0
                    * metrics["key_tasks_completed"]
                    / max(1, metrics["key_tasks_total"])
                ),
                "nodes": [
                    {
                        "stress": float(env.stress[node]),
                        "status": SIR_LABELS[int(env.state_sir[node])],
                        "queue_length": len(env.queues[node]),
                    }
                    for node in range(env.num_edges)
                ],
            }
        return {
            "tick": self.tick,
            "running": self.running,
            "surge_ticks": self.surge_ticks,
            "arrival_rate": 10.0 if self.surge_ticks > 0 else 4.0,
            "tick_delay": self.tick_delay,
            "plans": plans,
            "history": list(self.history),
        }

    def live_csv(self):
        with self.lock:
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(self.history)
            return output.getvalue()

    def batch_csvs(self):
        with self.lock:
            return {
                "baseline_log.csv": run_batch_scenario("baseline"),
                "single_crash_log.csv": run_batch_scenario("single_crash"),
                "combo_crisis_log.csv": run_batch_scenario("combo_crisis"),
            }


def create_app(simulation=None):
    app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="/static")
    service = simulation or SimulationService()
    app.config["SIMULATION_SERVICE"] = service

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/api/state")
    def get_state():
        return jsonify(service.state())

    @app.post("/api/reset")
    def reset():
        return jsonify(service.reset())

    @app.post("/api/start")
    def start():
        return jsonify(service.set_running(True))

    @app.post("/api/pause")
    def pause():
        return jsonify(service.set_running(False))

    @app.post("/api/speed")
    def set_speed():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Request body must be a JSON object."), 400
        delay = body.get("seconds")
        if isinstance(delay, bool) or not isinstance(delay, (int, float)):
            return jsonify(error="Speed must be a number of seconds."), 400
        if not 0.05 <= delay <= 0.50:
            return jsonify(error="Speed must be between 0.05 and 0.50 seconds."), 400
        return jsonify(service.set_speed(float(delay)))

    @app.post("/api/crash")
    def crash():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Request body must be a JSON object."), 400
        node = body.get("node")
        if isinstance(node, bool) or not isinstance(node, int) or not 0 <= node < 8:
            return jsonify(error="Node must be an integer from 0 to 7."), 400
        return jsonify(service.crash_node(node))

    @app.post("/api/surge")
    def surge():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Request body must be a JSON object."), 400
        combo = body.get("combo", False)
        if not isinstance(combo, bool):
            return jsonify(error="Combo must be true or false."), 400
        return jsonify(service.trigger_surge(combo))

    @app.get("/api/export/live")
    def export_live():
        return (
            service.live_csv(),
            200,
            {
                "Content-Type": "text/csv; charset=utf-8",
                "Content-Disposition": 'attachment; filename="realtime_failover_log.csv"',
            },
        )

    @app.post("/api/export/scenarios")
    def export_scenarios():
        return jsonify(service.batch_csvs())

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(
        host=os.environ.get("REALTIME_HOST", "127.0.0.1"),
        port=int(os.environ.get("REALTIME_PORT", "5000")),
        threaded=True,
        use_reloader=False,
    )
