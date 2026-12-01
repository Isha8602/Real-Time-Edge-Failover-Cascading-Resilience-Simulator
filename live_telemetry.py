import time
from typing import List, Tuple
import psutil
from edge_env import Task


class LiveSystemAdapter:
    """
    Captures real-time host CPU, RAM, and network packet activity via psutil
    and converts them into edge tasks and live stress injections.
    """
    def __init__(self):
        # Prime psutil CPU and network counters
        psutil.cpu_percent(interval=None)
        net = psutil.net_io_counters()
        self.last_packets = net.packets_sent + net.packets_recv
        self.last_time = time.time()
        self.task_counter = 0

    def sample_host_metrics(self) -> Tuple[float, float, float]:
        """Return normalized CPU/RAM usage and network packets per second."""
        now = time.time()
        dt = max(0.05, now - self.last_time)
        net = psutil.net_io_counters()
        cur_packets = net.packets_sent + net.packets_recv
        pkt_rate = max(0, cur_packets - self.last_packets) / dt

        self.last_packets = cur_packets
        self.last_time = now

        host_cpu_norm = psutil.cpu_percent(interval=None) / 100.0
        host_ram_norm = psutil.virtual_memory().percent / 100.0
        return host_cpu_norm, host_ram_norm, pkt_rate

    def sample(self, slot: int) -> Tuple[List[Task], float, float]:
        """
        Samples live host metrics and returns:
          - tasks: List[Task] scaled from live network packet rate & CPU load
          - host_cpu_norm: float in [0.0, 1.0]
          - host_ram_norm: float in [0.0, 1.0]
        """
        host_cpu_norm, host_ram_norm, pkt_rate = self.sample_host_metrics()

        # Map live packet rate and CPU activity into 2..14 incoming tasks per slot
        num_tasks = int(min(14, max(2, round(pkt_rate / 40.0) + int(host_cpu_norm * 6))))

        tasks: List[Task] = []
        for idx in range(num_tasks):
            self.task_counter += 1
            # Mark every 5th task as critical (priority 1)
            prio = 1 if (self.task_counter % 5 == 0) else 2
            cpu_demand = 1.0 + (host_cpu_norm * 2.0)
            data_mb = 0.5 + (idx % 4) * 1.1
            tasks.append(
                Task(
                    task_id=self.task_counter,
                    arrival_slot=slot,
                    priority=prio,
                    cpu_demand=round(cpu_demand, 2),
                    data_mb=round(data_mb, 2),
                    deadline_s=1.2,
                )
            )
        return tasks, host_cpu_norm, host_ram_norm


if __name__ == "__main__":
    adapter = LiveSystemAdapter()
    time.sleep(0.2)
    tasks, cpu, ram = adapter.sample(slot=1)
    print(f"Live Sample -> Tasks: {len(tasks)} | Host CPU: {cpu*100:.1f}% | Host RAM: {ram*100:.1f}%")