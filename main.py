from __future__ import annotations

import argparse
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


@dataclass
class Vehicle:
    vid: int
    desired_exit: Dict[int, int] = field(default_factory=dict)
    birth_step: Optional[int] = None


@dataclass(frozen=True)
class Exit:
    exit_cell: int
    dst_roundabout: Optional[int]
    dst_entry_cell: int = 0


@dataclass(frozen=True)
class BehaviorProfile:
    name: str
    sink_bias: float
    use_rotation: bool
    random_ties: bool
    slowdown_prob: float
    injection_prob: float
    reroute_prob: float
    swap_prob: float  # within-ring adjacent-pair swap (passing lane)
    inject_window: int  # pick randomly from front k of source queue (1=FIFO)
    max_steps: int


PROFILES: Dict[str, BehaviorProfile] = {
    "balanced": BehaviorProfile(
        name="balanced",
        sink_bias=0.0,
        use_rotation=False,
        random_ties=True,
        slowdown_prob=0.07,
        injection_prob=0.9,
        reroute_prob=0.18,
        swap_prob=0.0,
        inject_window=1,
        max_steps=320,
    ),
    "jammy": BehaviorProfile(
        name="jammy",
        sink_bias=-0.5,
        use_rotation=False,
        random_ties=False,
        slowdown_prob=0.22,
        injection_prob=1.0,
        reroute_prob=0.30,
        swap_prob=0.0,
        inject_window=1,
        max_steps=480,
    ),
    "drain_fast": BehaviorProfile(
        name="drain_fast",
        sink_bias=1.1,
        use_rotation=True,
        random_ties=True,
        slowdown_prob=0.0,
        injection_prob=1.0,
        reroute_prob=0.06,
        swap_prob=0.0,
        inject_window=1,
        max_steps=220,
    ),
    "chaotic": BehaviorProfile(
        name="chaotic",
        sink_bias=0.2,
        use_rotation=False,
        random_ties=True,
        slowdown_prob=0.35,
        injection_prob=0.85,
        reroute_prob=0.45,
        swap_prob=0.0,
        inject_window=1,
        max_steps=520,
    ),
    "optimized": BehaviorProfile(
        name="optimized",
        sink_bias=-0.8,
        use_rotation=False,
        random_ties=True,
        slowdown_prob=0.12,
        injection_prob=0.75,
        reroute_prob=0.40,
        swap_prob=0.30,
        inject_window=5,
        max_steps=800,
    ),
}


@dataclass(frozen=True)
class Snapshot:
    step: int
    queue: List[int]
    sink: List[int]
    rings: Dict[int, List[Optional[int]]]


@dataclass(frozen=True)
class Metrics:
    emitted: int
    steps: int
    throughput: float
    mean_travel_time: float
    kendall_inversions: int
    mean_abs_displacement: float
    adjacent_pairs_preserved: float
    bit_bias: float


@dataclass(frozen=True)
class SimulationResult:
    shuffled: List[int]
    history: List[Snapshot]
    metrics: Metrics


class Roundabout:
    def __init__(self, length: int, exits: List[Exit], entry_cell: int = 0):
        self.length = length
        self.entry_cell = entry_cell
        self.cells: List[Optional[Vehicle]] = [None] * length
        self.exits: List[Exit] = exits

    def advance_exclusion(
        self, rng: random.Random, slowdown_prob: float, swap_prob: float = 0.0
    ) -> List[Optional[Vehicle]]:
        length = self.length
        old = list(self.cells)  # mutable copy for swap phase

        # Phase 0 — passing-lane swaps: adjacent occupied pairs may swap,
        # breaking FIFO ordering within the ring.  Each pair is considered
        # once (non-overlapping scan) so no vehicle moves twice.
        if swap_prob > 0:
            k = 0
            while k < length - 1:
                j = (k + 1) % length
                if old[k] is not None and old[j] is not None:
                    if rng.random() < swap_prob:
                        old[k], old[j] = old[j], old[k]
                        k += 2  # skip next cell — already swapped
                        continue
                k += 1

        # Phase 1 — standard exclusion drift
        new = [None] * length
        for k, vehicle in enumerate(old):
            if vehicle is None:
                continue
            k_next = (k + 1) % length
            can_move = old[k_next] is None and (rng.random() >= slowdown_prob)
            if can_move:
                new[k_next] = vehicle
            else:
                new[k] = vehicle
        return new

    def advance_rotate(self) -> List[Optional[Vehicle]]:
        length = self.length
        old = self.cells
        new = [None] * length
        for k, vehicle in enumerate(old):
            new[(k + 1) % length] = vehicle
        return new


class RoundaboutNetworkSim:
    def __init__(
        self,
        roundabouts: List[Roundabout],
        head: int,
        source: Deque[Vehicle],
        profile: BehaviorProfile,
        seed: int,
        inject_points: Optional[List[int]] = None,
    ):
        self.rbs = roundabouts
        self.head = head
        self.inject_points = inject_points or [head]
        self._inject_idx = 0
        self.source = source
        self.profile = profile
        self.sink: List[Tuple[int, int]] = []
        self.t = 0
        self.rng = random.Random(seed)
        self.travel_times: List[int] = []
        self.rotor_ptr: Dict[Tuple[int, int], int] = {}

    def _route_weights(self, rb_id: int) -> List[float]:
        weights: List[float] = []
        for ex in self.rbs[rb_id].exits:
            if ex.dst_roundabout is None:
                weights.append(max(0.05, 1.0 + self.profile.sink_bias))
            else:
                weights.append(max(0.05, 1.0 - 0.4 * self.profile.sink_bias))
        return weights

    def _pick_vehicle_exit(self, vehicle: Vehicle, rb_id: int) -> int:
        if rb_id in vehicle.desired_exit and (
            self.rng.random() > self.profile.reroute_prob
        ):
            return vehicle.desired_exit[rb_id]
        exits = self.rbs[rb_id].exits
        chosen = self.rng.choices(
            range(len(exits)), weights=self._route_weights(rb_id), k=1
        )[0]
        vehicle.desired_exit[rb_id] = chosen
        return chosen

    def _choose_winner(
        self,
        dst_key: Tuple[int, int],
        contenders: List[Tuple[int, int, int, Vehicle]],
    ) -> int:
        if len(contenders) == 1:
            return 0
        if self.profile.random_ties:
            return self.rng.randrange(len(contenders))
        ptr = self.rotor_ptr.get(dst_key, 0)
        self.rotor_ptr[dst_key] = (ptr + 1) % len(contenders)
        return ptr

    def step(self) -> None:
        moved_states: List[List[Optional[Vehicle]]] = []
        for rb in self.rbs:
            moved = (
                rb.advance_rotate()
                if self.profile.use_rotation
                else rb.advance_exclusion(
                    self.rng, self.profile.slowdown_prob, self.profile.swap_prob
                )
            )
            moved_states.append(moved)

        next_states = [cells[:] for cells in moved_states]
        requests_by_dst: Dict[Tuple[int, int], List[Tuple[int, int, int, Vehicle]]] = {}

        for src_id, rb in enumerate(self.rbs):
            cells = moved_states[src_id]
            for exit_idx, ex in enumerate(rb.exits):
                src_cell = ex.exit_cell
                vehicle = cells[src_cell]
                if vehicle is None:
                    continue
                if self._pick_vehicle_exit(vehicle, src_id) != exit_idx:
                    continue

                if ex.dst_roundabout is None:
                    self.sink.append((vehicle.vid, self.t))
                    if vehicle.birth_step is not None:
                        self.travel_times.append(self.t - vehicle.birth_step)
                    next_states[src_id][src_cell] = None
                else:
                    key = (ex.dst_roundabout, ex.dst_entry_cell)
                    requests_by_dst.setdefault(key, []).append(
                        (src_id, src_cell, exit_idx, vehicle)
                    )

        for dst_key, contenders in requests_by_dst.items():
            dst_rb_id, dst_entry_cell = dst_key
            if next_states[dst_rb_id][dst_entry_cell] is not None:
                continue
            winner_idx = self._choose_winner(dst_key, contenders)
            src_id, src_cell, _, vehicle = contenders[winner_idx]
            next_states[src_id][src_cell] = None
            next_states[dst_rb_id][dst_entry_cell] = vehicle

        # Phase C — source injection (round-robin across inject_points,
        # random-window pick from front of queue)
        if self.source and self.rng.random() <= self.profile.injection_prob:
            # try each injection point starting from the current round-robin index
            for attempt in range(len(self.inject_points)):
                rb_id = self.inject_points[
                    (self._inject_idx + attempt) % len(self.inject_points)
                ]
                entry = self.rbs[rb_id].entry_cell
                if next_states[rb_id][entry] is None:
                    window = min(self.profile.inject_window, len(self.source))
                    pick = self.rng.randrange(window) if window > 1 else 0
                    vehicle = self.source[pick]
                    del self.source[pick]
                    if vehicle.birth_step is None:
                        vehicle.birth_step = self.t
                    next_states[rb_id][entry] = vehicle
                    self._inject_idx = (self._inject_idx + attempt + 1) % len(
                        self.inject_points
                    )
                    break

        for rb, cells in zip(self.rbs, next_states):
            rb.cells = cells
        self.t += 1

    def is_done(self) -> bool:
        if self.source:
            return False
        return all(all(cell is None for cell in rb.cells) for rb in self.rbs)

    def snapshot(self) -> Snapshot:
        return Snapshot(
            step=self.t,
            queue=[vehicle.vid for vehicle in self.source],
            sink=[vid for vid, _ in self.sink],
            rings={
                idx: [None if v is None else v.vid for v in rb.cells]
                for idx, rb in enumerate(self.rbs)
            },
        )


def build_network() -> Tuple[List[Roundabout], List[int]]:
    """Construct a 5-roundabout branch/merge network with two feedback loops,
    sinks placed far from entry cells, and cross-links for maximum mixing.

    Returns (roundabouts, inject_points) where inject_points lists the
    roundabout indices that accept source vehicles (multi-point injection).

    Topology:
        rb0 (8 cells, entry=0): hub.  exits -> rb1@0, rb2@0
        rb1 (6 cells, entry=0): exits -> rb2@3, rb3@0, rb4@0
        rb2 (7 cells, entry=0): exits -> rb3@2, sink@5, rb0@4 (feedback)
        rb3 (6 cells, entry=0): exits -> rb4@2, rb1@3 (cross-link), sink@4
        rb4 (7 cells, entry=0): exits -> sink@5, rb0@3 (feedback), rb2@4
    """
    rb0 = Roundabout(8, [Exit(3, 1, 0), Exit(6, 2, 0)], entry_cell=0)
    rb1 = Roundabout(6, [Exit(2, 2, 3), Exit(4, 3, 0), Exit(5, 4, 0)], entry_cell=0)
    rb2 = Roundabout(7, [Exit(5, None), Exit(3, 3, 2), Exit(6, 0, 4)], entry_cell=0)
    rb3 = Roundabout(6, [Exit(2, 4, 2), Exit(4, None), Exit(5, 1, 3)], entry_cell=0)
    rb4 = Roundabout(7, [Exit(5, None), Exit(3, 0, 3), Exit(6, 2, 4)], entry_cell=0)
    inject_points = [0, 2]  # dual injection into rb0 and rb2
    return [rb0, rb1, rb2, rb3, rb4], inject_points


def kendall_inversion_count(order: List[int]) -> int:
    inversions = 0
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if order[i] > order[j]:
                inversions += 1
    return inversions


def mean_abs_displacement(order: List[int]) -> float:
    if not order:
        return 0.0
    pos_out = {v: i for i, v in enumerate(order)}
    total = 0
    for v in sorted(order):
        total += abs(pos_out[v] - v)
    return total / len(order)


def adjacent_pairs_preserved(order: List[int]) -> float:
    if len(order) < 2:
        return 1.0
    preserved = 0
    for a, b in zip(order, order[1:]):
        if abs(a - b) == 1:
            preserved += 1
    return preserved / (len(order) - 1)


def bit_bias_from_sequence(order: List[int]) -> float:
    if len(order) < 2:
        return 0.0
    ones = 0
    total = 0
    for prev, cur in zip(order, order[1:]):
        ones += 1 if cur > prev else 0
        total += 1
    return (ones / total) - 0.5


def complete_with_residuals(
    sim: RoundaboutNetworkSim, expected_count: int
) -> List[int]:
    shuffled = [vid for vid, _ in sim.sink]
    if len(shuffled) >= expected_count:
        return shuffled

    seen = set(shuffled)
    for vehicle in sim.source:
        if vehicle.vid not in seen:
            shuffled.append(vehicle.vid)
            seen.add(vehicle.vid)
    for rb in sim.rbs:
        for vehicle in rb.cells:
            if vehicle is not None and vehicle.vid not in seen:
                shuffled.append(vehicle.vid)
                seen.add(vehicle.vid)
    return shuffled


def compute_metrics(sim: RoundaboutNetworkSim, shuffled: List[int]) -> Metrics:
    emitted = len(sim.sink)
    steps = max(sim.t, 1)
    mean_travel = (
        sum(sim.travel_times) / len(sim.travel_times) if sim.travel_times else 0.0
    )
    return Metrics(
        emitted=emitted,
        steps=sim.t,
        throughput=emitted / steps,
        mean_travel_time=mean_travel,
        kendall_inversions=kendall_inversion_count(shuffled),
        mean_abs_displacement=mean_abs_displacement(shuffled),
        adjacent_pairs_preserved=adjacent_pairs_preserved(shuffled),
        bit_bias=bit_bias_from_sequence(shuffled),
    )


def run_simulation(
    items: List[int],
    seed: int,
    profile: BehaviorProfile,
    record_history: bool = False,
    max_steps_override: Optional[int] = None,
) -> SimulationResult:
    roundabouts, inject_points = build_network()
    vehicles = [Vehicle(vid=i) for i in items]
    source: Deque[Vehicle] = deque(vehicles)

    sim = RoundaboutNetworkSim(
        roundabouts=roundabouts,
        head=0,
        source=source,
        profile=profile,
        seed=seed,
        inject_points=inject_points,
    )

    history: List[Snapshot] = []
    if record_history:
        history.append(sim.snapshot())

    max_steps = profile.max_steps if max_steps_override is None else max_steps_override
    for _ in range(max_steps):
        sim.step()
        if record_history:
            history.append(sim.snapshot())
        if sim.is_done():
            break

    shuffled = complete_with_residuals(sim, expected_count=len(items))
    metrics = compute_metrics(sim, shuffled)
    return SimulationResult(shuffled=shuffled, history=history, metrics=metrics)


def animate_history(
    history: List[Snapshot], profile_name: str, output_file: str, fps: int
) -> str:
    try:
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib import patches
        from matplotlib.animation import FuncAnimation
    except ImportError as exc:
        raise RuntimeError(
            "Install animation deps: pip install matplotlib pillow"
        ) from exc

    if not history:
        raise ValueError("No history recorded")

    fig, ax = plt.subplots(figsize=(11.2, 6.4))
    fig.patch.set_facecolor("#f7f7f2")
    ax.set_facecolor("#f7f7f2")
    ax.set_xlim(-4.4, 4.4)
    ax.set_ylim(-2.8, 2.8)
    ax.set_aspect("equal")
    ax.set_axis_off()

    ring_centers = {
        0: (-3.0, 1.0),
        1: (0.0, 1.4),
        2: (-1.5, -1.0),
        3: (3.0, 0.8),
        4: (1.5, -1.2),
    }
    fallback_centers = [
        (-3.0, 1.2),
        (0.0, 1.4),
        (3.0, 1.2),
        (-1.5, -1.2),
        (1.5, -1.2),
        (0.0, -0.2),
    ]
    ring_ids = sorted(history[0].rings)
    for idx, rb_id in enumerate(ring_ids):
        if rb_id not in ring_centers:
            ring_centers[rb_id] = fallback_centers[idx % len(fallback_centers)]

    ring_radius = 0.78
    inner_radius = 0.30
    ring_scatters: Dict[int, object] = {}

    for rb_id in ring_ids:
        cx, cy = ring_centers[rb_id]
        outer = patches.Circle(
            (cx, cy),
            radius=ring_radius,
            fill=False,
            linewidth=2.2,
            edgecolor="#4b5563",
        )
        inner = patches.Circle(
            (cx, cy),
            radius=inner_radius,
            color="#d1d5db",
            alpha=0.65,
            linewidth=0,
        )
        ax.add_patch(outer)
        ax.add_patch(inner)
        ax.text(
            cx,
            cy,
            f"RB{rb_id}",
            ha="center",
            va="center",
            fontsize=9,
            color="#374151",
            weight="bold",
        )
        scatter = ax.scatter([], [], s=165, edgecolors="#111827", linewidths=0.8)
        ring_scatters[rb_id] = scatter

    arrow_style = dict(arrowstyle="->", color="#9ca3af", lw=1.4)
    # derive flow edges from the actual network topology
    rbs_topo, _ = build_network()
    flow_edges_set: set = set()
    for src_id, rb in enumerate(rbs_topo):
        for ex in rb.exits:
            if ex.dst_roundabout is not None:
                flow_edges_set.add((src_id, ex.dst_roundabout))
    flow_edges = sorted(flow_edges_set)
    for src, dst in flow_edges:
        if src not in ring_centers or dst not in ring_centers:
            continue
        x0, y0 = ring_centers[src]
        x1, y1 = ring_centers[dst]
        dx = x1 - x0
        dy = y1 - y0
        norm = math.hypot(dx, dy) or 1.0
        ux = dx / norm
        uy = dy / norm
        start = (x0 + ux * ring_radius, y0 + uy * ring_radius)
        end = (x1 - ux * ring_radius, y1 - uy * ring_radius)
        ax.annotate("", xy=end, xytext=start, arrowprops=arrow_style)

    title = ax.text(
        0.02,
        0.98,
        "",
        va="top",
        ha="left",
        transform=ax.transAxes,
        fontsize=12,
        color="#1f2937",
        weight="bold",
    )
    queue_text = ax.text(
        0.02,
        0.06,
        "",
        va="bottom",
        ha="left",
        transform=ax.transAxes,
        fontsize=10,
        family="monospace",
        color="#374151",
    )
    sink_text = ax.text(
        0.52,
        0.06,
        "",
        va="bottom",
        ha="left",
        transform=ax.transAxes,
        fontsize=10,
        family="monospace",
        color="#1f2937",
    )

    def vehicle_color(vid: int) -> str:
        palette = [
            "#0f766e",
            "#b45309",
            "#334155",
            "#be123c",
            "#1d4ed8",
            "#4d7c0f",
            "#7c3aed",
            "#0369a1",
            "#a16207",
            "#166534",
        ]
        return palette[vid % len(palette)]

    def update(i: int):
        snapshot = history[i]
        title.set_text(
            f"Roundabout Network | profile={profile_name} | step={snapshot.step}"
        )

        queue_preview = snapshot.queue[:10]
        queue_tail = "..." if len(snapshot.queue) > 10 else ""
        queue_text.set_text(
            f"queue({len(snapshot.queue)}): {queue_preview}{queue_tail}"
        )

        sink_preview = snapshot.sink[-12:]
        sink_text.set_text(f"sink({len(snapshot.sink)}): {sink_preview}")

        artists = [title, queue_text, sink_text]
        for rb_id in ring_ids:
            cells = snapshot.rings[rb_id]
            cx, cy = ring_centers[rb_id]
            points: List[List[float]] = []
            colors: List[str] = []
            length = len(cells)
            for cell_idx, vid in enumerate(cells):
                if vid is None:
                    continue
                angle = (2.0 * math.pi * cell_idx / length) - (math.pi / 2.0)
                x = cx + ring_radius * math.cos(angle)
                y = cy + ring_radius * math.sin(angle)
                points.append([x, y])
                colors.append(vehicle_color(vid))
            scatter = ring_scatters[rb_id]
            if points:
                scatter.set_offsets(np.array(points))
                scatter.set_facecolors(colors)
            else:
                scatter.set_offsets(np.empty((0, 2)))
                scatter.set_facecolors([])
            artists.append(scatter)
        return artists

    animation = FuncAnimation(
        fig,
        update,
        frames=len(history),
        interval=max(40, int(1000 / max(1, fps))),
        blit=True,
        repeat=False,
    )
    animation.save(output_file, writer="pillow", fps=fps)
    plt.close(fig)
    return output_file


def print_result(profile: BehaviorProfile, result: SimulationResult) -> None:
    m = result.metrics
    print(f"[{profile.name}] shuffled: {result.shuffled}")
    print(
        "  metrics: "
        f"emitted={m.emitted} "
        f"steps={m.steps} "
        f"throughput={m.throughput:.3f} "
        f"mean_travel={m.mean_travel_time:.2f} "
        f"inversions={m.kendall_inversions} "
        f"mad={m.mean_abs_displacement:.2f} "
        f"adj_preserved={m.adjacent_pairs_preserved:.2f} "
        f"bit_bias={m.bit_bias:+.3f}"
    )


def with_overrides(
    base: BehaviorProfile,
    slowdown_prob: Optional[float],
    injection_prob: Optional[float],
) -> BehaviorProfile:
    return BehaviorProfile(
        name=base.name,
        sink_bias=base.sink_bias,
        use_rotation=base.use_rotation,
        random_ties=base.random_ties,
        slowdown_prob=base.slowdown_prob if slowdown_prob is None else slowdown_prob,
        injection_prob=base.injection_prob
        if injection_prob is None
        else injection_prob,
        reroute_prob=base.reroute_prob,
        swap_prob=base.swap_prob,
        inject_window=base.inject_window,
        max_steps=base.max_steps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Roundabout network stochastic shuffler"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=14)
    parser.add_argument("--profile", choices=["all", *PROFILES.keys()], default="all")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--slowdown-prob", type=float, default=None)
    parser.add_argument("--injection-prob", type=float, default=None)
    parser.add_argument(
        "--animate", action="store_true", help="Create GIF (single profile only)"
    )
    parser.add_argument("--output", type=str, default="roundabout.gif")
    parser.add_argument("--fps", type=int, default=6)
    args = parser.parse_args()

    if args.size < 1:
        raise SystemExit("--size must be >= 1")
    if args.slowdown_prob is not None and not (0.0 <= args.slowdown_prob <= 1.0):
        raise SystemExit("--slowdown-prob must be in [0, 1]")
    if args.injection_prob is not None and not (0.0 <= args.injection_prob <= 1.0):
        raise SystemExit("--injection-prob must be in [0, 1]")

    original = list(range(args.size))
    print("original:", original)

    if args.profile == "all":
        if args.animate:
            raise SystemExit("--animate requires a concrete --profile")
        for name in PROFILES:
            profile = with_overrides(
                PROFILES[name], args.slowdown_prob, args.injection_prob
            )
            result = run_simulation(
                original,
                args.seed,
                profile,
                record_history=False,
                max_steps_override=args.max_steps,
            )
            print_result(profile, result)
        return

    profile = with_overrides(
        PROFILES[args.profile], args.slowdown_prob, args.injection_prob
    )
    result = run_simulation(
        original,
        args.seed,
        profile,
        record_history=args.animate,
        max_steps_override=args.max_steps,
    )
    print_result(profile, result)

    if args.animate:
        out = animate_history(result.history, profile.name, args.output, args.fps)
        print("animation:", out)


if __name__ == "__main__":
    main()
