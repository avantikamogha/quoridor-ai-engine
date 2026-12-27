"""Milestone 15 Benchmark: Move Ordering Impact & Depth 2 / 3 / 4 Latency Profiling."""

from typing import List, Tuple
from src.state import QuoridorState
from src.agents.alphabeta import AlphaBetaAgent


def _benchmark_positions() -> List[Tuple[str, QuoridorState]]:
    # 1. Opening position (symmetric)
    opening = QuoridorState()

    # 2. Tactical mid-game position
    midgame = QuoridorState(p1_pos=(2, 4), p2_pos=(6, 4), p1_walls=7, p2_walls=7, turn=1)
    midgame.register_wall(2, 3, 'H')
    midgame.register_wall(5, 4, 'H')
    midgame.register_wall(3, 5, 'V')

    return [
        ("Opening State", opening),
        ("Mid-Game State", midgame),
    ]


def run_depth_benchmark() -> None:
    print("Milestone 15: Move Ordering & Search Depth Latency Benchmark (Target < 1.50s)")
    print("=" * 94)
    print(
        f"{'Position':<16} | {'Depth':>5} | {'Ordering':<9} | "
        f"{'Nodes':>8} | {'Cutoffs':>8} | {'Time (s)':>9} | {'< 1.5s?':>7}"
    )
    print("-" * 94)

    for pos_name, state in _benchmark_positions():
        for depth in (2, 3, 4):
            configs = [(False, "Unordered"), (True, "Ordered")] if depth <= 3 else [(True, "Ordered")]
            for use_ordering, ord_label in configs:
                agent = AlphaBetaAgent(
                    depth=depth,
                    use_move_ordering=use_ordering,
                    max_time_sec=None,
                    seed=42,
                )
                agent.choose_action(state)
                stats = agent.last_search_stats
                elapsed = stats["time_elapsed"]
                responsive = "YES" if elapsed < 1.5 else "NO"
                print(
                    f"{pos_name:<16} | {depth:>5} | {ord_label:<9} | "
                    f"{int(stats['nodes_explored']):>8,} | {int(stats['cutoffs']):>8,} | "
                    f"{elapsed:>9.4f} | {responsive:>7}"
                )
        print("-" * 94)


if __name__ == "__main__":
    run_depth_benchmark()