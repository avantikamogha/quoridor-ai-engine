"""Milestone 8 Comparative Study: BFS vs. A* Runtime & Node Expansion Benchmark."""

import time
from typing import Callable, Dict, List, Optional, Tuple
from src.state import QuoridorState
from src.pathfinding import shortest_path_length, astar_shortest_path_length

Coord = Tuple[int, int]
SearchFn = Callable[[QuoridorState, Coord, int, Optional[Dict[str, int]]], Optional[int]]


def build_empty_board() -> QuoridorState:
    return QuoridorState(p1_pos=(0, 4), p2_pos=(8, 4))


def build_midgame_board() -> QuoridorState:
    state = QuoridorState(p1_pos=(2, 4), p2_pos=(6, 4))
    walls = [
        (2, 3, 'H'),
        (2, 5, 'H'),
        (4, 2, 'H'),
        (4, 4, 'H'),
        (5, 6, 'H'),
        (1, 2, 'V'),
        (3, 6, 'V'),
        (6, 3, 'V'),
    ]
    for wr, wc, ori in walls:
        state.register_wall(wr, wc, ori)
    return state


def build_labyrinth_board() -> QuoridorState:
    """Legal tortuous serpentine labyrinth forcing deep U-turns and horizontal traverses."""
    state = QuoridorState(p1_pos=(2, 4), p2_pos=(8, 4))
    walls = [
        # Legal U-pocket around P1 at (2, 4): blocks South (row 2/3) and sides (rows 1-2),
        # leaving row 0 open at the top
        (2, 4, 'H'),
        (1, 3, 'V'),
        (1, 5, 'V'),
        # Row 4 baffle: blocks cols 0..7, leaves col 8 open on the far right
        (4, 0, 'H'),
        (4, 2, 'H'),
        (4, 4, 'H'),
        (4, 6, 'H'),
        # Row 5 baffle: blocks cols 1..8, forces full traverse back to col 0 on the left
        (5, 1, 'H'),
        (5, 3, 'H'),
        (5, 5, 'H'),
        (5, 7, 'H'),
        # Row 6 baffle: blocks cols 0..7, forces full traverse back to col 8 on the right
        (6, 0, 'H'),
        (6, 2, 'H'),
        (6, 4, 'H'),
        (6, 6, 'H'),
    ]
    for wr, wc, ori in walls:
        state.register_wall(wr, wc, ori)
    return state

def run_benchmark(iterations: int = 10_000) -> None:
    scenarios: List[Tuple[str, QuoridorState]] = [
        ("1. Empty Board (8 steps)", build_empty_board()),
        ("2. Mid-Game Board (8 walls)", build_midgame_board()),
        ("3. Tortuous Labyrinth (21 walls)", build_labyrinth_board()),
    ]

    print(f"Quoridor Pathfinding Benchmark (N = {iterations:,} runs per scenario)")
    print("=" * 84)
    header = (
        f"{'Scenario':<33} | {'Dist':>4} | "
        f"{'BFS (us)':>9} | {'A* (us)':>9} | "
        f"{'BFS Nodes':>9} | {'A* Nodes':>8}"
    )
    print(header)
    print("-" * 84)

    for label, state in scenarios:
        bfs_stats: Dict[str, int] = {}
        astar_stats: Dict[str, int] = {}

        d_bfs = shortest_path_length(state, state.p1_pos, 8, stats=bfs_stats)
        d_astar = astar_shortest_path_length(state, state.p1_pos, 8, stats=astar_stats)
        assert d_bfs == d_astar, f"Mismatch on {label}: BFS={d_bfs}, A*={d_astar}"

        # Warmup
        for _ in range(200):
            shortest_path_length(state, state.p1_pos, 8)
            astar_shortest_path_length(state, state.p1_pos, 8)

        t0 = time.perf_counter()
        for _ in range(iterations):
            shortest_path_length(state, state.p1_pos, 8)
        bfs_us = ((time.perf_counter() - t0) / iterations) * 1_000_000

        t0 = time.perf_counter()
        for _ in range(iterations):
            astar_shortest_path_length(state, state.p1_pos, 8)
        astar_us = ((time.perf_counter() - t0) / iterations) * 1_000_000

        print(
            f"{label:<33} | {str(d_bfs):>4} | "
            f"{bfs_us:>9.2f} | {astar_us:>9.2f} | "
            f"{bfs_stats['nodes_expanded']:>9d} | {astar_stats['nodes_expanded']:>8d}"
        )

    print("=" * 84)


if __name__ == "__main__":
    run_benchmark()