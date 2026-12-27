"""Milestone 8 verification tests comparing A* against BFS ground truth."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from src.state import QuoridorState
from src.pathfinding import (
    shortest_path_length,
    astar_shortest_path_length,
    astar_get_shortest_path,
)
from benchmarks.bench_pathfinding import (
    build_empty_board,
    build_midgame_board,
    build_labyrinth_board,
)


def test_astar_matches_bfs_on_open_and_walled_boards():
    for builder in (build_empty_board, build_midgame_board, build_labyrinth_board):
        state = builder()
        assert astar_shortest_path_length(state, state.p1_pos, 8) == shortest_path_length(
            state, state.p1_pos, 8
        )
        assert astar_shortest_path_length(state, state.p2_pos, 0) == shortest_path_length(
            state, state.p2_pos, 0
        )


def test_astar_returns_zero_when_on_goal_row():
    state = QuoridorState(p1_pos=(8, 1), p2_pos=(0, 6))
    assert astar_shortest_path_length(state, state.p1_pos, 8) == 0
    assert astar_shortest_path_length(state, state.p2_pos, 0) == 0
    assert astar_get_shortest_path(state, state.p1_pos, 8) == [(8, 1)]


def test_astar_handles_deep_u_turn_backtracking():
    state = QuoridorState(p1_pos=(2, 4))
    state.register_wall(2, 4, 'H')
    state.register_wall(1, 3, 'V')
    state.register_wall(1, 5, 'V')

    assert astar_shortest_path_length(state, state.p1_pos, 8) == 11


def test_astar_returns_none_when_sealed():
    state = QuoridorState(p1_pos=(0, 0))
    state.register_wall(0, 0, 'H')
    state.register_wall(0, 0, 'V')

    assert astar_shortest_path_length(state, state.p1_pos, 8) is None
    assert astar_get_shortest_path(state, state.p1_pos, 8) is None


def test_astar_expands_fewer_or_equal_nodes_on_open_board():
    state = build_empty_board()
    bfs_stats = {}
    astar_stats = {}
    shortest_path_length(state, state.p1_pos, 8, stats=bfs_stats)
    astar_shortest_path_length(state, state.p1_pos, 8, stats=astar_stats)

    assert astar_stats["nodes_expanded"] <= bfs_stats["nodes_expanded"]


def test_astar_reconstructed_path_is_valid_and_optimal():
    state = build_labyrinth_board()
    path = astar_get_shortest_path(state, state.p1_pos, 8)
    expected_len = shortest_path_length(state, state.p1_pos, 8)

    assert path is not None
    assert len(path) - 1 == expected_len
    assert path[0] == state.p1_pos
    assert path[-1][0] == 8

    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1
        assert not state.is_blocked(r1, c1, r2, c2)


if __name__ == "__main__":
    print("Running Milestone 8 tests...")
    test_astar_matches_bfs_on_open_and_walled_boards()
    print("✓ test_astar_matches_bfs_on_open_and_walled_boards passed")
    test_astar_returns_zero_when_on_goal_row()
    print("✓ test_astar_returns_zero_when_on_goal_row passed")
    test_astar_handles_deep_u_turn_backtracking()
    print("✓ test_astar_handles_deep_u_turn_backtracking passed")
    test_astar_returns_none_when_sealed()
    print("✓ test_astar_returns_none_when_sealed passed")
    test_astar_expands_fewer_or_equal_nodes_on_open_board()
    print("✓ test_astar_expands_fewer_or_equal_nodes_on_open_board passed")
    test_astar_reconstructed_path_is_valid_and_optimal()
    print("✓ test_astar_reconstructed_path_is_valid_and_optimal passed")
    print("\nAll Milestone 8 tests passed successfully!")