"""Milestone 6 verification tests for the unweighted BFS shortest-path engine."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState
from src.pathfinding import shortest_path_length, has_path_to_goal, get_shortest_path


def test_open_board_starting_positions():
    state = QuoridorState()
    # P1 starts at (0, 4), goal row 8 -> 8 straight steps
    assert shortest_path_length(state, state.p1_pos, target_row=8) == 8
    # P2 starts at (8, 4), goal row 0 -> 8 straight steps
    assert shortest_path_length(state, state.p2_pos, target_row=0) == 8
    assert has_path_to_goal(state, state.p1_pos, 8) is True
    assert has_path_to_goal(state, state.p2_pos, 0) is True


def test_already_on_goal_row_returns_zero():
    state = QuoridorState(p1_pos=(8, 2), p2_pos=(0, 7))
    assert shortest_path_length(state, state.p1_pos, target_row=8) == 0
    assert shortest_path_length(state, state.p2_pos, target_row=0) == 0
    assert get_shortest_path(state, state.p1_pos, target_row=8) == [(8, 2)]


def test_single_wall_detour():
    state = QuoridorState()
    # Horizontal wall at (0, 4) blocks (0, 4)<->(1, 4) and (0, 5)<->(1, 5).
    # Shortest detour goes left to col 3 (1 step), then straight down 8 rows (8 steps) = 9.
    state.register_wall(0, 4, 'H')
    assert shortest_path_length(state, state.p1_pos, target_row=8) == 9


def test_forced_backtracking_u_turn_pocket():
    state = QuoridorState(p1_pos=(2, 4))
    # Build a U-shaped pocket around (2, 4) opening upward (North):
    # - South wall at (2, 4, 'H') blocks (2,4)<->(3,4) and (2,5)<->(3,5)
    # - West wall at (1, 3, 'V') blocks (1,3)<->(1,4) and (2,3)<->(2,4)
    # - East wall at (1, 5, 'V') blocks (1,5)<->(1,6) and (2,5)<->(2,6)
    state.register_wall(2, 4, 'H')
    state.register_wall(1, 3, 'V')
    state.register_wall(1, 5, 'V')

    # Must step North twice to row 0: (2,4)->(1,4)->(0,4) [2 steps]
    # Sidestep West around the vertical wall to col 3: (0,4)->(0,3) [1 step]
    # Go South down col 3 to row 8: (0,3)->...->(8,3) [8 steps]
    # Total = 11 steps
    assert shortest_path_length(state, state.p1_pos, target_row=8) == 11


def test_completely_sealed_pawn_returns_none():
    state = QuoridorState(p1_pos=(0, 0))
    # Box in corner (0, 0):
    # - Horizontal wall (0, 0, 'H') blocks (0,0)<->(1,0) and (0,1)<->(1,1)
    # - Vertical wall (0, 0, 'V') blocks (0,0)<->(0,1) and (1,0)<->(1,1)
    state.register_wall(0, 0, 'H')
    state.register_wall(0, 0, 'V')

    assert shortest_path_length(state, state.p1_pos, target_row=8) is None
    assert has_path_to_goal(state, state.p1_pos, target_row=8) is False
    assert get_shortest_path(state, state.p1_pos, target_row=8) is None


def test_full_row_horizontal_seal_returns_none():
    state = QuoridorState()
    # Seal across row 3/4 boundary: (3,0), (3,2), (3,4), (3,6) cover cols 0..7,
    # and a vertical+horizontal L-seal closes col 8.
    for wc in (0, 2, 4, 6):
        state.register_wall(3, wc, 'H')
    state.register_wall(2, 7, 'V')  # blocks (2,7)<->(2,8) and (3,7)<->(3,8)
    state.register_wall(1, 7, 'H')  # blocks (1,7)<->(2,7) and (1,8)<->(2,8)

    assert shortest_path_length(state, state.p1_pos, target_row=8) is None
    assert shortest_path_length(state, state.p2_pos, target_row=0) is None


def test_ignores_opponent_pawn_blocking_single_corridor():
    # P1 at (0, 0), P2 standing right in front at (1, 0), vertical wall seals col 0
    state = QuoridorState(p1_pos=(0, 0), p2_pos=(1, 0))
    state.register_wall(0, 0, 'V')
    state.register_wall(2, 0, 'V')
    state.register_wall(4, 0, 'V')
    state.register_wall(6, 0, 'V')

    # Even though P2 occupies (1, 0), BFS checks wall connectivity only -> path length is 8
    assert shortest_path_length(state, state.p1_pos, target_row=8) == 8


def test_get_shortest_path_validity():
    state = QuoridorState()
    state.register_wall(1, 4, 'H')
    state.register_wall(3, 3, 'H')

    path = get_shortest_path(state, state.p1_pos, target_row=8)
    dist = shortest_path_length(state, state.p1_pos, target_row=8)

    assert path is not None
    assert len(path) - 1 == dist
    assert path[0] == state.p1_pos
    assert path[-1][0] == 8

    # Every consecutive step in the path must be orthogonal and unblocked
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1
        assert not state.is_blocked(r1, c1, r2, c2)


def test_invalid_inputs_raise_value_error():
    state = QuoridorState()
    for bad_start, bad_target in [((-1, 4), 8), ((0, 9), 8), ((0, 4), 9)]:
        try:
            shortest_path_length(state, bad_start, target_row=bad_target)
            assert False, f"Expected ValueError for start={bad_start}, target_row={bad_target}"
        except ValueError:
            pass


if __name__ == "__main__":
    print("Running Milestone 6 tests...")
    test_open_board_starting_positions()
    print("✓ test_open_board_starting_positions passed")
    test_already_on_goal_row_returns_zero()
    print("✓ test_already_on_goal_row_returns_zero passed")
    test_single_wall_detour()
    print("✓ test_single_wall_detour passed")
    test_forced_backtracking_u_turn_pocket()
    print("✓ test_forced_backtracking_u_turn_pocket passed")
    test_completely_sealed_pawn_returns_none()
    print("✓ test_completely_sealed_pawn_returns_none passed")
    test_full_row_horizontal_seal_returns_none()
    print("✓ test_full_row_horizontal_seal_returns_none passed")
    test_ignores_opponent_pawn_blocking_single_corridor()
    print("✓ test_ignores_opponent_pawn_blocking_single_corridor passed")
    test_get_shortest_path_validity()
    print("✓ test_get_shortest_path_validity passed")
    test_invalid_inputs_raise_value_error()
    print("✓ test_invalid_inputs_raise_value_error passed")
    print("\nAll Milestone 6 tests passed successfully!")