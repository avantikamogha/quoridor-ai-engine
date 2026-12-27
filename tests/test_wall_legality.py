"""Milestone 7 verification tests for BFS wall legality guard and zero-overhead rollback."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState


def test_legal_wall_does_not_mutate_state_during_check():
    state = QuoridorState()
    edges_before = set(state.blocked_edges)
    walls_before = set(state.placed_walls)

    assert state.can_place_wall(3, 4, 'H') is True
    # Speculative placement must roll back cleanly
    assert state.blocked_edges == edges_before
    assert state.placed_walls == walls_before


def test_rejects_wall_sealing_p1_in_corner():
    state = QuoridorState(p1_pos=(0, 0), p2_pos=(8, 4))
    state.register_wall(0, 0, 'H')  # blocks South exit from (0,0)-(0,1)

    edges_before = set(state.blocked_edges)
    walls_before = set(state.placed_walls)

    # Vertical wall at (0, 0) would completely trap P1 in {(0,0), (0,1)}
    assert state.can_place_wall(0, 0, 'V') is False
    # Verify exact rollback even on rejected placement
    assert state.blocked_edges == edges_before
    assert state.placed_walls == walls_before


def test_rejects_wall_sealing_opponent_even_on_p1_turn():
    # P1's turn, but placing (7, 7, 'V') traps P2 in {(8,8), (7,8)}
    state = QuoridorState(p1_pos=(0, 4), p2_pos=(8, 8), turn=1)
    state.register_wall(6, 7, 'H')  # blocks North exit of (7,7)-(7,8)

    edges_before = set(state.blocked_edges)
    assert state.can_place_wall(7, 7, 'V') is False
    assert state.blocked_edges == edges_before


def test_rejects_final_wall_closing_board_spanning_barrier():
    state = QuoridorState()
    for wc in (0, 2, 4, 6):
        state.register_wall(3, wc, 'H')
    state.register_wall(2, 7, 'V')

    # Only escape is North from (3, 8) -> (2, 8) -> (1, 8); (1, 7, 'H') seals it
    assert state.can_place_wall(1, 7, 'H') is False
    # Adjacent non-sealing wall remains legal
    assert state.can_place_wall(0, 7, 'H') is True


def test_allows_narrow_detour_with_single_escape_corridor():
    state = QuoridorState(p1_pos=(2, 4), p2_pos=(8, 4))
    state.register_wall(2, 4, 'H')  # blocks South
    state.register_wall(1, 3, 'V')  # blocks West

    # Placing East wall (1, 5, 'V') forces a U-turn North, which is still legal
    assert state.can_place_wall(1, 5, 'V') is True
    new_state = state.apply_wall_placement(1, 5, 'V')
    assert (1, 5, 'V') in new_state.placed_walls
    assert new_state.p1_walls == 9


def test_apply_wall_placement_raises_on_sealing_wall():
    state = QuoridorState(p1_pos=(0, 0))
    state.register_wall(0, 0, 'H')

    try:
        state.apply_wall_placement(0, 0, 'V')
        assert False, "Expected ValueError when placing a path-sealing wall"
    except ValueError:
        pass


def test_get_legal_actions_excludes_sealing_walls():
    state = QuoridorState(p1_pos=(0, 0), p2_pos=(8, 4), turn=1)
    state.register_wall(0, 0, 'H')

    legal_actions = state.get_legal_actions()
    assert ('WALL', (0, 0, 'V')) not in legal_actions


if __name__ == "__main__":
    print("Running Milestone 7 tests...")
    test_legal_wall_does_not_mutate_state_during_check()
    print("✓ test_legal_wall_does_not_mutate_state_during_check passed")
    test_rejects_wall_sealing_p1_in_corner()
    print("✓ test_rejects_wall_sealing_p1_in_corner passed")
    test_rejects_wall_sealing_opponent_even_on_p1_turn()
    print("✓ test_rejects_wall_sealing_opponent_even_on_p1_turn passed")
    test_rejects_final_wall_closing_board_spanning_barrier()
    print("✓ test_rejects_final_wall_closing_board_spanning_barrier passed")
    test_allows_narrow_detour_with_single_escape_corridor()
    print("✓ test_allows_narrow_detour_with_single_escape_corridor passed")
    test_apply_wall_placement_raises_on_sealing_wall()
    print("✓ test_apply_wall_placement_raises_on_sealing_wall passed")
    test_get_legal_actions_excludes_sealing_walls()
    print("✓ test_get_legal_actions_excludes_sealing_walls passed")
    print("\nAll Milestone 7 tests passed successfully!")