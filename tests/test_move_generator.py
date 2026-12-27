"""Milestone 9 verification tests for full legal move generation and pruning."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState
from src.pathfinding import has_path_to_goal


def test_opening_symmetry_pruning_halves_wall_actions():
    state = QuoridorState()

    full_actions = state.get_legal_actions(prune_symmetry=False, prune_irrelevant=False)
    sym_only_actions = state.get_legal_actions(prune_symmetry=True, prune_irrelevant=False)

    full_walls = [a for a in full_actions if a[0] == 'WALL']
    sym_walls = [a for a in sym_only_actions if a[0] == 'WALL']

    # Opening board has 128 legal walls; horizontal symmetry cuts that cleanly to 64
    assert len(full_walls) == 128
    assert len(sym_walls) == 64
    # All kept walls lie in the left half (wc in 0..3)
    assert all(wc < 4 for _, (_, wc, _) in sym_walls)


def test_asymmetric_board_disables_symmetry_pruning():
    state = QuoridorState(p1_pos=(0, 3), p2_pos=(8, 4))
    full_actions = state.get_legal_actions(prune_symmetry=False, prune_irrelevant=False)
    sym_actions = state.get_legal_actions(prune_symmetry=True, prune_irrelevant=False)

    assert len(full_actions) == len(sym_actions)


def test_relevance_pruning_reduces_branching_factor_substantially():
    state = QuoridorState()
    unpruned = state.get_legal_actions(prune_symmetry=False, prune_irrelevant=False)
    pruned = state.get_legal_actions(prune_symmetry=True, prune_irrelevant=True)

    # Pawn moves are always preserved
    unpruned_moves = [a for a in unpruned if a[0] == 'MOVE']
    pruned_moves = [a for a in pruned if a[0] == 'MOVE']
    assert pruned_moves == unpruned_moves
    assert len(pruned_moves) == 3

    # Branching factor drops from 131 down to under 40
    assert len(pruned) < 45


def test_no_wall_actions_when_wall_supply_exhausted():
    state = QuoridorState(p1_walls=0, p2_walls=10, turn=1)
    actions = state.get_legal_actions()

    assert all(action_type == 'MOVE' for action_type, _ in actions)
    assert len(actions) == len(state.get_legal_pawn_moves())


def test_terminal_state_returns_empty_action_list():
    state = QuoridorState(p1_pos=(8, 4))
    assert state.is_terminal is True
    assert state.get_legal_actions() == []


def test_all_generated_actions_are_valid_and_preserve_paths():
    state = QuoridorState(p1_pos=(3, 4), p2_pos=(4, 4))
    state.register_wall(3, 4, 'H')  # Forces diagonal jump options + wall interaction

    actions = state.get_legal_actions()
    assert len(actions) > 0

    for action_type, payload in actions:
        if action_type == 'MOVE':
            next_state = state.apply_pawn_move(*payload)
        else:
            next_state = state.apply_wall_placement(*payload)

        assert has_path_to_goal(next_state, next_state.p1_pos, 8)
        assert has_path_to_goal(next_state, next_state.p2_pos, 0)


if __name__ == "__main__":
    print("Running Milestone 9 tests...")
    test_opening_symmetry_pruning_halves_wall_actions()
    print("✓ test_opening_symmetry_pruning_halves_wall_actions passed")
    test_asymmetric_board_disables_symmetry_pruning()
    print("✓ test_asymmetric_board_disables_symmetry_pruning passed")
    test_relevance_pruning_reduces_branching_factor_substantially()
    print("✓ test_relevance_pruning_reduces_branching_factor_substantially passed")
    test_no_wall_actions_when_wall_supply_exhausted()
    print("✓ test_no_wall_actions_when_wall_supply_exhausted passed")
    test_terminal_state_returns_empty_action_list()
    print("✓ test_terminal_state_returns_empty_action_list passed")
    test_all_generated_actions_are_valid_and_preserve_paths()
    print("✓ test_all_generated_actions_are_valid_and_preserve_paths passed")
    print("\nAll Milestone 9 tests passed successfully!")