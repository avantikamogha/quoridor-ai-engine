"""Milestone 10 verification suite: Path Preservation, Choke-Points & Engine Stress Tests."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import random
from src.state import QuoridorState
from src.pathfinding import (
    shortest_path_length,
    astar_shortest_path_length,
    has_path_to_goal,
)


def _assert_both_players_have_valid_paths(state: QuoridorState) -> None:
    d1_bfs = shortest_path_length(state, state.p1_pos, 8)
    d2_bfs = shortest_path_length(state, state.p2_pos, 0)
    d1_astar = astar_shortest_path_length(state, state.p1_pos, 8)
    d2_astar = astar_shortest_path_length(state, state.p2_pos, 0)

    assert d1_bfs is not None, f"P1 sealed off at {state.p1_pos}!"
    assert d2_bfs is not None, f"P2 sealed off at {state.p2_pos}!"
    assert d1_bfs == d1_astar, f"BFS/A* mismatch for P1: {d1_bfs} vs {d1_astar}"
    assert d2_bfs == d2_astar, f"BFS/A* mismatch for P2: {d2_bfs} vs {d2_astar}"


def test_chokepoint_single_corridor_seal_rejection():
    """Verify that sealing the sole remaining 1-cell bottleneck is strictly excluded."""
    state = QuoridorState(p1_pos=(1, 4), p2_pos=(7, 4), p1_walls=5, p2_walls=5)
    # Build a horizontal barrier across row 3/4 leaving only column 8 open
    for wc in (0, 2, 4, 6):
        state.register_wall(3, wc, 'H')
    # Force column 8 bottleneck upward via vertical wall at (2, 7, 'V')
    state.register_wall(2, 7, 'V')

    # Snapshot state before exhaustive move generation
    edges_snapshot = frozenset(state.blocked_edges)
    walls_snapshot = frozenset(state.placed_walls)

    # Full unpruned generation checks all 128 candidate wall slots
    all_actions = state.get_legal_actions(prune_symmetry=False, prune_irrelevant=False)

    # Verify zero rollback leakage after testing ~110 candidate walls
    assert frozenset(state.blocked_edges) == edges_snapshot
    assert frozenset(state.placed_walls) == walls_snapshot

    # (1, 7, 'H') seals the final corridor at (1, 8)<->(2, 8) -> MUST be excluded
    assert ('WALL', (1, 7, 'H')) not in all_actions

    # Every generated action must preserve paths for both players
    for action_type, payload in all_actions:
        next_state = (
            state.apply_pawn_move(*payload)
            if action_type == 'MOVE'
            else state.apply_wall_placement(*payload)
        )
        _assert_both_players_have_valid_paths(next_state)


def test_mutual_near_enclosure_double_pocket():
    """Both players trapped inside tight opposing U-pockets with single-cell exits."""
    state = QuoridorState(p1_pos=(2, 4), p2_pos=(6, 4), p1_walls=4, p2_walls=4)
    # P1 pocket opening North
    state.register_wall(2, 4, 'H')
    state.register_wall(1, 3, 'V')
    state.register_wall(1, 5, 'V')
    # P2 pocket opening South
    state.register_wall(5, 4, 'H')
    state.register_wall(6, 3, 'V')
    state.register_wall(6, 5, 'V')

    _assert_both_players_have_valid_paths(state)

    actions = state.get_legal_actions(prune_symmetry=False, prune_irrelevant=False)
    for action_type, payload in actions:
        next_state = (
            state.apply_pawn_move(*payload)
            if action_type == 'MOVE'
            else state.apply_wall_placement(*payload)
        )
        _assert_both_players_have_valid_paths(next_state)


def test_randomized_self_play_path_preservation_invariant(
    num_games: int = 25,
    max_plies: int = 90,
    seed: int = 42,
):
    """Simulate full games with heavy wall placement and verify every generated branch."""
    rng = random.Random(seed)
    total_states_checked = 0
    total_transitions_verified = 0

    for game_idx in range(num_games):
        state = QuoridorState()

        for ply in range(max_plies):
            if state.is_terminal:
                break

            # Alternate between pruned (search-mode) and unpruned (exhaustive) generation
            use_pruning = (ply % 2 == 0)
            actions = state.get_legal_actions(
                prune_symmetry=use_pruning,
                prune_irrelevant=use_pruning,
            )
            assert len(actions) > 0, f"Deadlock in non-terminal state at game {game_idx}, ply {ply}"
            total_states_checked += 1

            # Every single action returned by get_legal_actions must preserve valid paths
            for action_type, payload in actions:
                next_state = (
                    state.apply_pawn_move(*payload)
                    if action_type == 'MOVE'
                    else state.apply_wall_placement(*payload)
                )
                assert has_path_to_goal(next_state, next_state.p1_pos, 8), (
                    f"Illegal P1 seal leaked into legal actions: {(action_type, payload)}"
                )
                assert has_path_to_goal(next_state, next_state.p2_pos, 0), (
                    f"Illegal P2 seal leaked into legal actions: {(action_type, payload)}"
                )
                total_transitions_verified += 1

            # Bias toward wall placement (70%) until walls run out to stress dense boards
            wall_actions = [a for a in actions if a[0] == 'WALL']
            move_actions = [a for a in actions if a[0] == 'MOVE']

            if wall_actions and rng.random() < 0.70:
                chosen_type, chosen_payload = rng.choice(wall_actions)
            else:
                chosen_type, chosen_payload = rng.choice(move_actions)

            state = (
                state.apply_pawn_move(*chosen_payload)
                if chosen_type == 'MOVE'
                else state.apply_wall_placement(*chosen_payload)
            )
            _assert_both_players_have_valid_paths(state)

    assert total_transitions_verified > 1_000


if __name__ == "__main__":
    print("Running Milestone 10 Path Preservation & Engine Stress Suite...")
    test_chokepoint_single_corridor_seal_rejection()
    print("✓ test_chokepoint_single_corridor_seal_rejection passed")
    test_mutual_near_enclosure_double_pocket()
    print("✓ test_mutual_near_enclosure_double_pocket passed")
    test_randomized_self_play_path_preservation_invariant()
    print("✓ test_randomized_self_play_path_preservation_invariant passed (25 dense games verified)")
    print("\nAll Milestone 10 tests passed! Phase 2 (Milestones 6–10) is complete.")