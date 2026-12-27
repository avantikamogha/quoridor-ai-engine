"""Milestone 15 verification tests: Move Ordering, Depth 3 Search & Time-Bounded Deepening."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState
from src.agents.alphabeta import AlphaBetaAgent


def test_move_ordering_places_advancing_pawns_and_blocking_walls_first():
    state = QuoridorState(p1_pos=(2, 4), p2_pos=(6, 4), p1_walls=8, p2_walls=8, turn=1)
    agent = AlphaBetaAgent(depth=3, use_move_ordering=True)

    raw_actions = state.get_legal_actions()
    ordered_actions = agent._order_actions(state, raw_actions)

    # First move must be P1's fastest forward step (3, 4)
    assert ordered_actions[0] == ('MOVE', (3, 4))

    # All pawn moves precede wall placements
    first_wall_idx = next(i for i, a in enumerate(ordered_actions) if a[0] == 'WALL')
    assert all(a[0] == 'MOVE' for a in ordered_actions[:first_wall_idx])

    # First wall placed in order must cut P2's vertical path along column 4 ((5, 3, 'H') or (5, 4, 'H'))
    first_wall = ordered_actions[first_wall_idx]
    assert first_wall in (('WALL', (5, 3, 'H')), ('WALL', (5, 4, 'H')))


def test_move_ordering_preserves_exact_minimax_score_and_reduces_nodes_at_depth_3():
    state = QuoridorState(p1_pos=(2, 4), p2_pos=(6, 4), p1_walls=7, p2_walls=7, turn=1)
    state.register_wall(2, 3, 'H')
    state.register_wall(5, 4, 'H')

    unordered = AlphaBetaAgent(depth=3, use_move_ordering=False, seed=42)
    ordered = AlphaBetaAgent(depth=3, use_move_ordering=True, seed=42)

    unordered.choose_action(state)
    ordered.choose_action(state)

    # Exact same minimax value at Depth 3
    assert abs(
        ordered.last_search_stats["best_score"] - unordered.last_search_stats["best_score"]
    ) < 1e-9

    # Move ordering induces substantially more cutoffs and explores fewer nodes
    u_nodes = unordered.last_search_stats["nodes_explored"]
    o_nodes = ordered.last_search_stats["nodes_explored"]
    print(
        f"  [Depth-3 Ordering Gain] Unordered nodes={int(u_nodes):,} -> "
        f"Ordered nodes={int(o_nodes):,} ({(1 - o_nodes / u_nodes) * 100:.1f}% reduction)"
    )
    assert o_nodes < u_nodes


def test_depth_3_operational_latency_under_1_5_seconds():
    state = QuoridorState(p1_pos=(2, 4), p2_pos=(6, 4), p1_walls=8, p2_walls=8, turn=1)
    agent = AlphaBetaAgent(depth=3, use_move_ordering=True, seed=42)

    action = agent.choose_action(state)
    assert action is not None
    assert agent.last_search_stats["time_elapsed"] < 1.5


def test_iterative_deepening_respects_1_5s_budget_even_with_deep_target():
    state = QuoridorState(p1_pos=(2, 4), p2_pos=(6, 4), p1_walls=8, p2_walls=8, turn=1)
    # Request depth 5 with a strict 0.5s budget -> must return safely within budget
    agent = AlphaBetaAgent(depth=5, use_move_ordering=True, max_time_sec=0.5, seed=42)

    action = agent.choose_action(state)
    assert action is not None
    assert agent.last_search_stats["completed_depth"] >= 2
    assert agent.last_search_stats["time_elapsed"] < 1.0


if __name__ == "__main__":
    print("Running Milestone 15 tests...")
    test_move_ordering_places_advancing_pawns_and_blocking_walls_first()
    print("✓ test_move_ordering_places_advancing_pawns_and_blocking_walls_first passed")
    test_move_ordering_preserves_exact_minimax_score_and_reduces_nodes_at_depth_3()
    print("✓ test_move_ordering_preserves_exact_minimax_score_and_reduces_nodes_at_depth_3 passed")
    test_depth_3_operational_latency_under_1_5_seconds()
    print("✓ test_depth_3_operational_latency_under_1_5_seconds passed")
    test_iterative_deepening_respects_1_5s_budget_even_with_deep_target()
    print("✓ test_iterative_deepening_respects_1_5s_budget_even_with_deep_target passed")
    print("\nAll Milestone 15 tests passed! Phase 3 (Milestones 11–15) is complete.")