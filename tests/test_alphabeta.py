"""Milestone 14 verification tests: Alpha-Beta exact equivalence & node-reduction check."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState
from src.agents.minimax import MinimaxAgent
from src.agents.alphabeta import AlphaBetaAgent


def _build_test_positions():
    # 1. Opening symmetric board
    s1 = QuoridorState()

    # 2. Mid-game tactical board with existing walls
    s2 = QuoridorState(p1_pos=(2, 4), p2_pos=(6, 4), p1_walls=8, p2_walls=8, turn=1)
    s2.register_wall(2, 3, 'H')
    s2.register_wall(5, 4, 'H')

    # 3. Urgent defensive block position (P2 1 step from goal)
    s3 = QuoridorState(p1_pos=(3, 4), p2_pos=(1, 4), p1_walls=5, p2_walls=5, turn=1)

    return [
        ("Opening Board", s1),
        ("Mid-Game Board", s2),
        ("Defensive Block", s3),
    ]


def test_alphabeta_matches_minimax_exactly_at_depth_2():
    """Assert Alpha-Beta returns the exact same score and action as Minimax at Depth 2."""
    for label, state in _build_test_positions():
        mm = MinimaxAgent(depth=2, wall_weight=1.15, seed=42)
        ab = AlphaBetaAgent(depth=2, wall_weight=1.15, seed=42)

        mm_action = mm.choose_action(state)
        ab_action = ab.choose_action(state)

        assert ab_action == mm_action, (
            f"Action mismatch on {label}: Minimax={mm_action}, AlphaBeta={ab_action}"
        )
        assert abs(
            ab.last_search_stats["best_score"] - mm.last_search_stats["best_score"]
        ) < 1e-9, f"Score mismatch on {label}"


def test_alphabeta_explores_significantly_fewer_nodes():
    """Verify Alpha-Beta achieves substantial pruning across test positions."""
    total_mm_nodes = 0.0
    total_ab_nodes = 0.0

    for label, state in _build_test_positions():
        mm = MinimaxAgent(depth=2, wall_weight=1.15, seed=42)
        ab = AlphaBetaAgent(depth=2, wall_weight=1.15, seed=42)

        mm.choose_action(state)
        ab.choose_action(state)

        mm_nodes = mm.last_search_stats["nodes_explored"]
        ab_nodes = ab.last_search_stats["nodes_explored"]
        total_mm_nodes += mm_nodes
        total_ab_nodes += ab_nodes

        assert ab_nodes < mm_nodes, f"Expected pruning on {label}: AB={ab_nodes}, MM={mm_nodes}"
        assert ab.last_search_stats["cutoffs"] > 0

    reduction_pct = (1.0 - (total_ab_nodes / total_mm_nodes)) * 100.0
    print(
        f"  [Depth-2 Pruning Summary] Minimax nodes={int(total_mm_nodes):,} -> "
        f"Alpha-Beta nodes={int(total_ab_nodes):,} ({reduction_pct:.1f}% reduction)"
    )
    assert reduction_pct > 40.0


def test_alphabeta_plays_complete_game_at_depth_2():
    from src.agents.baselines import PathFollowerAgent

    state = QuoridorState(p1_pos=(0, 4), p2_pos=(7, 4), p1_walls=6, p2_walls=0, turn=1)
    state.register_wall(0, 4, 'H')

    p1 = AlphaBetaAgent(depth=2, wall_weight=0.8, seed=42)
    p2 = PathFollowerAgent()

    plies = 0
    while not state.is_terminal and plies < 120:
        agent = p1 if state.turn == 1 else p2
        action_type, payload = agent.choose_action(state)
        state = (
            state.apply_pawn_move(*payload)
            if action_type == 'MOVE'
            else state.apply_wall_placement(*payload)
        )
        plies += 1

    assert state.is_terminal
    assert state.winner == 1


if __name__ == "__main__":
    print("Running Milestone 14 tests...")
    test_alphabeta_matches_minimax_exactly_at_depth_2()
    print("✓ test_alphabeta_matches_minimax_exactly_at_depth_2 passed")
    test_alphabeta_explores_significantly_fewer_nodes()
    print("✓ test_alphabeta_explores_significantly_fewer_nodes passed")
    test_alphabeta_plays_complete_game_at_depth_2()
    print("✓ test_alphabeta_plays_complete_game_at_depth_2 passed")
    print("\nAll Milestone 14 tests passed successfully!")