"""Milestone 13 verification tests for Depth-2 Minimax and search instrumentation."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState
from src.agents.minimax import MinimaxAgent


def test_minimax_depth2_blocks_opponent_winning_jump():
    """Verify Depth-2 Minimax sees an opponent's 2-ply win and blocks it with a wall.

    Setup:
      - P2 is at (1, 4), just 1 step away from its goal row 0!
      - P1 is at (3, 4) with walls available.
      - Any pawn move by P1 allows P2 to step (1, 4) -> (0, 4) on ply 2 and win (-100,000).
      - Depth-2 Minimax must place a horizontal wall at row 0 ((0, 3, 'H') or (0, 4, 'H'))
        to block P2's winning dash.
    """
    state = QuoridorState(p1_pos=(3, 4), p2_pos=(1, 4), p1_walls=5, p2_walls=5, turn=1)
    agent = MinimaxAgent(depth=2, wall_weight=1.15)

    action = agent.choose_action(state)
    assert action[0] == 'WALL'
    wr, wc, ori = action[1]
    assert ori == 'H' and wr == 0 and wc in (3, 4)
    assert agent.last_search_stats["best_score"] > -50_000

def test_minimax_takes_immediate_win_over_slower_win():
    state = QuoridorState(p1_pos=(7, 4), p2_pos=(5, 4), turn=1)
    agent = MinimaxAgent(depth=2)

    action = agent.choose_action(state)
    assert action == ('MOVE', (8, 4))
    assert agent.last_search_stats["best_score"] == 100_001.0


def test_minimax_instrumentation_tracks_nodes_and_time():
    state = QuoridorState()
    agent = MinimaxAgent(depth=2)

    _ = agent.choose_action(state)
    stats = agent.last_search_stats

    assert stats["nodes_explored"] > 100
    assert stats["leaf_evaluations"] >= 100
    assert stats["time_elapsed"] > 0.0
    assert "best_score" in stats


def test_minimax_depth2_defeats_path_follower():
    from src.agents.baselines import PathFollowerAgent

    # P1 starts 1 step behind P2 (0, 4 vs 7, 4) -> must use tactical walls to win
    state = QuoridorState(p1_pos=(0, 4), p2_pos=(7, 4), p1_walls=6, p2_walls=0, turn=1)
    state.register_wall(0, 4, 'H')

    p1 = MinimaxAgent(depth=2, wall_weight=0.8, seed=42)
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
    print("Running Milestone 13 tests...")
    test_minimax_depth2_blocks_opponent_winning_jump()
    print("✓ test_minimax_depth2_blocks_opponent_winning_jump passed")
    test_minimax_takes_immediate_win_over_slower_win()
    print("✓ test_minimax_takes_immediate_win_over_slower_win passed")
    test_minimax_instrumentation_tracks_nodes_and_time()
    print("✓ test_minimax_instrumentation_tracks_nodes_and_time passed")
    test_minimax_depth2_defeats_path_follower()
    print("✓ test_minimax_depth2_defeats_path_follower passed")
    print("\nAll Milestone 13 tests passed successfully!")