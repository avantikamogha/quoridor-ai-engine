"""Verification tests for Agent 0: Path-Follower (Baseline) and Agent 1: Greedy (Depth-1)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState
from src.agents.baselines import PathFollowerAgent, GreedyAgent


def test_agent0_follows_shortest_path_and_never_places_walls():
    state = QuoridorState()
    agent0 = PathFollowerAgent()

    action = agent0.choose_action(state)
    assert action == ('MOVE', (1, 4))


def test_agent0_handles_head_on_pawn_jump_collision():
    # P1 at (3, 4), P2 directly blocking at (4, 4) -> Agent 0 must jump to (5, 4)
    state = QuoridorState(p1_pos=(3, 4), p2_pos=(4, 4), turn=1)
    agent0 = PathFollowerAgent()

    action = agent0.choose_action(state)
    assert action == ('MOVE', (5, 4))


def test_agent1_places_high_impact_wall_over_single_step():
    # Legal U-pocket around P2 at (6, 4) with South exit open at row 8:
    # (6, 3, 'V') and (6, 5, 'V') block rows 6 & 7 on the sides;
    # placing (5, 4, 'H') caps the North exit and forces a 4-step South backtrack (+2.85 net gain).
    state = QuoridorState(p1_pos=(0, 2), p2_pos=(6, 4), p1_walls=10, p2_walls=10, turn=1)
    state.register_wall(6, 3, 'V')
    state.register_wall(6, 5, 'V')

    agent1 = GreedyAgent(wall_weight=1.15)
    action = agent1.choose_action(state)
    assert action == ('WALL', (5, 4, 'H'))


def test_agent1_takes_immediate_winning_step():
    state = QuoridorState(p1_pos=(7, 4), p2_pos=(1, 4), turn=1)
    agent1 = GreedyAgent()

    action = agent1.choose_action(state)
    assert action == ('MOVE', (8, 4))


def test_agent1_beats_agent0_in_simulated_match():
    """Verify Agent 1 uses walls tactically to overcome a 1-step deficit and beat Agent 0."""
    # P1 starts at (0, 4) with a wall blocking its direct lane (0, 4, 'H') -> 9 steps from goal;
    # P2 (Agent 0) starts at (7, 4) -> 7 steps from goal (2-step lead, no walls).
    # Agent 0 would win 7-to-9 without walls, so Agent 1 MUST use walls to win.
    state = QuoridorState(p1_pos=(0, 4), p2_pos=(7, 4), p1_walls=10, p2_walls=0, turn=1)
    state.register_wall(0, 4, 'H')

    p1 = GreedyAgent(wall_weight=0.5, seed=42)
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
    print("Running Milestone 12 tests...")
    test_agent0_follows_shortest_path_and_never_places_walls()
    print("✓ test_agent0_follows_shortest_path_and_never_places_walls passed")
    test_agent0_handles_head_on_pawn_jump_collision()
    print("✓ test_agent0_handles_head_on_pawn_jump_collision passed")
    test_agent1_places_high_impact_wall_over_single_step()
    print("✓ test_agent1_places_high_impact_wall_over_single_step passed")
    test_agent1_takes_immediate_winning_step()
    print("✓ test_agent1_takes_immediate_winning_step passed")
    test_agent1_beats_agent0_in_simulated_match()
    print("✓ test_agent1_beats_agent0_in_simulated_match passed (Agent 1 defeated Agent 0)")
    print("\nAll Milestone 12 tests passed successfully!")