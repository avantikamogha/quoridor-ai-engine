"""Milestone 11: Static Heuristic Evaluation Function & Wall-Weight Calibration."""

from typing import Dict, List
from src.state import QuoridorState
from src.pathfinding import shortest_path_length

TERMINAL_WIN_SCORE: float = 100_000.0
TERMINAL_LOSS_SCORE: float = -100_000.0
DEFAULT_WALL_WEIGHT: float = 1.15  # Calibrated sweet spot in [0.5, 2.0]


def evaluate_state(
    state: QuoridorState,
    ai_player: int,
    wall_weight: float = DEFAULT_WALL_WEIGHT,
) -> float:
    """Evaluate `state` from the perspective of `ai_player` (1 or 2).

    Formula:
        f(s) = d_opp - d_ai + lambda * (W_ai - W_opp)

    Where:
        - d_opp: shortest BFS path length from opponent to their goal row
        - d_ai:  shortest BFS path length from AI to its goal row
        - W_ai, W_opp: remaining wall supplies
        - lambda (wall_weight): calibrated value of retaining 1 wall (in steps)
    """
    if ai_player not in (1, 2):
        raise ValueError(f"Invalid ai_player: {ai_player}. Expected 1 or 2.")

    # 1. Dominant terminal rewards (fast exit, no BFS needed)
    winner = state.winner
    if winner is not None:
        return TERMINAL_WIN_SCORE if winner == ai_player else TERMINAL_LOSS_SCORE

    # 2. Shortest path distances to respective goal rows
    d_p1 = shortest_path_length(state, state.p1_pos, 8)
    d_p2 = shortest_path_length(state, state.p2_pos, 0)

    if d_p1 is None or d_p2 is None:
        raise ValueError("Invalid board state encountered: a player has no path to goal.")

    if ai_player == 1:
        d_ai, d_opp = d_p1, d_p2
        w_ai, w_opp = state.p1_walls, state.p2_walls
    else:
        d_ai, d_opp = d_p2, d_p1
        w_ai, w_opp = state.p2_walls, state.p1_walls

    return float(d_opp - d_ai) + wall_weight * float(w_ai - w_opp)


def calibrate_wall_weight(
    lambdas: List[float] = [0.5, 0.8, 1.0, 1.15, 1.5, 2.0],
) -> List[Dict[str, float]]:
    """Compare net heuristic gain across lambda values for 1-step vs. 2-step wall detours.

    Used to verify that lambda sits in the threshold where:
      - A trivial 1-step delay is NOT worth spending a wall (net gain < 0)
      - A strong 2-step+ delay IS worth spending a wall (net gain > 0)
    """
    
    # P1 on col 2 (unaffected by walls around col 4/5); P2 on col 4 heading North to row 0
    base_state = QuoridorState(p1_pos=(2, 2), p2_pos=(6, 4), p1_walls=10, p2_walls=10, turn=1)

    # Weak wall: (5, 4, 'H') blocks (6,4)->(5,4) and (6,5)->(5,5), delaying P2 by 1 step (6 -> 7)
    weak_wall_state = base_state.apply_wall_placement(5, 4, 'H')

    # Strong wall: with (5, 3, 'V') already blocking (6,3)<->(6,4), placing (5, 4, 'H')
    # forces P2 to step East twice around (6,5) -> delays P2 by 2 steps (6 -> 8)
    setup_state = QuoridorState(p1_pos=(2, 2), p2_pos=(6, 4), p1_walls=10, p2_walls=10, turn=1)
    setup_state.register_wall(5, 3, 'V')
    strong_wall_state = setup_state.apply_wall_placement(5, 4, 'H')

    results: List[Dict[str, float]] = []
    for lam in lambdas:
        gain_1step = evaluate_state(weak_wall_state, 1, lam) - evaluate_state(base_state, 1, lam)
        gain_2step = evaluate_state(strong_wall_state, 1, lam) - evaluate_state(setup_state, 1, lam)
        results.append({
            "lambda": lam,
            "net_gain_1_step_delay": round(gain_1step, 3),
            "net_gain_2_step_delay": round(gain_2step, 3),
        })
    return results