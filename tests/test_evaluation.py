"""Milestone 11 verification tests for heuristic evaluation and lambda calibration."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState
from src.evaluation import (
    evaluate_state,
    calibrate_wall_weight,
    TERMINAL_WIN_SCORE,
    TERMINAL_LOSS_SCORE,
    DEFAULT_WALL_WEIGHT,
)


def test_symmetric_initial_board_evaluates_to_zero():
    state = QuoridorState()
    assert evaluate_state(state, ai_player=1) == 0.0
    assert evaluate_state(state, ai_player=2) == 0.0


def test_terminal_states_return_dominant_rewards():
    p1_win = QuoridorState(p1_pos=(8, 4), p2_pos=(1, 4))
    assert evaluate_state(p1_win, ai_player=1) == TERMINAL_WIN_SCORE
    assert evaluate_state(p1_win, ai_player=2) == TERMINAL_LOSS_SCORE

    p2_win = QuoridorState(p1_pos=(7, 4), p2_pos=(0, 4))
    assert evaluate_state(p2_win, ai_player=2) == TERMINAL_WIN_SCORE
    assert evaluate_state(p2_win, ai_player=1) == TERMINAL_LOSS_SCORE


def test_perspective_antisymmetry():
    state = QuoridorState(p1_pos=(3, 4), p2_pos=(6, 4), p1_walls=9, p2_walls=7)
    score_p1 = evaluate_state(state, ai_player=1)
    score_p2 = evaluate_state(state, ai_player=2)
    assert score_p1 == -score_p2


def test_exact_heuristic_formula_calculation():
    # P1 at row 3 -> d_p1 = 5; P2 at row 6 -> d_p2 = 6; W_p1 = 8, W_p2 = 5, lambda = 1.2
    # f(s) for P1 = (6 - 5) + 1.2 * (8 - 5) = 1.0 + 3.6 = 4.6
    state = QuoridorState(p1_pos=(3, 4), p2_pos=(6, 4), p1_walls=8, p2_walls=5)
    assert abs(evaluate_state(state, ai_player=1, wall_weight=1.2) - 4.6) < 1e-9


def test_default_lambda_calibration_rejects_trivial_walls_and_accepts_strong_walls():
    # Default lambda = 1.15 should sit strictly between 1.0 and 2.0
    assert 1.0 < DEFAULT_WALL_WEIGHT < 2.0

    calibration = {row["lambda"]: row for row in calibrate_wall_weight()}

    # At lambda = 0.5 (too cheap): AI wastes walls on 1-step delays
    assert calibration[0.5]["net_gain_1_step_delay"] > 0

    # At lambda = 2.0 (too expensive): AI refuses even a 2-step delay
    assert calibration[2.0]["net_gain_2_step_delay"] == 0.0

    # At calibrated lambda = 1.15: rejects 1-step waste, accepts 2-step delay
    assert calibration[DEFAULT_WALL_WEIGHT]["net_gain_1_step_delay"] < 0
    assert calibration[DEFAULT_WALL_WEIGHT]["net_gain_2_step_delay"] > 0


if __name__ == "__main__":
    print("Running Milestone 11 tests...")
    test_symmetric_initial_board_evaluates_to_zero()
    print("✓ test_symmetric_initial_board_evaluates_to_zero passed")
    test_terminal_states_return_dominant_rewards()
    print("✓ test_terminal_states_return_dominant_rewards passed")
    test_perspective_antisymmetry()
    print("✓ test_perspective_antisymmetry passed")
    test_exact_heuristic_formula_calculation()
    print("✓ test_exact_heuristic_formula_calculation passed")
    test_default_lambda_calibration_rejects_trivial_walls_and_accepts_strong_walls()
    print("✓ test_default_lambda_calibration_rejects_trivial_walls_and_accepts_strong_walls passed")

    print("\nLambda Calibration Table (1-step vs. 2-step wall detour net gain):")
    for row in calibrate_wall_weight():
        print(
            f"  lambda={row['lambda']:<4} | "
            f"1-step gain={row['net_gain_1_step_delay']:>+6.2f} | "
            f"2-step gain={row['net_gain_2_step_delay']:>+6.2f}"
        )
    print("\nAll Milestone 11 tests passed successfully!")