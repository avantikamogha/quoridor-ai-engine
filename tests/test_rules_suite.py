import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState


def test_terminal_condition_p1_win():
    # P1 reaches row 8
    state = QuoridorState(p1_pos=(7, 4), p2_pos=(3, 4), turn=1)
    assert not state.is_terminal
    assert state.winner is None

    next_state = state.apply_pawn_move(8, 4)
    assert next_state.is_terminal
    assert next_state.winner == 1
    assert next_state.get_legal_pawn_moves() == []
    assert next_state.get_legal_actions() == []


def test_terminal_condition_p2_win():
    # P2 reaches row 0
    state = QuoridorState(p1_pos=(3, 4), p2_pos=(1, 4), turn=2)
    assert not state.is_terminal
    assert state.winner is None

    next_state = state.apply_pawn_move(0, 4)
    assert next_state.is_terminal
    assert next_state.winner == 2
    assert next_state.get_legal_actions() == []


def test_pawn_cannot_tunnel_through_walls():
    # Enclose P1 at (0, 0) with walls
    state = QuoridorState(p1_pos=(0, 0), p2_pos=(8, 8), turn=1)
    state.register_wall(0, 0, 'H')  # blocks (0,0)<->(1,0) and (0,1)<->(1,1)
    state.register_wall(0, 0, 'V')  # blocks (0,0)<->(0,1) and (1,0)<->(1,1)

    moves = state.get_legal_pawn_moves()
    # P1 has zero legal pawn moves
    assert moves == []


def test_jump_boundary_overshoot():
    # Place pawns in the middle of the board against the West boundary (col 0)
    # Neither player is at row 8 (P1 goal) or row 0 (P2 goal)
    state = QuoridorState(p1_pos=(4, 1), p2_pos=(4, 0), turn=1)
    moves = state.get_legal_pawn_moves()

    # Straight jump West to (4, -1) is off-board
    assert not any(c < 0 or r < 0 for r, c in moves)

    # Must sidestep diagonally onto North (3, 0) and South (5, 0)
    assert (3, 0) in moves
    assert (5, 0) in moves
    assert (4, 0) not in moves  # Cannot land on opponent


def test_total_actions_enumeration():
    # Fresh game state: P1 has 3 pawn moves and 128 wall spots (8x8x2 = 128)
    state = QuoridorState()
    actions = state.get_legal_actions()
    pawn_actions = [a for a in actions if a[0] == 'MOVE']
    wall_actions = [a for a in actions if a[0] == 'WALL']

    assert len(pawn_actions) == 3
    assert len(wall_actions) == 128
    assert len(actions) == 131


if __name__ == "__main__":
    print("Running Milestone 5 Rules Suite...")
    test_terminal_condition_p1_win()
    print("✓ test_terminal_condition_p1_win passed")
    test_terminal_condition_p2_win()
    print("✓ test_terminal_condition_p2_win passed")
    test_pawn_cannot_tunnel_through_walls()
    print("✓ test_pawn_cannot_tunnel_through_walls passed")
    test_jump_boundary_overshoot()
    print("✓ test_jump_boundary_overshoot passed")
    test_total_actions_enumeration()
    print("✓ test_total_actions_enumeration passed")
    print("\nPhase 1 (Milestones 1–5) fully validated and complete!")