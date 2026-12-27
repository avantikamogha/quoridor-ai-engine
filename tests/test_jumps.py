import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState


def test_straight_jump_over_opponent():
    # P1 at (3, 4), P2 at (4, 4). P1 jumps South over P2 to (5, 4)
    state = QuoridorState(p1_pos=(3, 4), p2_pos=(4, 4), turn=1)
    moves = state.get_legal_pawn_moves()
    
    assert (5, 4) in moves
    assert (4, 4) not in moves  # Cannot land on opponent
    # Plus normal orthogonal moves to West, East, North:
    assert (3, 3) in moves
    assert (3, 5) in moves
    assert (2, 4) in moves


def test_diagonal_jump_when_wall_behind_opponent():
    # P1 at (3, 4), P2 at (4, 4)
    # Horizontal wall placed at (4, 4) blocks (4,4) <-> (5,4)
    state = QuoridorState(p1_pos=(3, 4), p2_pos=(4, 4), turn=1)
    state.register_wall(4, 4, 'H')
    
    moves = state.get_legal_pawn_moves()
    
    # Straight jump (5, 4) must be blocked
    assert (5, 4) not in moves
    # Diagonal jump options to left and right of opponent:
    assert (4, 3) in moves
    assert (4, 5) in moves


def test_diagonal_jump_when_opponent_at_board_edge():
    # P2 at South edge (8, 4), P1 directly above at (7, 4)
    state = QuoridorState(p1_pos=(7, 4), p2_pos=(8, 4), turn=1)
    moves = state.get_legal_pawn_moves()
    
    # Straight jump off-board is impossible
    assert (9, 4) not in moves
    # Can sidestep onto edge cells beside P2:
    assert (8, 3) in moves
    assert (8, 5) in moves


def test_diagonal_jump_blocked_by_side_wall():
    # P1 at (3, 4), P2 at (4, 4). Wall behind P2.
    state = QuoridorState(p1_pos=(3, 4), p2_pos=(4, 4), turn=1)
    state.register_wall(4, 4, 'H')
    
    # Add a vertical wall blocking P2 from moving East: (4, 4) <-> (4, 5)
    # Vertical wall at (4, 4) blocks (4,4)<->(4,5) and (5,4)<->(5,5)
    state.register_wall(4, 4, 'V')
    
    moves = state.get_legal_pawn_moves()
    
    # East diagonal blocked, West diagonal open
    assert (4, 5) not in moves
    assert (4, 3) in moves


if __name__ == "__main__":
    print("Running Milestone 3 tests...")
    test_straight_jump_over_opponent()
    print("✓ test_straight_jump_over_opponent passed")
    test_diagonal_jump_when_wall_behind_opponent()
    print("✓ test_diagonal_jump_when_wall_behind_opponent passed")
    test_diagonal_jump_when_opponent_at_board_edge()
    print("✓ test_diagonal_jump_when_opponent_at_board_edge passed")
    test_diagonal_jump_blocked_by_side_wall()
    print("✓ test_diagonal_jump_blocked_by_side_wall passed")
    print("\nAll Milestone 3 tests passed successfully!")