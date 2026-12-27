import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState


def test_initial_p1_moves():
    state = QuoridorState()
    moves = state.get_orthogonal_moves()
    # At (0, 4), North is off-board. Moves: South (1,4), East (0,5), West (0,3)
    assert set(moves) == {(1, 4), (0, 5), (0, 3)}


def test_wall_blocks_orthogonal_move():
    state = QuoridorState()
    # Horizontal wall at (0, 4) blocks (0,4) <-> (1,4)
    state.register_wall(0, 4, 'H')
    moves = state.get_orthogonal_moves()
    # South move is now blocked
    assert (1, 4) not in moves
    assert set(moves) == {(0, 5), (0, 3)}


def test_corner_movement_bounds():
    # Move P1 to corner (0, 0)
    state = QuoridorState(p1_pos=(0, 0), turn=1)
    moves = state.get_orthogonal_moves()
    # Only South (1,0) and East (0,1)
    assert set(moves) == {(1, 0), (0, 1)}


def test_apply_pawn_move_updates_state():
    state = QuoridorState()
    next_state = state.apply_pawn_move(1, 4)
    assert next_state.p1_pos == (1, 4)
    assert next_state.turn == 2
    # Verify immutability: original state unchanged
    assert state.p1_pos == (0, 4)
    assert state.turn == 1


if __name__ == "__main__":
    print("Running Milestone 2 tests...")
    test_initial_p1_moves()
    print("✓ test_initial_p1_moves passed")
    test_wall_blocks_orthogonal_move()
    print("✓ test_wall_blocks_orthogonal_move passed")
    test_corner_movement_bounds()
    print("✓ test_corner_movement_bounds passed")
    test_apply_pawn_move_updates_state()
    print("✓ test_apply_pawn_move_updates_state passed")
    print("\nAll Milestone 2 tests passed successfully!")