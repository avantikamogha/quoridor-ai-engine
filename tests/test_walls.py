import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState


def test_valid_wall_placement():
    state = QuoridorState()
    assert state.can_place_wall(3, 3, 'H')
    next_state = state.apply_wall_placement(3, 3, 'H')
    assert (3, 3, 'H') in next_state.placed_walls
    assert next_state.p1_walls == 9
    assert next_state.turn == 2


def test_wall_cross_collision():
    # H wall at (3, 3) prevents V wall at (3, 3)
    state = QuoridorState()
    state.register_wall(3, 3, 'H')
    assert not state.can_place_wall(3, 3, 'V')


def test_collinear_wall_overlaps():
    state = QuoridorState()
    state.register_wall(2, 2, 'H')
    # Adjacent H walls sharing a segment
    assert not state.can_place_wall(2, 1, 'H')
    assert not state.can_place_wall(2, 3, 'H')
    # Non-overlapping H wall along the same row
    assert state.can_place_wall(2, 4, 'H')

    state.register_wall(4, 4, 'V')
    # Adjacent V walls sharing a segment
    assert not state.can_place_wall(3, 4, 'V')
    assert not state.can_place_wall(5, 4, 'V')
    # Non-overlapping V wall along the same column
    assert state.can_place_wall(6, 4, 'V')


def test_wall_out_of_bounds():
    state = QuoridorState()
    # Intersections range from 0 to 7
    assert not state.can_place_wall(-1, 0, 'H')
    assert not state.can_place_wall(0, 8, 'H')
    assert not state.can_place_wall(8, 0, 'V')


def test_wall_depleted():
    state = QuoridorState(p1_walls=0, turn=1)
    assert not state.can_place_wall(0, 0, 'H')


if __name__ == "__main__":
    print("Running Milestone 4 tests...")
    test_valid_wall_placement()
    print("✓ test_valid_wall_placement passed")
    test_wall_cross_collision()
    print("✓ test_wall_cross_collision passed")
    test_collinear_wall_overlaps()
    print("✓ test_collinear_wall_overlaps passed")
    test_wall_out_of_bounds()
    print("✓ test_wall_out_of_bounds passed")
    test_wall_depleted()
    print("✓ test_wall_depleted passed")
    print("\nAll Milestone 4 tests passed successfully!")