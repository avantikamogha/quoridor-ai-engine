import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.state import QuoridorState
from src.renderer import render_ascii

def test_initial_state():
    state = QuoridorState()
    assert state.p1_pos == (0, 4)
    assert state.p2_pos == (8, 4)
    assert state.p1_walls == 10
    assert not state.is_blocked(0, 4, 1, 4)

def test_horizontal_wall_blocks_edges():
    state = QuoridorState()
    state.register_wall(0, 4, 'H')
    # Blocks vertical crossing for (0,4)<->(1,4) and (0,5)<->(1,5)
    assert state.is_blocked(0, 4, 1, 4)
    assert state.is_blocked(1, 4, 0, 4)
    assert state.is_blocked(0, 5, 1, 5)
    assert not state.is_blocked(0, 3, 1, 3)

if __name__ == "__main__":
    print("Running Milestone 1 tests...")
    test_initial_state()
    print("✓ test_initial_state passed")
    
    test_horizontal_wall_blocks_edges()
    print("✓ test_horizontal_wall_blocks_edges passed")

    # Optional: visually check the board renderer
    print("\nVisual Board Smoke Test:")
    sample_state = QuoridorState()
    sample_state.register_wall(0, 4, 'H')
    print(render_ascii(sample_state))
    
    print("\nAll Milestone 1 tests passed successfully!")