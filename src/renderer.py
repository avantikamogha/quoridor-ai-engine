from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.state import QuoridorState

def render_ascii(state: QuoridorState) -> str:
    lines = []
    # Column header
    lines.append("   " + " ".join(f" {c} " for c in range(9)))
    
    for r in range(9):
        # 1. Pawn and vertical barrier row
        row_str = [f"{r} "]
        for c in range(9):
            # Render pawn or empty cell
            if (r, c) == state.p1_pos:
                cell = " 1 "
            elif (r, c) == state.p2_pos:
                cell = " 2 "
            else:
                cell = " · "
            row_str.append(cell)
            
            # Render vertical boundary/wall to the right
            if c < 8:
                if state.is_blocked(r, c, r, c + 1):
                    row_str.append("█")
                else:
                    row_str.append(" ")
        lines.append("".join(row_str))
        
        # 2. Horizontal groove row
        if r < 8:
            groove_str = ["   "]
            for c in range(9):
                if state.is_blocked(r, c, r + 1, c):
                    groove_str.append("═══")
                else:
                    groove_str.append("───")
                
                # Intersection point
                if c < 8:
                    groove_str.append("┼")
            lines.append("".join(groove_str))
            
    lines.append(f"\nP1 Walls Remaining: {state.p1_walls} | P2 Walls Remaining: {state.p2_walls}")
    lines.append(f"Turn: Player {state.turn}")
    return "\n".join(lines)