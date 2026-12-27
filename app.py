"""Milestones 17 & 18: Interactive Quoridor UI & AI Decision Explainability Panel (Streamlit)."""

import time
from typing import Dict, List, Optional, Tuple
import streamlit as st

from src.constants import BOARD_SIZE, WALL_GRID_SIZE
from src.state import QuoridorState, Action
from src.pathfinding import shortest_path_length, get_shortest_path
from src.evaluation import evaluate_state, DEFAULT_WALL_WEIGHT
from src.agents.baselines import BaseAgent, PathFollowerAgent, GreedyAgent
from src.agents.alphabeta import AlphaBetaAgent

st.set_page_config(page_title="Quoridor AI Engine", page_icon="♟️", layout="wide")

AGENT_DESCRIPTIONS: Dict[str, str] = {
    "Agent 0: Path-Follower (Baseline)": (
        "**Strategy:** Pure shortest-path runner ($d = 0$). Uses BFS to step directly "
        "toward Row 0 on every turn and **never places walls**."
    ),
    "Agent 1: Greedy (Depth-1)": (
        "**Strategy:** 1-ply lookahead ($d = 1$). Evaluates all immediate legal moves and "
        "walls using $f(s)$ and picks the highest score without anticipating opponent replies."
    ),
    "Agent 2: Minimax (Depth-2)": (
        "**Strategy:** 2-ply Minimax with $\\alpha$-$\\beta$ pruning ($d = 2$). Simulates its "
        "own move plus your best counter-move, enabling multi-wall containment and jump defense."
    ),
    "Agent 3: Alpha-Beta (Depth-3)": (
        "**Strategy:** 3-ply Iterative Deepening $\\alpha$-$\\beta$ search with domain move "
        "ordering ($d \\le 3$, 1.5s budget). Prioritizes path-cutting walls and forward dashes."
    ),
}

def _build_ai_agent(tier: str, wall_weight: float) -> BaseAgent:
    if tier == "Agent 0: Path-Follower (Baseline)":
        return PathFollowerAgent()
    if tier == "Agent 1: Greedy (Depth-1)":
        return GreedyAgent(wall_weight=wall_weight, seed=42)
    if tier == "Agent 2: Minimax (Depth-2)":
        return AlphaBetaAgent(depth=2, wall_weight=wall_weight, max_time_sec=1.5, seed=42)
    return AlphaBetaAgent(depth=3, wall_weight=wall_weight, max_time_sec=1.5, seed=42)


def _init_session() -> None:
    if "state" not in st.session_state:
        st.session_state.state = QuoridorState()
    if "error_msg" not in st.session_state:
        st.session_state.error_msg = None
    if "last_action_log" not in st.session_state:
        st.session_state.last_action_log = "Game started. Player 1 (Blue) to move."
    if "ai_telemetry" not in st.session_state:
        st.session_state.ai_telemetry = {
            "active_depth": 3,
            "completed_depth": 0,
            "nodes_explored": 0,
            "cutoffs": 0,
            "time_ms": 0.0,
            "chosen_action": "—",
        }
    if "wall_orientation" not in st.session_state:
        st.session_state.wall_orientation = "H"


def _diagnose_illegal_wall(state: QuoridorState, wr: int, wc: int, ori: str) -> str:
    if state.current_player_walls <= 0:
        return "Illegal wall: You have 0 walls remaining!"
    if not (0 <= wr < WALL_GRID_SIZE and 0 <= wc < WALL_GRID_SIZE):
        return f"Illegal wall: ({wr}, {wc}) is outside the 8x8 wall grid."
    if (wr, wc, ori) in state.placed_walls:
        return f"Illegal wall: A {ori}-wall is already placed at ({wr}, {wc})."
    opp = "V" if ori == "H" else "H"
    if (wr, wc, opp) in state.placed_walls:
        return f"Illegal wall: Crosses existing {opp}-wall at ({wr}, {wc})."
    if ori == "H" and ((wr, wc - 1, "H") in state.placed_walls or (wr, wc + 1, "H") in state.placed_walls):
        return f"Illegal wall: Overlaps an adjacent horizontal wall next to ({wr}, {wc})."
    if ori == "V" and ((wr - 1, wc, "V") in state.placed_walls or (wr + 1, wc, "V") in state.placed_walls):
        return f"Illegal wall: Overlaps an adjacent vertical wall next to ({wr}, {wc})."
    return (
        f"Illegal wall at ({wr}, {wc}, '{ori}'): Blocked-Goal Rule violation — "
        "this wall completely seals off a player's path to their goal row!"
    )


def _execute_ai_turn(agent: BaseAgent) -> None:
    state: QuoridorState = st.session_state.state
    if state.is_terminal or state.turn != 2:
        return

    t0 = time.perf_counter()
    action: Action = agent.choose_action(state)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    stats = agent.last_search_stats
    recorded_ms = float(stats.get("time_elapsed", 0.0)) * 1000.0
    final_ms = recorded_ms if recorded_ms > 0.0 else elapsed_ms

    action_type, payload = action
    if action_type == "MOVE":
        st.session_state.state = state.apply_pawn_move(*payload)
        st.session_state.last_action_log = f"AI (P2) moved pawn to {payload}."
    else:
        st.session_state.state = state.apply_wall_placement(*payload)
        st.session_state.last_action_log = f"AI (P2) placed wall at {payload}."

    st.session_state.ai_telemetry = {
        "active_depth": getattr(agent, "depth", 1 if isinstance(agent, GreedyAgent) else 0),
        "completed_depth": int(stats.get("completed_depth", getattr(agent, "depth", 1))),
        "nodes_explored": int(stats.get("nodes_explored", 1)),
        "cutoffs": int(stats.get("cutoffs", 0)),
        "time_ms": round(final_ms, 2),
        "chosen_action": f"{action_type} {payload}",
    }


def _render_svg_board(
    state: QuoridorState,
    legal_moves: List[Tuple[int, int]],
    show_paths: bool,
) -> str:
    cell_px = 52
    gap_px = 10
    step = cell_px + gap_px
    pad = 24
    board_px = BOARD_SIZE * cell_px + (BOARD_SIZE - 1) * gap_px
    total_px = board_px + 2 * pad

    p1_path = set(get_shortest_path(state, state.p1_pos, 8) or []) if show_paths else set()
    p2_path = set(get_shortest_path(state, state.p2_pos, 0) or []) if show_paths else set()
    legal_set = set(legal_moves) if state.turn == 1 and not state.is_terminal else set()

    svg: List[str] = [
        f'<svg width="{total_px}" height="{total_px}" viewBox="0 0 {total_px} {total_px}" '
        f'style="background:#1e1b18;border-radius:12px;box-shadow:0 6px 20px rgba(0,0,0,0.35);">'
    ]

    # Row & column coordinate labels
    for i in range(BOARD_SIZE):
        coord = pad + i * step + cell_px / 2
        svg.append(
            f'<text x="{coord}" y="16" fill="#a8a29e" font-size="11" '
            f'text-anchor="middle" font-family="monospace">{i}</text>'
        )
        svg.append(
            f'<text x="12" y="{coord + 4}" fill="#a8a29e" font-size="11" '
            f'text-anchor="middle" font-family="monospace">{i}</text>'
        )

    # 9x9 cells
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            x = pad + c * step
            y = pad + r * step

            fill = "#3b332b"
            if r == 8:
                fill = "#1e3a5f"  # P1 goal row tint
            elif r == 0:
                fill = "#5f2120"  # P2 goal row tint

            if (r, c) in legal_set:
                fill = "#2d5a3c"  # Legal human move highlight

            stroke = "#57534e"
            stroke_w = "1"
            if (r, c) in p1_path and (r, c) != state.p1_pos:
                stroke = "#38bdf8"
                stroke_w = "2"
            elif (r, c) in p2_path and (r, c) != state.p2_pos:
                stroke = "#fb7185"
                stroke_w = "2"

            svg.append(
                f'<rect x="{x}" y="{y}" width="{cell_px}" height="{cell_px}" rx="6" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w}" />'
            )

            if (r, c) in legal_set:
                cx, cy = x + cell_px / 2, y + cell_px / 2
                svg.append(f'<circle cx="{cx}" cy="{cy}" r="6" fill="#4ade80" opacity="0.85" />')

    # Placed 2-unit wooden walls
    wall_len = 2 * cell_px + gap_px
    for wr, wc, ori in state.placed_walls:
        if ori == "H":
            wx = pad + wc * step
            wy = pad + (wr + 1) * cell_px + wr * gap_px + 1
            svg.append(
                f'<rect x="{wx}" y="{wy}" width="{wall_len}" height="{gap_px - 2}" rx="4" '
                f'fill="#f59e0b" stroke="#fef3c7" stroke-width="1" />'
            )
        else:
            wx = pad + (wc + 1) * cell_px + wc * gap_px + 1
            wy = pad + wr * step
            svg.append(
                f'<rect x="{wx}" y="{wy}" width="{gap_px - 2}" height="{wall_len}" rx="4" '
                f'fill="#f59e0b" stroke="#fef3c7" stroke-width="1" />'
            )

    # Pawns: P1 (Blue, goal row 8) and P2 (Coral/Red, goal row 0)
    for player, (pr, pc), color, label in [
        (1, state.p1_pos, "#38bdf8", "P1"),
        (2, state.p2_pos, "#fb7185", "P2"),
    ]:
        cx = pad + pc * step + cell_px / 2
        cy = pad + pr * step + cell_px / 2
        svg.append(
            f'<circle cx="{cx}" cy="{cy}" r="18" fill="{color}" '
            f'stroke="#ffffff" stroke-width="2.5" />'
        )
        svg.append(
            f'<text x="{cx}" y="{cy + 4}" fill="#0f172a" font-size="12" font-weight="bold" '
            f'text-anchor="middle" font-family="sans-serif">{label}</text>'
        )

    svg.append("</svg>")
    return "".join(svg)


def main() -> None:
    _init_session()
    state: QuoridorState = st.session_state.state

    # -----------------------------------------------------------------------
    # Sidebar: Game Controls & Decision Explainability Panel
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.title("♟️ Quoridor AI Control")
        ai_tier = st.selectbox(
            "Opponent AI Tier",
            [
                "Agent 3: Alpha-Beta (Depth-3)",
                "Agent 2: Minimax (Depth-2)",
                "Agent 1: Greedy (Depth-1)",
                "Agent 0: Path-Follower (Baseline)",
            ],
            index=0,
        )
        wall_weight = st.slider("Heuristic Wall Weight (λ)", 0.5, 2.0, DEFAULT_WALL_WEIGHT, 0.05)
        show_paths = st.checkbox("Overlay BFS Shortest Paths", value=True)

        if st.button("🔄 Reset Game", use_container_width=True):
            st.session_state.state = QuoridorState()
            st.session_state.error_msg = None
            st.session_state.last_action_log = "Board reset. Player 1 (Blue) to move."
            st.rerun()

        st.divider()
        st.subheader("🧠 Decision Explainability Panel")
        st.info(AGENT_DESCRIPTIONS[ai_tier])

        d_p1 = shortest_path_length(state, state.p1_pos, 8)
        d_p2 = shortest_path_length(state, state.p2_pos, 0)
        heuristic_ai = evaluate_state(state, ai_player=2, wall_weight=wall_weight)
        telemetry = st.session_state.ai_telemetry

        selected_max_depth = {
            "Agent 0: Path-Follower (Baseline)": 0,
            "Agent 1: Greedy (Depth-1)": 1,
            "Agent 2: Minimax (Depth-2)": 2,
            "Agent 3: Alpha-Beta (Depth-3)": 3,
        }[ai_tier]

        c1, c2 = st.columns(2)
        c1.metric(
            "Active Search Depth (d)",
            f"d = {min(telemetry['completed_depth'], selected_max_depth)} / {selected_max_depth}",
        )
        c2.metric("Heuristic Score f(s) [AI]", f"{heuristic_ai:+.2f}")

        c3, c4 = st.columns(2)
        c3.metric("Nodes Explored (Turn)", f"{telemetry['nodes_explored']:,}")
        c4.metric("Time Taken (ms)", f"{telemetry['time_ms']:.2f} ms")

        c5, c6 = st.columns(2)
        c5.metric("P1 BFS Shortest Path", f"{d_p1} steps" if d_p1 is not None else "Blocked")
        c6.metric("P2 (AI) BFS Path", f"{d_p2} steps" if d_p2 is not None else "Blocked")

        st.caption(
            f"Last AI Move: **{telemetry['chosen_action']}** | "
            f"α-β Cutoffs: **{telemetry['cutoffs']:,}**"
        )

    # -----------------------------------------------------------------------
    # Main Board & Interactive Controls
    # -----------------------------------------------------------------------
    st.title("Quoridor — Adversarial Search & Pathfinding Engine")

    # Wall supply & status header
    m1, m2, m3 = st.columns(3)
    m1.metric("🔵 Player 1 (You) Walls", f"{state.p1_walls} / 10", help="Goal: Reach Row 8 (Bottom)")
    m2.metric("🔴 Player 2 (AI) Walls", f"{state.p2_walls} / 10", help="Goal: Reach Row 0 (Top)")
    turn_label = (
        f"🏆 Player {state.winner} Wins!"
        if state.is_terminal
        else ("🔵 Your Turn (P1)" if state.turn == 1 else "🔴 AI Thinking (P2)...")
    )
    m3.metric("Game Status", turn_label)

    if st.session_state.error_msg:
        st.error(st.session_state.error_msg)
    else:
        st.info(st.session_state.last_action_log)

    board_col, control_col = st.columns([1.25, 1.0])

    legal_moves = state.get_legal_pawn_moves() if state.turn == 1 and not state.is_terminal else []

    with board_col:
        st.markdown(_render_svg_board(state, legal_moves, show_paths), unsafe_allow_html=True)

    with control_col:
        if state.is_terminal:
            st.success(f"Match complete! Player {state.winner} reached their goal row.")
        elif state.turn == 1:
            tab_move, tab_wall = st.tabs(["👣 Click-to-Move Pawn", "🧱 Click-to-Place Wall"])

            with tab_move:
                st.caption("Click any cell on the 9×9 grid (green cells are legal moves/jumps):")
                for r in range(BOARD_SIZE):
                    cols = st.columns(BOARD_SIZE)
                    for c in range(BOARD_SIZE):
                        label = "•"
                        if (r, c) == state.p1_pos:
                            label = "P1"
                        elif (r, c) == state.p2_pos:
                            label = "P2"
                        elif (r, c) in legal_moves:
                            label = "✓"

                        btn_type = "primary" if (r, c) in legal_moves else "secondary"
                        if cols[c].button(
                            label,
                            key=f"cell_{r}_{c}",
                            type=btn_type,
                            use_container_width=True,
                        ):
                            if (r, c) in legal_moves:
                                st.session_state.error_msg = None
                                st.session_state.state = state.apply_pawn_move(r, c)
                                st.session_state.last_action_log = f"You (P1) moved to ({r}, {c})."
                                if not st.session_state.state.is_terminal:
                                    _execute_ai_turn(_build_ai_agent(ai_tier, wall_weight))
                                st.rerun()
                            else:
                                st.session_state.error_msg = (
                                    f"Illegal pawn move to ({r}, {c}): Pawns can only move 1 orthogonal "
                                    "step (or jump an adjacent opponent) without crossing walls."
                                )
                                st.rerun()

            with tab_wall:
                ori = st.radio(
                    "Wall Orientation",
                    ["H", "V"],
                    format_func=lambda x: "Horizontal (H) — blocks vertical movement"
                    if x == "H"
                    else "Vertical (V) — blocks horizontal movement",
                    horizontal=True,
                )
                st.caption("Click any (wr, wc) anchor on the 8×8 wall intersection grid:")
                for wr in range(WALL_GRID_SIZE):
                    wcols = st.columns(WALL_GRID_SIZE)
                    for wc in range(WALL_GRID_SIZE):
                        occupied = (wr, wc, "H") in state.placed_walls or (wr, wc, "V") in state.placed_walls
                        wlabel = "■" if occupied else f"{wr},{wc}"
                        if wcols[wc].button(
                            wlabel,
                            key=f"wall_{ori}_{wr}_{wc}",
                            use_container_width=True,
                        ):
                            if state.can_place_wall(wr, wc, ori):
                                st.session_state.error_msg = None
                                st.session_state.state = state.apply_wall_placement(wr, wc, ori)
                                st.session_state.last_action_log = (
                                    f"You (P1) placed a '{ori}' wall at ({wr}, {wc})."
                                )
                                if not st.session_state.state.is_terminal:
                                    _execute_ai_turn(_build_ai_agent(ai_tier, wall_weight))
                                st.rerun()
                            else:
                                st.session_state.error_msg = _diagnose_illegal_wall(state, wr, wc, ori)
                                st.rerun()


if __name__ == "__main__":
    main()