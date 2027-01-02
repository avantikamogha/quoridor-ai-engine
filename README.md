# Quoridor Adversarial AI Engine

A Python implementation of the two-player board game **Quoridor** (9×9 grid, 10 walls per player) featuring unweighted BFS and Manhattan-heuristic A* pathfinding, calibrated domain heuristics, α-β pruning with move ordering, iterative deepening, automated benchmarks, and an interactive **Streamlit** UI with a live Decision Explainability Panel.

---

## Rules of the Game

Quoridor is a two-player, deterministic, zero-sum, perfect-information strategy game played on a **9×9 grid** (81 cells) with an **8×8 grid of wall intersections**.

* **Objective:** Be the first player to move your pawn to **any cell on the opposite baseline**.
  * **Player 1 (Blue):** Starts at `(0, 4)` and races to **Row 8** (bottom).
  * **Player 2 (Red / AI):** Starts at `(8, 4)` and races to **Row 0** (top).
* **Wall Supply:** Each player starts with **10 walls** (20 total).
* **Turn Options:** On each turn, a player must perform **exactly one** of the following actions:
  1. **Move Your Pawn:**
     * Move **1 cell orthogonally** (up, down, left, or right) into an adjacent empty cell not blocked by a wall.
     * **Face-to-Face Jump:** If the opponent is directly adjacent, you may jump straight over them to the cell immediately behind them (if it is in bounds and unblocked).
     * **Diagonal Sidestep:** If a straight jump is blocked by a wall or the board edge, you may move diagonally to either cell beside the opponent (if in bounds and unblocked).
  2. **Place a Wall:**
     * Place a 2-unit wall either **Horizontally (`H`)** (blocking vertical movement) or **Vertically (`V`)** (blocking horizontal movement) at an intersection `(wr, wc)`.
     * **No Overlaps or Crossings:** Walls cannot overlap an existing wall of the same orientation or cross an existing wall at the same center point.
     * **Blocked-Goal Invariant:** You may **never** place a wall that completely seals off either player from reaching their goal row—at least one valid path must always remain open for both players.

---

## AI Agent Hierarchy

The engine includes four progressively stronger agents built on a shared `BaseAgent` interface:

| Agent | Name | Depth | Strategy & Behavior |
| :--- | :--- | :---: | :--- |
| **Agent 0** | **Path-Follower (Baseline)** | `d = 0` | Computes the shortest orthogonal path to Row 0 using BFS and steps forward on every turn. **Never places walls.** |
| **Agent 1** | **Greedy** | `d = 1` | Evaluates every immediate legal pawn move and wall placement using the linear heuristic `f(s)` and selects the highest-scoring action without anticipating opponent replies. |
| **Agent 2** | **Alpha-Beta Minimax** | `d = 2` | Performs 2-ply Minimax search with α-β pruning (simulating its own move plus the opponent's best counter-move). Unlocks multi-wall containment and jump defense while cutting ~91.8% of explored nodes compared to raw Minimax. |
| **Agent 3** | **Alpha-Beta + Move Ordering** | `d ≤ 3` | Runs Iterative Deepening α-β search up to Depth 3 within a **1.5s** per-move time budget. Orders advancing pawn steps first, direct path-cutting walls second, and flanking walls third to trigger earlier β-cutoffs. |

### Heuristic Evaluation Function
Non-terminal positions are scored from the AI's perspective using:

```text
f(s) = (d_opp - d_AI) + λ * (W_AI - W_opp)
