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
| **Agent 0** | **Agent 0: Path-Follower (Baseline)** | `d = 0` | Computes the shortest orthogonal path to Row 0 using BFS and steps forward on every turn. **Never places walls.** |
| **Agent 1** | **Agent 1: Greedy (Depth-1)** | `d = 1` | Evaluates every immediate legal pawn move and wall placement using the linear heuristic `f(s)` and selects the highest-scoring action without anticipating opponent replies. |
| **Agent 2** | **Agent 2: Minimax (Depth-2)** | `d = 2` | Performs 2-ply Minimax search with α-β pruning (simulating its own move plus the opponent's best counter-move). Unlocks multi-wall containment and jump defense while cutting ~91.8% of explored nodes compared to raw Minimax. |
| **Agent 3** | **Agent 3: Alpha-Beta (Depth-3)** | `d ≤ 3` | Runs Iterative Deepening α-β search up to Depth 3 within a **1.5s** per-move time budget. Orders advancing pawn steps first, direct path-cutting walls second, and flanking walls third to trigger earlier β-cutoffs. |

### Heuristic Evaluation Function
Non-terminal positions are scored from the AI's perspective using:

```text
f(s) = (d_opp - d_AI) + λ * (W_AI - W_opp)
```

* `d_opp`, `d_AI`: Shortest BFS path lengths to each player's goal row.
* `W_AI`, `W_opp`: Remaining wall counts.
* `λ = 1.15` (calibrated wall weight): Rejects weak 1-step wall delays (`+1.0 - 1.15 = -0.15`) and accepts tactical 2+ step detours (`+2.0 - 1.15 = +0.85`).
* **Terminal States:** Assigned dominant scores of `+100,000 + depth` (win) and `-100,000 - depth` (loss) so faster forced wins are always prioritized.

---

## Interactive Streamlit UI (`app.py`)

The web interface provides real-time human-vs-AI gameplay alongside live search telemetry:

### Main Board & Controls
* **9×9 SVG Game Board:** Renders Player 1 (Blue) and Player 2 (Red/AI) pawns, placed 2-unit wooden walls, row/column coordinates, green highlights for legal moves/jumps, and optional color-coded **BFS shortest-path overlays**.
* **Wall & Status Bar:** Displays remaining wall supplies (`X / 10`) for both players and the active turn/winner indicator.
* **Click-to-Move Pawn Tab:** Interactive 9×9 button grid for moving your pawn, with instant error prompts if an illegal square is clicked.
* **Click-to-Place Wall Tab:** Orientation selector (`Horizontal (H)` / `Vertical (V)`) paired with an 8×8 wall intersection grid. Illegal placements (out of walls, overlaps, crossings, or Blocked-Goal violations) trigger specific diagnostic error banners.

### Sidebar: Control & Decision Explainability Panel
* **Opponent AI Tier Dropdown:** Dynamically switch between **Agent 0: Path-Follower (Baseline)**, **Agent 1: Greedy (Depth-1)**, **Agent 2: Minimax (Depth-2)**, or **Agent 3: Alpha-Beta (Depth-3)** at any point during a match.
* **Heuristic Wall Weight (`λ`) Slider:** Adjust `λ` between `0.50` and `2.00` (default `1.15`) to observe how AI wall aggressiveness changes in real time.
* **BFS Path Overlay Toggle & Reset Game Button:** Show/hide shortest paths on the board or start a fresh match.
* **Decision Explainability Panel:** Updates on every turn and displays:
  * **Strategy Description Card** for the currently selected agent
  * **Active Search Depth (`d`)** (completed depth vs. max depth)
  * **Heuristic Score `f(s)`** from the AI's perspective
  * **Nodes Explored** during the latest AI turn
  * **Time Taken (ms)** per AI move
  * **P1 & P2 BFS Shortest Path Lengths** (in steps)
  * **Last AI Move & α-β Cutoffs** count

---

## Setup & Usage

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Screenshots & Results

### Interactive Streamlit UI

#### 1. Main Game Board (`app.py`)
*9×9 SVG board with placed walls, BFS shortest-path overlays, and click-to-move / click-to-place controls.*

![Quoridor Main Game Board](assets/game_board.png)

#### 2. Opponent AI Tier Selector
*Sidebar dropdown for switching between Agent 0: Path-Follower (Baseline), Agent 1: Greedy (Depth-1), Agent 2: Minimax (Depth-2), and Agent 3: Alpha-Beta (Depth-3), along with the heuristic wall-weight slider (`λ`) and path overlay toggle.*

![Opponent AI Tier Dropdown](assets/ai_selector.png)

#### 3. Decision Explainability Panel
*Live telemetry showing the active agent's strategy description, search depth (`d`), heuristic score `f(s)`, nodes explored, turn latency (ms), α-β cutoffs, and shortest BFS paths.*

![Decision Explainability Panel](assets/explainability_panel.png)

---

### Benchmark Charts

#### Search Tree Complexity (Nodes Explored vs. Depth)
![Nodes Explored vs Depth](results/nodes_vs_depth.png)

#### Multi-Tier Agent Win-Rate Matrix
![Win Rate Matrix](results/win_rate_matrix.png)