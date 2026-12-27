# Quoridor Adversarial AI Engine

A Python implementation of the two-player board game **Quoridor** (9×9 grid, 10 walls per player) featuring BFS/A* pathfinding, calibrated heuristics, α-β pruning with move ordering, iterative deepening, automated benchmarks, and an interactive **Streamlit** UI with a live Decision Explainability Panel.

## Agents
- **Agent 0:** Path-Follower (BFS shortest-path baseline, no walls)
- **Agent 1:** Greedy (Depth-1 evaluation)
- **Agent 2:** Alpha-Beta Minimax (Depth-2)
- **Agent 3:** Alpha-Beta Minimax (Depth-3, move ordering, 1.5s iterative deepening)

## Setup & Usage
```bash
pip install -r requirements.txt
streamlit run app.py