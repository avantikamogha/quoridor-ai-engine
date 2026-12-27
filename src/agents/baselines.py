""" Baseline Agents (Agent 0 Path-Follower & Agent 1 Depth-1 Greedy)."""

from abc import ABC, abstractmethod
import random
from typing import Dict, List, Optional
from src.state import QuoridorState, Action
from src.pathfinding import get_shortest_path, shortest_path_length
from src.evaluation import evaluate_state, DEFAULT_WALL_WEIGHT


class BaseAgent(ABC):
    """Common interface for all Quoridor agents."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.last_search_stats: Dict[str, float] = {}

    @abstractmethod
    def choose_action(self, state: QuoridorState) -> Action:
        """Select a single legal Action for the active player in `state`."""


class PathFollowerAgent(BaseAgent):
    """Agent 0 (Baseline): Walks strictly along the BFS shortest path; never places walls."""

    def __init__(self, name: str = "Agent-0 (Path-Follower)") -> None:
        super().__init__(name=name)

    def choose_action(self, state: QuoridorState) -> Action:
        if state.is_terminal:
            raise ValueError("Cannot choose an action from a terminal state.")

        my_pos = state.current_player_pos
        goal_row = 8 if state.turn == 1 else 0
        legal_pawn_moves = state.get_legal_pawn_moves()

        path = get_shortest_path(state, my_pos, goal_row)
        if path is not None and len(path) >= 2:
            next_step = path[1]
            if next_step in legal_pawn_moves:
                self.last_search_stats = {"nodes_explored": 1, "time_elapsed": 0.0}
                return ('MOVE', next_step)

        # Fallback when opponent pawn occupies path[1] (requires straight jump or diagonal sidestep):
        # Pick the legal pawn move that minimizes remaining BFS distance to goal_row.
        best_move = min(
            legal_pawn_moves,
            key=lambda pos: shortest_path_length(state, pos, goal_row) or 10**9,
        )
        self.last_search_stats = {"nodes_explored": len(legal_pawn_moves), "time_elapsed": 0.0}
        return ('MOVE', best_move)


class GreedyAgent(BaseAgent):
    """Agent 1 (Depth-1 Greedy): Evaluates immediate legal actions with f(s) and picks the max."""

    def __init__(
        self,
        wall_weight: float = DEFAULT_WALL_WEIGHT,
        seed: Optional[int] = 42,
        name: str = "Agent-1 (Depth-1 Greedy)",
    ) -> None:
        super().__init__(name=name)
        self.wall_weight = wall_weight
        self.rng = random.Random(seed)

    def choose_action(self, state: QuoridorState) -> Action:
        if state.is_terminal:
            raise ValueError("Cannot choose an action from a terminal state.")

        ai_player = state.turn
        actions = state.get_legal_actions()

        best_score = float("-inf")
        best_actions: List[Action] = []

        for action in actions:
            action_type, payload = action
            next_state = (
                state.apply_pawn_move(*payload)
                if action_type == 'MOVE'
                else state.apply_wall_placement(*payload)
            )
            score = evaluate_state(next_state, ai_player=ai_player, wall_weight=self.wall_weight)

            if score > best_score + 1e-9:
                best_score = score
                best_actions = [action]
            elif abs(score - best_score) <= 1e-9:
                best_actions.append(action)

        self.last_search_stats = {"nodes_explored": len(actions), "time_elapsed": 0.0}
        return self.rng.choice(best_actions)