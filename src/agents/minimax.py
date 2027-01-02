"""Milestone 13: Classic Minimax Search Engine (Unpruned Baseline Tree Search)."""

import random
import time
from typing import List, Optional
from src.state import QuoridorState, Action
from src.agents.baselines import BaseAgent
from src.evaluation import (
    evaluate_state,
    DEFAULT_WALL_WEIGHT,
    TERMINAL_WIN_SCORE,
    TERMINAL_LOSS_SCORE,
)


def _apply_action(state: QuoridorState, action: Action) -> QuoridorState:
    action_type, payload = action
    if action_type == 'MOVE':
        return state.apply_pawn_move(*payload)
    return state.apply_wall_placement(*payload)


class MinimaxAgent(BaseAgent):
    """Agent 2: Minimax (Depth-2): Exhaustive depth-limited Minimax."""

    def __init__(
        self,
        depth: int = 2,
        wall_weight: float = DEFAULT_WALL_WEIGHT,
        prune_symmetry: bool = True,
        prune_irrelevant: bool = True,
        seed: Optional[int] = 42,
        name: Optional[str] = None,
    ) -> None:
        if depth < 1:
            raise ValueError("Search depth must be >= 1.")
        default_name = (
            "Agent 2: Minimax (Depth-2)"
            if depth == 2
            else f"Agent-2 (Minimax D{depth})"
        )
        super().__init__(name=name or default_name)
        self.depth = depth
        self.wall_weight = wall_weight
        self.prune_symmetry = prune_symmetry
        self.prune_irrelevant = prune_irrelevant
        self.rng = random.Random(seed)
        self._nodes_explored = 0
        self._leaf_evaluations = 0

    def _minimax(self, state: QuoridorState, depth: int, ai_player: int) -> float:
        self._nodes_explored += 1

        if state.is_terminal:
            self._leaf_evaluations += 1
            if state.winner == ai_player:
                return TERMINAL_WIN_SCORE + depth
            return TERMINAL_LOSS_SCORE - depth

        if depth == 0:
            self._leaf_evaluations += 1
            return evaluate_state(state, ai_player=ai_player, wall_weight=self.wall_weight)

        actions = state.get_legal_actions(
            prune_symmetry=self.prune_symmetry,
            prune_irrelevant=self.prune_irrelevant,
        )

        is_maximizing = (state.turn == ai_player)
        if is_maximizing:
            best_val = float("-inf")
            for action in actions:
                child = _apply_action(state, action)
                val = self._minimax(child, depth - 1, ai_player)
                if val > best_val:
                    best_val = val
            return best_val
        else:
            best_val = float("inf")
            for action in actions:
                child = _apply_action(state, action)
                val = self._minimax(child, depth - 1, ai_player)
                if val < best_val:
                    best_val = val
            return best_val

    def choose_action(self, state: QuoridorState) -> Action:
        if state.is_terminal:
            raise ValueError("Cannot choose an action from a terminal state.")

        t0 = time.perf_counter()
        self._nodes_explored = 1  # Count root node
        self._leaf_evaluations = 0

        ai_player = state.turn
        actions = state.get_legal_actions(
            prune_symmetry=self.prune_symmetry,
            prune_irrelevant=self.prune_irrelevant,
        )

        best_score = float("-inf")
        best_actions: List[Action] = []

        for action in actions:
            child = _apply_action(state, action)
            score = self._minimax(child, self.depth - 1, ai_player)

            if score > best_score + 1e-9:
                best_score = score
                best_actions = [action]
            elif abs(score - best_score) <= 1e-9:
                best_actions.append(action)

        elapsed = time.perf_counter() - t0
        self.last_search_stats = {
            "nodes_explored": float(self._nodes_explored),
            "leaf_evaluations": float(self._leaf_evaluations),
            "time_elapsed": elapsed,
            "best_score": best_score,
        }
        return self.rng.choice(best_actions)