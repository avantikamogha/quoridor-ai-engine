"""Milestone 16: Automated Headless Tournament & Win-Rate Experiment Runner."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Tuple
from src.state import QuoridorState
from src.agents.baselines import BaseAgent, PathFollowerAgent, GreedyAgent
from src.agents.alphabeta import AlphaBetaAgent

AgentFactory = Callable[[int], BaseAgent]


@dataclass
class MatchupResult:
    matchup: str
    agent_a_name: str
    agent_b_name: str
    games_played: int
    agent_a_wins: int
    agent_b_wins: int
    draws: int
    agent_a_win_rate: float
    agent_b_win_rate: float
    avg_turns: float
    agent_a_avg_nodes: float
    agent_b_avg_nodes: float
    agent_a_avg_time_ms: float
    agent_b_avg_time_ms: float


def play_single_game(
    p1: BaseAgent,
    p2: BaseAgent,
    max_plies: int = 150,
) -> Tuple[Optional[int], int, Dict[int, List[float]], Dict[int, List[float]]]:
    """Simulate one complete headless Quoridor match between P1 and P2."""
    state = QuoridorState()
    plies = 0
    nodes_by_player: Dict[int, List[float]] = {1: [], 2: []}
    times_by_player: Dict[int, List[float]] = {1: [], 2: []}

    while not state.is_terminal and plies < max_plies:
        current_player = state.turn
        agent = p1 if current_player == 1 else p2

        t0 = time.perf_counter()
        action = agent.choose_action(state)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        stats = agent.last_search_stats
        nodes_by_player[current_player].append(float(stats.get("nodes_explored", 1.0)))
        # Use measured wall-clock time if stats reported 0.0 (e.g., baseline agents)
        recorded_ms = float(stats.get("time_elapsed", 0.0)) * 1000.0
        times_by_player[current_player].append(recorded_ms if recorded_ms > 0.0 else elapsed_ms)

        action_type, payload = action
        state = (
            state.apply_pawn_move(*payload)
            if action_type == 'MOVE'
            else state.apply_wall_placement(*payload)
        )
        plies += 1

    return state.winner, plies, nodes_by_player, times_by_player


def evaluate_matchup(
    matchup_label: str,
    factory_a: AgentFactory,
    factory_b: AgentFactory,
    num_games: int = 10,
    max_plies: int = 150,
) -> MatchupResult:
    """Run `num_games` between Agent A and Agent B, alternating P1/P2 colors."""
    a_wins = 0
    b_wins = 0
    draws = 0
    total_plies = 0

    a_nodes_all: List[float] = []
    b_nodes_all: List[float] = []
    a_times_all: List[float] = []
    b_times_all: List[float] = []

    sample_a = factory_a(0)
    sample_b = factory_b(0)

    for game_idx in range(num_games):
        agent_a = factory_a(game_idx)
        agent_b = factory_b(game_idx)

        # Alternate starting player so first-move advantage is balanced 50/50
        a_is_p1 = (game_idx % 2 == 0)
        if a_is_p1:
            winner, plies, nodes, times = play_single_game(agent_a, agent_b, max_plies=max_plies)
            a_nodes_all.extend(nodes[1])
            b_nodes_all.extend(nodes[2])
            a_times_all.extend(times[1])
            b_times_all.extend(times[2])
            if winner == 1:
                a_wins += 1
            elif winner == 2:
                b_wins += 1
            else:
                draws += 1
        else:
            winner, plies, nodes, times = play_single_game(agent_b, agent_a, max_plies=max_plies)
            b_nodes_all.extend(nodes[1])
            a_nodes_all.extend(nodes[2])
            b_times_all.extend(times[1])
            a_times_all.extend(times[2])
            if winner == 2:
                a_wins += 1
            elif winner == 1:
                b_wins += 1
            else:
                draws += 1

        total_plies += plies

    return MatchupResult(
        matchup=matchup_label,
        agent_a_name=sample_a.name,
        agent_b_name=sample_b.name,
        games_played=num_games,
        agent_a_wins=a_wins,
        agent_b_wins=b_wins,
        draws=draws,
        agent_a_win_rate=round((a_wins / num_games) * 100.0, 1),
        agent_b_win_rate=round((b_wins / num_games) * 100.0, 1),
        avg_turns=round(total_plies / num_games, 1),
        agent_a_avg_nodes=round(sum(a_nodes_all) / max(len(a_nodes_all), 1), 1),
        agent_b_avg_nodes=round(sum(b_nodes_all) / max(len(b_nodes_all), 1), 1),
        agent_a_avg_time_ms=round(sum(a_times_all) / max(len(a_times_all), 1), 2),
        agent_b_avg_time_ms=round(sum(b_times_all) / max(len(b_times_all), 1), 2),
    )


def run_full_tournament(
    games_per_matchup: int = 10,
    output_path: str = "results/tournament_results.json",
) -> List[MatchupResult]:
    """Run the 30-game (3 x 10) multi-tier Quoridor tournament and save telemetry."""
    matchups: List[Tuple[str, AgentFactory, AgentFactory]] = [
        (
            "1. Agent 0: Path-Follower (Baseline) vs. Agent 1: Greedy (Depth-1)",
            lambda seed: PathFollowerAgent(name="Agent 0: Path-Follower (Baseline)"),
            lambda seed: GreedyAgent(
                wall_weight=0.85,
                seed=100 + seed,
                name="Agent 1: Greedy (Depth-1)",
            ),
        ),
        (
            "2. Agent 1: Greedy (Depth-1) vs. Agent 2: Minimax (Depth-2)",
            lambda seed: GreedyAgent(
                wall_weight=0.85,
                seed=200 + seed,
                name="Agent 1: Greedy (Depth-1)",
            ),
            lambda seed: AlphaBetaAgent(
                depth=2,
                wall_weight=1.15,
                seed=200 + seed,
                name="Agent 2: Minimax (Depth-2)",
            ),
        ),
        (
            "3. Agent 2: Minimax (Depth-2) vs. Agent 3: Alpha-Beta (Depth-3)",
            lambda seed: AlphaBetaAgent(
                depth=2,
                wall_weight=1.15,
                seed=300 + seed,
                name="Agent 2: Minimax (Depth-2)",
            ),
            lambda seed: AlphaBetaAgent(
                depth=3,
                wall_weight=1.15,
                max_time_sec=1.5,
                seed=300 + seed,
                name="Agent 3: Alpha-Beta (Depth-3)",
            ),
        ),
    ]

    results: List[MatchupResult] = []
    total_games = games_per_matchup * len(matchups)

    print(f"Running Automated Quoridor Tournament ({total_games} Games Total)...")
    print("=" * 98)
    print(
        f"{'Matchup':<28} | {'Score (A-B-D)':<13} | {'Win % (A vs B)':<16} | "
        f"{'Avg Plies':>9} | {'Nodes/Move (A vs B)':>20}"
    )
    print("-" * 98)

    for label, fac_a, fac_b in matchups:
        res = evaluate_matchup(label, fac_a, fac_b, num_games=games_per_matchup)
        results.append(res)
        score_str = f"{res.agent_a_wins}-{res.agent_b_wins}-{res.draws}"
        win_str = f"{res.agent_a_win_rate:>5.1f}% vs {res.agent_b_win_rate:>5.1f}%"
        nodes_str = f"{res.agent_a_avg_nodes:>7.1f} vs {res.agent_b_avg_nodes:>7.1f}"
        print(
            f"{res.matchup:<28} | {score_str:<13} | {win_str:<16} | "
            f"{res.avg_turns:>9.1f} | {nodes_str:>20}"
        )

    print("=" * 98)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"Saved tournament telemetry to {out_file}")

    return results


if __name__ == "__main__":
    run_full_tournament(games_per_matchup=10)