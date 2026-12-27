"""Milestone 16 verification tests for the headless tournament runner."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pathlib import Path
from benchmarks.tournament import play_single_game, run_full_tournament
from src.agents.baselines import PathFollowerAgent, GreedyAgent


def test_single_headless_game_completes_cleanly():
    p1 = GreedyAgent(wall_weight=0.85, seed=1)
    p2 = PathFollowerAgent()
    winner, plies, nodes, times = play_single_game(p1, p2, max_plies=150)

    assert winner in (1, 2)
    assert 13 <= plies <= 150
    assert len(nodes[1]) > 0 and len(nodes[2]) > 0
    assert len(times[1]) > 0 and len(times[2]) > 0


def test_tournament_runner_executes_and_writes_json(tmp_path: Path = Path("results/test_tourney.json")):
    results = run_full_tournament(games_per_matchup=2, output_path=str(tmp_path))
    assert len(results) == 3
    for r in results:
        assert r.games_played == 2
        assert r.agent_a_wins + r.agent_b_wins + r.draws == 2
        assert r.avg_turns > 0
    assert tmp_path.exists()
    tmp_path.unlink()  # Clean up temporary test artifact


if __name__ == "__main__":
    print("Running Milestone 16 tests...")
    test_single_headless_game_completes_cleanly()
    print("✓ test_single_headless_game_completes_cleanly passed")
    test_tournament_runner_executes_and_writes_json()
    print("✓ test_tournament_runner_executes_and_writes_json passed")
    print("\nAll Milestone 16 tests passed successfully!")