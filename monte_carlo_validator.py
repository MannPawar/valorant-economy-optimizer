import os
import pickle
import random
import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from ml_predictor import ValorantMLPredictor
from mdp_solver import EconomyMDP
from gurobi_optimizer import EconomyMILP
from llm_agent import ShotcallerAgent

class MatchSimulator:
    def __init__(self, ml_predictor, mdp_solver, strategy="stochastic", num_maps=12):
        self.ml = ml_predictor
        self.mdp = mdp_solver
        self.strategy = strategy
        self.max_rounds = 12
        self.num_maps = num_maps

        # Simulation Parameters
        self.win_bonus = 3000 * 5
        self.loss_bonus_base = 1900 * 5
        self.loss_bonus_step = 500 * 5
        self.max_loss_bonus = 2900 * 5

        # Tier Costs (Team Level)
        self.costs = {
            "Eco": 500 * 5,
            "Anti-Eco": 1500 * 5,
            "Brawl": 3000 * 5,
            "Full": 4800 * 5,
            "Elite": 6500 * 5
        }

    def _sample_enemy_loadout(self, r, enemy_bank):
        """Cheap stand-in for an opposing team — picks a tier they can afford,
        weighted toward fuller buys as the round goes on. Returns the team-level
        credit value spent (5 players)."""
        if r == 1:
            return self.costs["Eco"]
        affordable = [c for c in self.costs.values() if c <= enemy_bank]
        if not affordable:
            return self.costs["Eco"]
        # Late-round bias toward fuller buys
        weights = [1.0 + (i * r / 12.0) for i in range(len(affordable))]
        total = sum(weights)
        weights = [w / total for w in weights]
        return random.choices(affordable, weights=weights, k=1)[0]

    def simulate_match(self):
        bank = 5000  # Team start credits
        enemy_bank = 5000
        rounds_won = 0
        loss_streak = 0

        # Per-match draws — these vary across the 1000 matches and give the
        # context-aware solver something to differentiate on.
        match_state = {
            'map_encoded': random.randint(0, self.num_maps - 1),
            'side_encoded': random.randint(0, 1),
            'enemy_loadout_value': 22500,  # updated per round below
            'team_mean_rating': random.uniform(0.85, 1.25),
        }

        for r in range(1, self.max_rounds + 1):
            # Each round the opponent picks a tier they can afford.
            enemy_spend = self._sample_enemy_loadout(r, enemy_bank)
            match_state['enemy_loadout_value'] = enemy_spend
            # match_state is constant across the loop, so weights are too —
            # compute once per round and reuse for both action choice and outcome roll.
            weights = self.ml.get_marginal_weights(match_state)

            # 1. Determine Strategy spend
            if self.strategy == "naive":
                # Naive: Save if bank < 20k, else Full Buy
                if bank < 20000:
                    action = "Eco"
                else:
                    action = "Full"
                spend = self.costs[action]
            else:
                # Stochastic: simplified team-level objective matching the MILP.
                best_action = "Eco"
                best_obj = -999
                lambda_t = max(0, 1 - (r / 12.0))
                base_ev = self.mdp.get_future_ev(r, bank, 0)

                for action_name, cost in self.costs.items():
                    if cost > bank: continue
                    win_prob = weights[action_name]
                    ev_if_spent = self.mdp.get_future_ev(r, bank, cost)
                    obj = win_prob + lambda_t * (ev_if_spent - base_ev)
                    if obj > best_obj:
                        best_obj = obj
                        best_action = action_name

                action = best_action
                spend = self.costs[action]

            # 2. Calculate Outcome
            win_prob = weights[action]
            if random.random() < win_prob:
                rounds_won += 1
                bank = (bank - spend) + self.win_bonus + (spend * 0.4)
                enemy_bank = (enemy_bank - enemy_spend) + self.loss_bonus_base + (enemy_spend * 0.1)
                loss_streak = 0
            else:
                current_loss_bonus = min(self.max_loss_bonus, self.loss_bonus_base + (loss_streak * self.loss_bonus_step))
                bank = (bank - spend) + current_loss_bonus + (spend * 0.1)
                enemy_bank = (enemy_bank - enemy_spend) + self.win_bonus + (enemy_spend * 0.4)
                loss_streak += 1

            bank = min(bank, 45000)
            enemy_bank = min(enemy_bank, 45000)

        return rounds_won

def _load_predictor(model_path="vct_model.pkl"):
    """Load a trained predictor from pickle if present, otherwise train fresh."""
    ml = ValorantMLPredictor()
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            data = pickle.load(f)
        ml.model = data["model"]
        ml.loadout_tiers = data.get("loadout_tiers", ml.loadout_tiers)
        ml.map_categories = data.get("map_categories")
        ml.is_trained = True
        print(f"Loaded predictor from {model_path}.")
    else:
        ml.train()
    return ml


def run_stress_test(num_matches=1000):
    print(f"Initializing Monte Carlo Stress Test ({num_matches} matches)...")

    ml = _load_predictor()

    mdp = EconomyMDP()
    mdp.solve()
    
    sim_naive = MatchSimulator(ml, mdp, strategy="naive")
    sim_solver = MatchSimulator(ml, mdp, strategy="stochastic")
    
    results_naive = []
    results_solver = []
    
    print("\nRunning Simulations (paired by match seed)...")
    for i in tqdm(range(num_matches)):
        # Seed identically before each policy so the same random match sequence
        # is replayed — this gives a paired comparison instead of two
        # independently noisy means.
        random.seed(i)
        results_naive.append(sim_naive.simulate_match())
        random.seed(i)
        results_solver.append(sim_solver.simulate_match())

    df_n = pd.Series(results_naive)
    df_s = pd.Series(results_solver)
    diffs = df_s - df_n

    delta = diffs.mean()
    diff_se = diffs.std(ddof=1) / np.sqrt(num_matches)
    ci_lo, ci_hi = delta - 1.96 * diff_se, delta + 1.96 * diff_se
    t_stat, p_val = stats.ttest_rel(df_s, df_n)

    print("\n" + "="*50)
    print("MONTE CARLO VALIDATION RESULTS")
    print("="*50)
    print(f"Policy: Naive (Save < 20k)")
    print(f"  -> Rounds Won: mean={df_n.mean():.3f}, std={df_n.std(ddof=1):.3f}, range=[{df_n.min()}, {df_n.max()}]")
    print("-" * 30)
    print(f"Policy: Stochastic Solver")
    print(f"  -> Rounds Won: mean={df_s.mean():.3f}, std={df_s.std(ddof=1):.3f}, range=[{df_s.min()}, {df_s.max()}]")
    print("-" * 30)
    print(f"Paired delta (solver - naive): {delta:+.3f} rounds")
    print(f"  -> 95% CI: [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"  -> Paired t-test: t={t_stat:.3f}, p={p_val:.4g}")
    print(f"  -> Absolute win-rate shift: {(delta / sim_solver.max_rounds) * 100:+.1f}%")

    if p_val < 0.05 and delta > 0:
        print("\nCONCLUSION: Stochastic Solver is statistically superior (p<0.05).")
    elif p_val < 0.05 and delta < 0:
        print("\nCONCLUSION: Naive baseline is statistically superior (p<0.05). Recalibrate.")
    else:
        print("\nCONCLUSION: No significant difference at p<0.05.")
    print("="*50 + "\n")

if __name__ == "__main__":
    run_stress_test(1000)
