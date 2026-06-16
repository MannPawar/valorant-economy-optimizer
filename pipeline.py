import json
import os
import pickle
import time
import sys

from ml_predictor import ValorantMLPredictor, DataNotFoundError, SchemaMismatchError
from mdp_solver import EconomyMDP
from llm_agent import ShotcallerAgent, TacticalAgentFailure
from gurobi_optimizer import EconomyMILP, SolverFailure


def _load_or_train_predictor(model_path="vct_model.pkl"):
    ml = ValorantMLPredictor(data_dir="data")
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            data = pickle.load(f)
        ml.model = data["model"]
        ml.loadout_tiers = data.get("loadout_tiers", ml.loadout_tiers)
        ml.map_categories = data.get("map_categories")
        ml.is_trained = True
        print(f"  -> Loaded predictor from {model_path}.")
    else:
        ml.train()
    return ml

def simulate_buy_phase():
    print("="*60)
    print("[START] INITIALIZING STOCHASTIC TEAM ECONOMY OPTIMIZATION PIPELINE")
    print("="*60)
    
    try:
        # 1. Initialize and Train ML Predictor
        print("\n[Module 1] Initializing XGBoost ML Predictor...")
        ml_predictor = _load_or_train_predictor()
        
        # Mocking a match state for the simulation
        match_state = {
            'map_encoded': 0, # Ascent
            'side_encoded': 1, # Defender
            'enemy_loadout_value': 22500, # Full buy
            'team_mean_rating': 1.15, # High performance team
        }
        
        weights = ml_predictor.get_marginal_weights(match_state)
        print("  -> Base Marginal Win Probability Weights ($W_j$):")
        for tier, w in weights.items():
            print(f"     {tier}: {w:.4f}")
            
        # 2. Initialize and Solve MDP
        print("\n[Module 2] Solving 12-Round Stochastic Economy MDP...")
        mdp = EconomyMDP()
        mdp.solve()
        print("  -> Expected Value table populated via backward induction (5-Tier).")
        
        # 3. Analyze NLP Context with LLM
        print("\n[Module 3] Engaging LLM Shotcaller Context Engine...")
        llm = ShotcallerAgent()
        current_round = 11
        current_bank = 14000
        situation_text = f"It is round {current_round}, we are down 4-6, the enemy runs double operator setups on this map, and our ultimate economy is weak. We have {current_bank} credits. Let's make sure we can at least buy decent rifles next round, keep saving minimum Bank limits."
        
        print(f"  -> Input Context: '{situation_text}'")
        constraints = llm.analyze_situation(situation_text)
        print("  -> Parsed JSON Constraints from Agent:")
        print(json.dumps(constraints, indent=4))
        
        # 4. Gurobi MILP Formulation
        print("\n[Module 4] Compiling and Optimizing Gurobi MILP Engine...")
        
        # Implement dynamic lambda decay logic
        alpha = 1.0
        lambda_tradeoff = max(0, 1 - (current_round / 12.0)) * alpha
        
        print(f"  -> Dynamic Lambda Tradeoff (Round {current_round}): {lambda_tradeoff:.3f}")
        print(f"  -> Current Bank: {current_bank} credits")
        
        optimizer = EconomyMILP(
            mdp_solver=mdp,
            ml_weights=weights,
            llm_constraints=constraints,
            current_bank=current_bank,
            current_round=current_round,
            lambda_param=lambda_tradeoff
        )
        
        result = optimizer.solve()
        
        print("\n" + "="*30 + " OPTIMIZATION RESULT " + "="*30)
        print(f"-> Objective Value: {result['objective_value']:.4f}")
        print(f"-> Total Team Spend: {result['team_spend']} credits")
        print(f"-> Remaining Bank: {result['remaining_bank']} credits")
        print("\n[OPTIMAL PLAYER ASSIGNMENTS]")
        for player, loadout in result['assignments'].items():
            print(f"  - {player}: {loadout}")
        print("="*81 + "\n")

    except (DataNotFoundError, SchemaMismatchError, TacticalAgentFailure, SolverFailure) as e:
        print(f"\n[PIPELINE CRITICAL ERROR] {type(e).__name__}: {e}")
        print("Aborting optimization. Fix the underlying issue and restart.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[PIPELINE UNEXPECTED FAILURE] {type(e).__name__}: {e}")
        sys.exit(1)

if __name__ == "__main__":
    start = time.time()
    simulate_buy_phase()
    print(f"Pipeline executed in {time.time() - start:.2f} seconds.")
