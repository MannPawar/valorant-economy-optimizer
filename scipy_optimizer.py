import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

class SolverFailure(Exception):
    """Raised when the optimization fails or cannot be initialized."""
    pass

class EconomyMILP:
    def __init__(self, mdp_solver, ml_weights, llm_constraints, current_bank, current_round, lambda_param=0.95):
        self.mdp = mdp_solver
        self.ml_weights = ml_weights
        self.llm_constraints = llm_constraints
        self.current_bank = current_bank
        self.current_round = current_round
        self.lambda_param = lambda_param
        
        # 5-Tier Cost Model
        self.costs = {
            "Eco": 500,
            "Anti-Eco": 1500,
            "Brawl": 3000,
            "Full": 4800,
            "Elite": 6500
        }
        self.loadout_order = ["Eco", "Anti-Eco", "Brawl", "Full", "Elite"]
        self.num_players = 5
        self.num_tiers = 5
        self.num_vars = self.num_players * self.num_tiers

    def solve(self):
        """
        Solves the Economy optimization using scipy.optimize.milp.
        Maximizes Objective = Immediate Win Prob + Lambda * Future EV.
        """
        # Objective Coefficients (Negated for minimization)
        # c dimension: (25,)
        c = np.zeros(self.num_vars)
        risk_multiplier = self.llm_constraints.get("risk_tolerance_multiplier", 1.0)
        base_ev = self.mdp.get_future_ev(self.current_round, self.current_bank, 0)

        for i in range(self.num_players):
            for j_idx, tier in enumerate(self.loadout_order):
                idx = i * self.num_tiers + j_idx
                
                # Immediate Utility
                win_prob_term = self.ml_weights[tier] * risk_multiplier
                
                # Marginal Future EV Penalty
                ev_if_spent = self.mdp.get_future_ev(self.current_round, self.current_bank, self.costs[tier])
                marginal_ev_cost = (ev_if_spent - base_ev) / 5.0
                
                # Objective coefficient (Max win + EV) -> Negative for SciPy Min
                c[idx] = -(win_prob_term + (self.lambda_param * marginal_ev_cost))

        # Constraints (A @ x)
        A = []
        b_l = []
        b_u = []

        # 1. One Loadout Per Player (Equality: Sum over j for each i == 1)
        # Dim: 5 constraints
        for i in range(self.num_players):
            row = np.zeros(self.num_vars)
            row[i * self.num_tiers : (i + 1) * self.num_tiers] = 1
            A.append(row)
            b_l.append(1)
            b_u.append(1)

        # 2. Total Budget Constraint (Cost @ x <= Current Bank)
        # Dim: 1 constraint
        budget_row = np.zeros(self.num_vars)
        for i in range(self.num_players):
            for j_idx, tier in enumerate(self.loadout_order):
                budget_row[i * self.num_tiers + j_idx] = self.costs[tier]
        A.append(budget_row)
        b_l.append(-np.inf)
        b_u.append(self.current_bank)

        # 3. Max Snipers (Elite) Constraint
        # Dim: 1 constraint
        max_snipers = self.llm_constraints.get("max_snipers", 1)
        sniper_row = np.zeros(self.num_vars)
        for i in range(self.num_players):
            sniper_row[i * self.num_tiers + 4] = 1 # Elite index is 4
        A.append(sniper_row)
        b_l.append(-np.inf)
        b_u.append(max_snipers)

        # 4. Min Bank Next Round Constraint
        # Formula: (Bank + 1900) - Spend >= Target
        # Equivalently: Spend <= Bank + 1900 - Target
        min_target = self.llm_constraints.get("min_bank_next_round", 0)
        max_allowed_spend = self.current_bank + 1900 - min_target
        A.append(budget_row) # Re-use budget row
        b_l.append(-np.inf)
        b_u.append(max(0, max_allowed_spend))

        # 5. Force Buy Constraint (Spend >= 0.8 * Bank)
        if self.llm_constraints.get("force_buy", False):
            A.append(budget_row)
            b_l.append(0.8 * self.current_bank)
            b_u.append(np.inf)

        # Setup SciPy Model
        constraints = LinearConstraint(np.array(A), np.array(b_l), np.array(b_u))
        bounds = Bounds(0, 1) # Binary variables
        integrality = np.ones(self.num_vars) # All variables are integers (binary given bounds [0,1])

        # Solve
        res = milp(c=c, constraints=constraints, bounds=bounds, integrality=integrality)

        if not res.success:
            raise SolverFailure(f"Scipy MILP failed to find an optimal solution: {res.message}")

        # Parse Result
        solution = {"assignments": {}, "team_spend": 0}
        for i in range(self.num_players):
            for j_idx, tier in enumerate(self.loadout_order):
                idx = i * self.num_tiers + j_idx
                if res.x[idx] > 0.5:
                    solution["assignments"][f"Player_{i+1}"] = tier
                    solution["team_spend"] += self.costs[tier]
        
        solution["remaining_bank"] = self.current_bank - solution["team_spend"]
        solution["objective_value"] = -res.fun # Back to positive
        return solution

if __name__ == "__main__":
    # Mock for testing
    class MockMDP:
        def get_future_ev(self, r, b, s): return b * 0.0001 - s * 0.0001
            
    mdp = MockMDP()
    weights = {"Eco": 0.36, "Anti-Eco": 0.17, "Brawl": 0.45, "Full": 0.58, "Elite": 0.74}
    constraints = {"force_buy": False, "max_snipers": 1, "risk_tolerance_multiplier": 1.0, "min_bank_next_round": 1000}
    
    milp_solver = EconomyMILP(mdp, weights, constraints, 20000, 5, 0.95)
    print("Scipy Optimization Result:", milp_solver.solve())
