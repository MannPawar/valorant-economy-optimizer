try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    gp = None
    GRB = None

class SolverFailure(Exception):
    """Raised when the Gurobi optimization fails or cannot be initialized."""
    pass

class EconomyMILP:
    def __init__(self, mdp_solver, ml_weights, llm_constraints, current_bank, current_round, lambda_param=0.95):
        """
        mdp_solver: Instance of EconomyMDP, solved.
        ml_weights: dict of {tier: win_probability_weight} from ML predictor
        llm_constraints: dict from LLM Shotcaller
        current_bank: int total team credits
        current_round: int (1-12)
        lambda_param: trade-off parameter between win probability and future EV
        """
        self.mdp = mdp_solver
        self.ml_weights = ml_weights
        self.llm_constraints = llm_constraints
        self.current_bank = current_bank
        self.current_round = current_round
        self.lambda_param = lambda_param
        
        # New 5-Tier Data-Driven Cost Model (Player Levels)
        self.costs = {
            "Eco": 500,
            "Anti-Eco": 1500,
            "Brawl": 3000,
            "Full": 4800,
            "Elite": 6500
        }
        self.players = range(1, 6)
        self.loadouts = list(self.costs.keys())
        
    def solve(self):
        if gp is None:
            raise SolverFailure("Gurobipy library not found. Ensure gurobipy is installed in the current environment.")
            
        # Create a new model
        try:
            m = gp.Model("valorant_economy")
            m.setParam("OutputFlag", 0) 
        except gp.GurobiError as e:
            raise SolverFailure(f"Gurobi initialization failed (check license/env): {e}")
        
        # Decision Variables: x[i, j] == 1 if player i buys loadout j
        x = {}
        for i in self.players:
            for j in self.loadouts:
                x[i, j] = m.addVar(vtype=GRB.BINARY, name=f"x_{i}_{j}")
                
        # 1. Base Constraint: Exactly one loadout per player
        for i in self.players:
            m.addConstr(gp.quicksum(x[i, j] for j in self.loadouts) == 1, name=f"one_loadout_p{i}")
            
        # 2. Budget Constraint
        m.addConstr(
            gp.quicksum(self.costs[j] * x[i, j] for i in self.players for j in self.loadouts) <= self.current_bank,
            name="team_budget"
        )
        
        # 3. LLM Constraint: max_snipers (Mapping to Elite tier)
        max_snipers = self.llm_constraints.get("max_snipers", 1)
        m.addConstr(
            gp.quicksum(x[i, "Elite"] for i in self.players) <= max_snipers,
            name="max_snipers"
        )
        
        # 4. LLM Constraint: min_bank_next_round
        min_bank = self.llm_constraints.get("min_bank_next_round", 0)
        round_income_estimate = 1900 # Minimum loss bonus guarantee
        m.addConstr(
            (self.current_bank + round_income_estimate) - gp.quicksum(self.costs[j] * x[i, j] for i in self.players for j in self.loadouts) >= min_bank,
            name="min_bank_next_round"
        )
        
        # 5. LLM Constraint: force_buy overriding saving logic
        if self.llm_constraints.get("force_buy", False):
            # Relaxed for solver feasibility: Must spend at least 80% of available bank
            m.addConstr(
                gp.quicksum(self.costs[j] * x[i, j] for i in self.players for j in self.loadouts) >= 0.8 * self.current_bank,
                name="force_buy_spend"
            )
            
        risk_multiplier = self.llm_constraints.get("risk_tolerance_multiplier", 1.0)
        base_ev = self.mdp.get_future_ev(self.current_round, self.current_bank, 0)
        
        objective_expr = 0
        for i in self.players:
            for j in self.loadouts:
                # Immediate win probability contribution
                win_prob_term = self.ml_weights[j] * risk_multiplier
                
                # Approximate linear marginal EV drop for spending C_j
                ev_if_spent = self.mdp.get_future_ev(self.current_round, self.current_bank, self.costs[j])
                marginal_ev_cost = (ev_if_spent - base_ev) / 5.0 
                
                coeff = win_prob_term + (self.lambda_param * marginal_ev_cost)
                objective_expr += coeff * x[i, j]
                
        m.setObjective(objective_expr, GRB.MAXIMIZE)
        
        try:
            m.optimize()
            
            if m.status == GRB.OPTIMAL:
                solution = {"assignments": {}, "team_spend": 0}
                for i in self.players:
                    for j in self.loadouts:
                        if x[i, j].X > 0.5:
                            solution["assignments"][f"Player_{i}"] = j
                            solution["team_spend"] += self.costs[j]
                solution["remaining_bank"] = self.current_bank - solution["team_spend"]
                solution["objective_value"] = m.objVal
                return solution
            else:
                raise SolverFailure(f"Optimization failed with Gurobi status {m.status}. Check constraints for feasibility.")
                
        except gp.GurobiError as e:
            raise SolverFailure(f"Gurobi runtime error: {str(e)}")

if __name__ == "__main__":
    # Mock definitions for testing
    class MockMDP:
        def get_future_ev(self, r, b, s):
            return b * 0.0001 - s * 0.0001
            
    mdp = MockMDP()
    weights = {"Eco": 0.36, "Anti-Eco": 0.17, "Brawl": 0.45, "Full": 0.58, "Elite": 0.74}
    constraints = {"force_buy": False, "max_snipers": 1, "risk_tolerance_multiplier": 1.0, "min_bank_next_round": 1000}
    
    try:
        milp = EconomyMILP(mdp, weights, constraints, 20000, 5, 0.95)
        res = milp.solve()
        print("Optimization Result:", res)
    except Exception as e:
        print(f"PIPELINE CRITICAL ERROR: {e}")
