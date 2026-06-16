import numpy as np

class EconomyMDP:
    def __init__(self):
        self.max_rounds = 12
        self.max_bank = 45000
        self.bin_size = 500
        self.num_bins = (self.max_bank // self.bin_size) + 1
        
        # VCT Standard Parameters
        self.win_bonus = 3000
        self.loss_bonus = 1900
        
        # Initialize Value table: V[t][b]
        self.V = np.zeros((self.max_rounds + 1, self.num_bins))
        
        # Actions: Updated 5-Tier System (Team Costs)
        self.actions = {
            "Eco": 500 * 5,    # 2.5k
            "Anti-Eco": 1500 * 5,   # 7.5k
            "Brawl": 3000 * 5,  # 15k
            "Full": 4800 * 5,   # 24k
            "Elite": 6500 * 5   # 32.5k
        }

    def _discretize(self, amount):
        """Map a continuous credit amount to the nearest bin index."""
        amount = max(0, min(self.max_bank, amount))
        return int(round(amount / self.bin_size))

    def _get_transition(self, current_bank, spend_amount):
        """
        Calculates expected Next Bank and probability of winning.
        Benchmarked against VCT 2021-2026 plateaus.
        """
        actual_spend = min(current_bank, spend_amount)
        bank_after_spend = current_bank - actual_spend
        
        # Piecewise win probability based on team-level plateaus
        # Using the "Valley of Death" logic found in research
        if actual_spend <= 5000:
            p_win = 0.30 # Pistol bias / pure eco
        elif actual_spend <= 10000:
            p_win = 0.17 # The Save Valley
        elif actual_spend <= 20000:
            p_win = 0.45 # The Brawl
        elif actual_spend <= 27500:
            p_win = 0.60 # Full Buy stability
        else:
            p_win = 0.72 # Elite dominance
            
        # If win, team survives e.g. 50% on average
        survive_value_win = actual_spend * 0.5
        b_win = bank_after_spend + (self.win_bonus * 5) + survive_value_win
        
        # If loss, team survives maybe 10%.
        survive_value_loss = actual_spend * 0.1
        b_loss = bank_after_spend + (self.loss_bonus * 5) + survive_value_loss
        
        return p_win, self._discretize(b_win), self._discretize(b_loss)

    def solve(self):
        """
        Backward induction to calculate $V_t(B)$.
        Loop stops at t=1: V[0] is intentionally left zero since rounds are 1-indexed
        and no decision is taken at t=0. Callers passing round_num=0 will get EV=0.
        """
        for t in range(self.max_rounds - 1, 0, -1):
            for b_idx in range(self.num_bins):
                current_bank = b_idx * self.bin_size
                
                best_val = 0.0
                for action_name, spend in self.actions.items():
                    if spend > current_bank:
                        continue
                        
                    p_win, b_win_idx, b_loss_idx = self._get_transition(current_bank, spend)
                    
                    # Bellman optimality for future win expectation
                    ev = p_win + p_win * self.V[t+1][b_win_idx] + (1 - p_win) * self.V[t+1][b_loss_idx]
                    
                    if ev > best_val:
                        best_val = ev
                        
                self.V[t][b_idx] = best_val
                
        print("MDP solved via backward induction (5-tier calibration).")

    def get_future_ev(self, round_num, current_bank, spend_amount):
        """
        Get the Future Expected Value V_{t+1}(B_next).
        """
        if round_num >= self.max_rounds:
            return 0.0
            
        _, b_win_idx, b_loss_idx = self._get_transition(current_bank, spend_amount)
        
        # Average EV across outcomes (MILP handles the p_win specific logic)
        ev_win = self.V[round_num + 1][b_win_idx]
        ev_loss = self.V[round_num + 1][b_loss_idx]
        
        return 0.5 * ev_win + 0.5 * ev_loss

if __name__ == "__main__":
    mdp = EconomyMDP()
    mdp.solve()
    print("EV for round 5 with 20000 credits saving 5000:", mdp.get_future_ev(5, 20000, 5000))
