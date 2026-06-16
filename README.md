# Stochastic Valorant Economy Optimizer

A data-driven "shotcaller" that decides how a *Valorant* team should spend its credits each round to maximize the probability of winning now while protecting the future bank. It combines four AI/operations-research disciplines, and a live interactive app sits on top.

**Live demo:** https://huggingface.co/spaces/mannpawar/ValorantTeamEconomyOptimizer

---

## The problem

Valorant is a game of stochastic economy. Teams routinely lose value to "semi-buys" that drain the bank without meaningfully raising win probability, and to panic-buying or over-saving that ignores long-term expected value. This system replaces gut feeling with an optimized buy policy.

## Architecture

| Component | Role | Implementation |
|---|---|---|
| **XGBoost** | Predicts round-win probability for each loadout tier from map, side, skill, and enemy economy | `ml_predictor.py`, trained on 2.9M round samples |
| **MDP** | Solves the long-horizon economy game by backward induction, valuing each credit saved or spent | `mdp_solver.py` |
| **MILP** | Assigns optimal team-wide loadouts across players given the win weights and constraints | `gurobi_optimizer.py`, `scipy_optimizer.py` (HiGHS) |
| **LLM layer** | Turns natural-language situational input into hard solver constraints (e.g. `max_snipers`, `force_buy`) | `llm_agent.py` |

`pipeline.py` wires these together; `app.py` is the Streamlit front-end; `monte_carlo_validator.py` evaluates the policy.

## Validation

The round-win model and the buy policy are evaluated honestly:

- **Round-win model:** ROC AUC **0.71**, accuracy 0.65 on a held-out split (2.9M samples).
- **Policy:** in a **paired** Monte Carlo simulation (the same 1,000 match seeds replayed for both policies, opponent economy modeled per round), the EV-aware solver beats a naive save/buy rule by **+0.87 rounds per match (+7.2% absolute win rate)**, 95% CI [0.79, 0.95], paired t-test p < 1e-89.

Reproduce with:

```bash
python monte_carlo_validator.py
```

This is a self-consistent simulation (the learned win-probability model drives both the policy choice and the round outcome), so it measures whether EV-aware buying dominates a naive rule under the model's own world, not real-match ground truth.

---

## Repository layout

```
app.py                     Streamlit interactive dashboard (the live demo)
pipeline.py                End-to-end orchestration
ml_predictor.py            XGBoost round-win model (5-tier loadout system)
mdp_solver.py              Backward-induction economy MDP
gurobi_optimizer.py        MILP team-loadout assignment (Gurobi)
scipy_optimizer.py         MILP fallback via SciPy HiGHS
monte_carlo_validator.py   Paired simulation: solver vs naive, with CI and t-test
llm_agent.py               LLM -> solver-constraint bridge
train_and_save.py          Trains and serializes the round-win model
vct_model.pkl              Pre-trained round-win model (so the app runs without raw data)
```

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py          # launch the dashboard locally
python monte_carlo_validator.py   # reproduce the validation numbers
```

The raw multi-year VCT match dataset (~1.3 GB) is not included. The repository ships the pre-trained `vct_model.pkl` so the optimizer and validator run out of the box; to retrain from scratch, point `ml_predictor.py` at a local copy of the VCT data and run `train_and_save.py`.

## Notes on robustness

The data pipeline handles real-world VCT quirks: players named "nan", non-competitive "TBD" teams, missing loadout values (multi-tier fallback), and regional API gaps across five years of match history.
