import os
import glob
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

class DataNotFoundError(Exception):
    """Raised when no valid VCT data is found in the specified directory."""
    pass

class SchemaMismatchError(Exception):
    """Raised when the data schema does not match expected columns and mapping fails."""
    pass

class ValorantMLPredictor:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.model = xgb.XGBClassifier(
            objective="binary:logistic",
            n_estimators=200,      # Increased for better convergence
            learning_rate=0.08,    # Slightly lower for more robust learning
            max_depth=7,           # Deeper to capture relative value interactions
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        self.is_trained = False
        self.map_categories = None  # Persisted map->code mapping, set during training

        # Data-driven 5-tier loadout system
        self.loadout_tiers = {
            "Eco": {"min": 0, "max": 1000, "avg": 500},
            "Anti-Eco": {"min": 1001, "max": 2000, "avg": 1500},
            "Brawl": {"min": 2001, "max": 4000, "avg": 3000},
            "Full": {"min": 4001, "max": 5500, "avg": 4800},
            "Elite": {"min": 5501, "max": 9000, "avg": 6500}
        }
        
    def _parse_data(self):
        """
        Parses VCT datasets across all year folders.
        """
        all_eco = []
        all_rounds = []
        
        years = [f"vct_{year}" for year in range(2021, 2027)]
        found_any = False
        
        for year in years:
            year_path = os.path.join(self.data_dir, year)
            if not os.path.exists(year_path):
                continue
                
            eco_files = glob.glob(os.path.join(year_path, "matches", "eco_rounds.csv"))
            round_files = glob.glob(os.path.join(year_path, "matches", "overview.csv"))
            
            if eco_files or round_files:
                found_any = True
            
            for f in eco_files:
                try:
                    # Using na_filter=False to prevent player/team 'nan' from being read as Null
                    df = pd.read_csv(f, na_filter=False)
                    all_eco.append(df)
                except Exception as e:
                    print(f"Warning: Failed to read {f}: {e}")
                    
            for f in round_files:
                try:
                    df = pd.read_csv(f, low_memory=False, na_filter=False)
                    all_rounds.append(df)
                except Exception as e:
                    print(f"Warning: Failed to read {f}: {e}")
                    
        if not found_any:
            raise DataNotFoundError(f"No VCT data directories or files found in '{self.data_dir}'.")
            
        if not all_eco:
            raise DataNotFoundError("No 'eco_rounds.csv' files were successfully loaded.")
            
        eco_df = pd.concat(all_eco, ignore_index=True)
        
        # Filter out "TBD" teams which are non-competitive placeholders
        eco_df = eco_df[eco_df['Team'] != "TBD"]
        
        rounds_df = pd.concat(all_rounds, ignore_index=True) if all_rounds else pd.DataFrame()
        
        return self._preprocess(eco_df, rounds_df)

    def _preprocess(self, eco_df, rounds_df):
        """
        Implements Symmetric Join for Enemy Loadout and Skill Integration.
        Handles missing 2025+ values via 'Type' fallback.
        """
        # 1. Base Target Mapping
        if 'Outcome' in eco_df.columns:
            eco_df['round_win'] = eco_df['Outcome'].str.strip().str.lower().map({'win': 1, 'loss': 0}).fillna(0)
        else:
            raise SchemaMismatchError("Crucial 'Outcome' column missing from dataset.")

        # 2. Economy Mapping (Self)
        # Source values come in two formats: bare integers ("15500") and abbreviated
        # strings ("15.5k"). We strip the trailing letter then disambiguate by
        # magnitude in fill_eco — values <100 are assumed to be the "k"-suffixed
        # form and scaled by 1000.
        eco_df['team_loadout_value_raw'] = pd.to_numeric(
            eco_df['Loadout Value'].replace(r'[a-zA-Z]', '', regex=True),
            errors='coerce'
        )
        
        # Fallback ranges for missing loadout values (Masters Toronto 2025+)
        mapping_ranges = {
            'Eco: 0-5k': (0, 5000),
            'Semi-eco: 5-10k': (5001, 10000),
            'Semi-buy: 10-20k': (10001, 20000),
            'Full buy: 20k+': (20001, 35000)
        }
        
        def fill_eco(row):
            if pd.isna(row['team_loadout_value_raw']) or row['team_loadout_value_raw'] == "":
                # Fallback to the 'Type' column if numerical value is missing
                r = mapping_ranges.get(row['Type'], (0, 5000))
                return (r[0] + r[1]) / 2.0 # Use mid-point for stability
            
            val = row['team_loadout_value_raw']
            return val * 1000 if val < 100 else val

        eco_df['team_loadout_value'] = eco_df.apply(fill_eco, axis=1)

        # 3. Symmetric Join for Enemy Loadout
        # Create a lookup table for (Match, Round, Team) -> Loadout
        eco_lookup = eco_df[['Match Name', 'Round Number', 'Team', 'team_loadout_value']].copy()
        
        # Merge to find the opponent's loadout
        # We join eco_df with itself on Match Name and Round Number
        merged_df = pd.merge(eco_df, eco_lookup, on=['Match Name', 'Round Number'], suffixes=('', '_opp'))
        # Keep only rows where Team is not the same as Team_opp
        df = merged_df[merged_df['Team'] != merged_df['Team_opp']].copy()
        df = df.rename(columns={'team_loadout_value_opp': 'enemy_loadout_value'})

        # 4. Skill Feature Integration (Rating from overview)
        if not rounds_df.empty and 'Rating' in rounds_df.columns:
            # Ensure Rating is numeric (it might be object/string due to na_filter=False)
            rounds_df['Rating'] = pd.to_numeric(rounds_df['Rating'], errors='coerce')
            
            # Group by Match/Team to get average combat rating
            team_skill = rounds_df.groupby(['Match Name', 'Team'])['Rating'].mean().reset_index()
            team_skill = team_skill.rename(columns={'Rating': 'team_mean_rating'})
            
            df = pd.merge(df, team_skill, on=['Match Name', 'Team'], how='left')
            # Fallback for skill if no match overview exists
            df['team_mean_rating'] = df['team_mean_rating'].fillna(1.0)
        else:
            df['team_mean_rating'] = 1.0

        # 5. Handle Other Features (Side, Map)
        # Side is not reliably round-aligned in overview.csv (often "both"), so we
        # fix it to 0. A noisy random feature would actively harm training.
        df['side_encoded'] = 0

        # Persist the map -> code mapping so inference uses the same encoding.
        cat = df['Map'].astype('category')
        self.map_categories = {name: code for code, name in enumerate(cat.cat.categories)}
        df['map_encoded'] = cat.cat.codes
        # Note: team_survival_rate_prev was a dead feature — there is no reliable
        # round-level survival data, so it stayed constant in training and added
        # no signal. Dropped from the schema entirely.

        # Final Feature Set
        features = ['map_encoded', 'side_encoded', 'team_loadout_value',
                    'enemy_loadout_value', 'team_mean_rating']
        
        model_df = df[features + ['round_win']].copy().dropna()
        
        if model_df.empty:
            raise SchemaMismatchError("Preprocessing resulted in an empty feature set after symmetric join.")
            
        print(f"Preprocessing complete. Final training set size: {len(model_df)}")
        return model_df

    def train(self):
        """
        Trains the XGBoost model and calculates accuracy + ROC AUC.
        """
        print("Parsing and preprocessing data for advanced training...")
        df = self._parse_data()
        
        features = ['map_encoded', 'side_encoded', 'team_loadout_value',
                    'enemy_loadout_value', 'team_mean_rating']
        X = df[features]
        y = df['round_win']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print(f"Training XGBoost on {len(X_train)} samples with symmetric economy features...")
        self.model.fit(X_train, y_train)
        
        preds = self.model.predict(X_test)
        probs = self.model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        
        print(f"XGBoost Model trained.")
        print(f"  -> Validation Accuracy: {acc:.4f}")
        print(f"  -> Validation ROC AUC: {auc:.4f}")
        
        self.is_trained = True
        
    def get_marginal_weights(self, match_state):
        """
        Calculates marginal win-probability weights (W_j) for each loadout tier.
        """
        if not self.is_trained:
            self.train()
            
        weights = {}
        for tier, bounds in self.loadout_tiers.items():
            base_team_value = bounds["avg"] * 5 
            
            df = pd.DataFrame([{
                'map_encoded': match_state['map_encoded'],
                'side_encoded': match_state['side_encoded'],
                'team_loadout_value': base_team_value,
                'enemy_loadout_value': match_state.get('enemy_loadout_value', 20000),
                'team_mean_rating': match_state.get('team_mean_rating', 1.0),
            }])
            
            prob_win = self.model.predict_proba(df)[0][1]
            weights[tier] = prob_win
            
        # Enforce Monotonicity
        sorted_tiers = sorted(self.loadout_tiers.keys(), key=lambda k: self.loadout_tiers[k]["avg"])
        last_weight = 0.0
        for tier in sorted_tiers:
            if weights[tier] < last_weight:
                weights[tier] = last_weight
            last_weight = weights[tier]
            
        return weights

if __name__ == "__main__":
    predictor = ValorantMLPredictor()
    try:
        predictor.train()
        state = {
            'map_encoded': 0,
            'side_encoded': 0,
            'enemy_loadout_value': 20000,
            'team_mean_rating': 1.1,
        }
        W_j = predictor.get_marginal_weights(state)
        print("Marginal Weights ($W_j$):", W_j)
    except Exception as e:
        print(f"PIPELINE CRITICAL ERROR: {e}")
