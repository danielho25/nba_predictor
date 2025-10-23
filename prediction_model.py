"""
Copyright (c) 2025 Daniel C Ho
This code is for educational and non-commercial use only.
You may use, modify, and share it for learning purposes, but not for commercial use.
"""


import time
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, plot_importance
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from scrape_data import (
    clean_team_total_data,
    clean_team_adv_data,
    clean_team_opp_totals,
    clean_advanced_data,
    clean_player_totals_data
)


class Features:
    # moved cleaning methods to scrape_data.py
    def engineer_team_features(self):
        """engineer features for the team section"""
        team_totals = clean_team_total_data()
        opp_teams_df = clean_team_opp_totals()
        team_adv_data = clean_team_adv_data()

        team_train_data = pd.DataFrame()

        # Set team and season identifiers
        team_train_data['team'] = team_totals['team']
        team_train_data['season'] = team_totals['season']
        team_train_data['is_champion'] = team_totals['champion']

        # Calculate possessions
        team_train_data['possessions'] = (
                team_totals['fga'] - team_totals['orb'] +
                team_totals['tov'] + (0.44 * team_totals['fta'])
        )
        team_train_data['opp_pos'] = (
                opp_teams_df['fga'] - opp_teams_df['orb'] +
                opp_teams_df['tov'] + (0.44 * opp_teams_df['fta'])
        )

        # Calculate efficiency ratings
        team_train_data['net_rtg'] = team_adv_data['ortg'] - team_adv_data['drtg']
        team_train_data['off_eff'] = 100 * (team_totals['pts'] / team_train_data['possessions'])
        team_train_data['def_eff'] = 100 * (opp_teams_df['pts'] / team_train_data['opp_pos'])

        # Get other team features from advanced stats
        # team_train_data['mov'] = team_adv_data['mov']
        # team_train_data['sos'] = team_adv_data['sos']
        # team_train_data['srs'] = team_adv_data['srs']
        # team_train_data['ortg'] = team_adv_data['ortg']
        # team_train_data['drtg'] = team_adv_data['drtg']
        # team_train_data['nrtg'] = team_adv_data['nrtg']
        team_train_data['pace'] = team_adv_data['pace']
        team_train_data['ts%'] = team_adv_data['ts%']
        team_train_data['efg%'] = team_adv_data['efg%']
        team_train_data['tov%'] = team_adv_data['tov%']

        print(f"✓ Engineered {len(team_train_data.columns)} team features")
        print(f"✓ Dataset shape: {team_train_data.shape}\n")

        return team_train_data

    def compute_player_ortg(self, include_floor_pct=False):
        player_totals = clean_player_totals_data()
        team_totals = clean_team_total_data()  # needed for calculations for player ORTG
        team_opp_totals = clean_team_opp_totals()

        # Player offensive rating: https://www.basketball-reference.com/about/ratings.html

        # Calculate qAST (quality of assists)
        qAST = (player_totals['mp'] / (team_totals['mp'] / 5)) * \
               (1.14 * ((team_totals['ast'] - player_totals['ast']) / team_totals['fg'])) + \
               ((team_totals['ast'] / team_totals['mp'] * player_totals['mp'] * 5 - player_totals[
                   'ast']) /
                (team_totals['fg'] / team_totals['mp'] * player_totals['mp'] * 5 - player_totals[
                    'fg'])) * \
               (1 - (player_totals['mp'] / team_totals['mp'] / 5))

        # Field goal part of scoring possessions
        fg_part = (player_totals['fg']) * (1 - 0.5 * (
                (player_totals['pts'] - player_totals['ft']) / (2 * player_totals['fga'])) * qAST)

        # Assist part of scoring possessions
        ast_part = 0.5 * (((team_totals['pts'] - team_totals['fta']) - (
                player_totals['pts'] - player_totals['ft'])) /
                          (2 * (team_totals['fga'] - player_totals['fga']))) * player_totals['ast']

        # Free throw part of scoring possessions
        ft_part = (1 - (1 - (player_totals['ft'] / player_totals['fta'])) ** 2) * 0.4 * player_totals['fta']

        # Team scoring possessions
        team_scoring_poss = team_totals['fg'] + (
                1 - (1 - (team_totals['ft'] / team_totals['fta'])) ** 2) * team_totals['fta'] * 0.4

        # Team offensive rebound percentage
        team_orb_pct = team_totals['orb'] / (
                team_totals['orb'] + team_opp_totals['trb'] - team_opp_totals['orb'])

        # Team play percentage
        team_play_pct = team_scoring_poss / (
                team_totals['fga'] + team_totals['fta'] * 0.4 + team_totals['tov'])

        # Team offensive rebound weight
        team_orb_weight = ((1 - team_orb_pct) * team_play_pct) / (
                (1 - team_orb_pct) * team_play_pct + team_orb_pct * (1 - team_play_pct))

        # Offensive rebound part of scoring possessions
        orb_part = player_totals['orb'] * team_orb_weight * team_play_pct

        # Scoring possessions
        scoring_pos = (fg_part + ast_part + ft_part) * (
                1 - (team_totals['orb'] / team_scoring_poss) * team_orb_weight * team_play_pct) + orb_part

        # Calculate missed fg and missed ft possessions
        missed_fg_poss = (player_totals['fga'] - player_totals['fg']) * (1 - 1.07 * team_orb_pct)
        missed_ft_poss = ((1 - (player_totals['ft'] / player_totals['fta'])) ** 2) * 0.4 * player_totals['fta']

        # Total possessions
        total_poss = scoring_pos + missed_fg_poss + missed_ft_poss + player_totals['tov']

        # Calculate elements for individual points produced by a player
        pprod_fg_part = 2 * (player_totals['fg'] + 0.5 * player_totals['3p']) * \
                        (1 - 0.5 * ((player_totals['pts'] - player_totals['ft']) / (
                                2 * player_totals['fga'])) * qAST)

        pprod_ast_part = 2 * (
                ((team_totals['fg'] - player_totals['fg']) + 0.5 * (
                        team_totals['3p'] - player_totals['3p']))
                / (team_totals['fg'] - player_totals['fg'])
        ) * 0.5 * (
                                 ((team_totals['pts'] - team_totals['ft']) - (
                                         player_totals['pts'] - player_totals['ft']))
                                 / (2 * (team_totals['fga'] - player_totals['fga']))
                         ) * player_totals['ast']

        pprod_orb_part = (
                player_totals['orb']
                * team_orb_weight
                * team_play_pct
                * (
                        team_totals['pts']
                        / (
                                team_totals['fg']
                                + (1 - (1 - (team_totals['ft'] / team_totals['fta'])) ** 2)
                                * 0.4
                                * team_totals['fta']
                        )
                )
        )

        # points produced
        pprod = (pprod_fg_part + pprod_ast_part + player_totals['ft']) * (
                1 - (team_totals['orb'] / team_scoring_poss) * team_orb_weight * team_play_pct) + pprod_orb_part

        # finally, player ortg
        player_ortg = 100 * (pprod / total_poss)

        # optional floor pos calculation
        floor_pct = scoring_pos / total_poss

        if include_floor_pct:
            return player_ortg, floor_pct
        else:
            return player_ortg

    def compute_player_defrtg(self):
        player_totals = clean_player_totals_data()
        team_totals = clean_team_total_data()  # needed for calculations for player ORTG
        team_opp_totals = clean_team_opp_totals()
        team_adv = clean_team_adv_data()

        dfg_pct = team_opp_totals['fg'] / team_opp_totals['fga']
        dor_pct = team_opp_totals['orb'] / (team_opp_totals['orb'] + team_opp_totals['drb'])
        # forced miss weight
        FMwt = (dfg_pct * (1 - dor_pct)) / (dfg_pct * (1 - dor_pct) + (1 - dfg_pct) * dor_pct)

        # calculate stops
        stops1 = player_totals['stl'] + player_totals['blk'] * FMwt * (1 - 1.07 * dor_pct) + player_totals['drb'] * (
                1 - FMwt)

        stops2 = (((team_opp_totals['fga'] - team_opp_totals['fg'] - team_opp_totals['blk']) / team_opp_totals[
            'mp']) * FMwt
                  * (1 - 1.07 * dor_pct) + (
                          (team_opp_totals['tov'] - team_opp_totals['stl']) / team_opp_totals['mp'])) * \
                 player_totals['mp'] \
                 + (player_totals['pf'] / team_opp_totals['pf']) * 0.4 * team_opp_totals['fta'] * (
                         1 - (team_opp_totals['ft'] / team_opp_totals['fta'])) ** 2

        stops = stops1 + stops2

        # team possessions (from https://www.nbastuffer.com/analytics101/possession/):
        team_poss = 0.5 * (
                (team_totals['fga'] + 0.4 * team_totals['fta'] - 1.07 * (
                        team_totals['orb'] / (team_totals['orb'] + team_opp_totals['drb'])) * (
                         team_totals['fga'] - team_totals['fg']) + team_totals['tov']) +
                (team_opp_totals['fga'] + 0.4 * team_opp_totals['fta'] - 1.07 * (
                        team_opp_totals['orb'] / (team_opp_totals['orb'] + team_totals['drb'])) * (
                         team_opp_totals['fga'] - team_opp_totals['fg']) + team_opp_totals['tov'])
        )

        # calculate stop pct
        stop_pct = (stops * team_opp_totals['mp']) / (team_poss * player_totals['mp'])

        # team drtg already calculated, calc d_ps_per_scposs (def pts per scoring poss)
        d_pts_per_scposs = team_opp_totals['pts'] / (
                team_opp_totals['fg'] + (1 - (1 - (team_opp_totals['ft'] / team_opp_totals['fta'])) ** 2) *
                team_opp_totals['fta'] * 0.4)

        # calc individual player drtg
        player_drtg = team_adv['drtg'] + 0.2 * (100 * d_pts_per_scposs * (1 - stop_pct) - team_adv['drtg'])

        return player_drtg

    def engineer_player_features(self):
        """
        Engineer player offensive rating, defensive rating, and other advanced features
        :return: DataFrame with engineered player features
        """
        player_advanced = clean_advanced_data()
        player_totals = clean_player_totals_data()
        team_totals = clean_team_total_data()
        team_opp_totals = clean_team_opp_totals()

        # Compute offensive and defensive ratings
        print("Computing player offensive ratings...")
        player_totals['player_ortg'], player_totals['floor_pct'] = self.compute_player_ortg(include_floor_pct=True)

        print("Computing player defensive ratings...")
        player_totals['player_drtg'] = self.compute_player_defrtg()

        # Net rating
        player_totals['player_net_rtg'] = player_totals['player_ortg'] - player_totals['player_drtg']

        # Usage rate (percentage of team plays used by player while on floor)
        player_totals['usg_rate'] = 100 * (
                (player_totals['fga'] + 0.44 * player_totals['fta'] + player_totals['tov']) *
                (team_totals['mp'] / 5)
        ) / (player_totals['mp'] * (
                team_totals['fga'] + 0.44 * team_totals['fta'] + team_totals['tov']))

        # True shooting percentage
        player_totals['ts_pct'] = player_totals['pts'] / (2 * (player_totals['fga'] + 0.44 * player_totals['fta']))

        # Effective field goal percentage
        player_totals['efg_pct'] = (player_totals['fg'] + 0.5 * player_totals['3p']) / player_totals['fga']

        # Assist percentage (percentage of teammate field goals assisted while on floor)
        player_totals['ast_pct'] = 100 * player_totals['ast'] / (
                ((player_totals['mp'] / (team_totals['mp'] / 5)) * team_totals['fg']) - player_totals['fg'])

        # Turnover percentage (turnovers per 100 plays)
        player_totals['tov_pct'] = 100 * player_totals['tov'] / (
                player_totals['fga'] + 0.44 * player_totals['fta'] + player_totals['tov']
        )

        # Rebound percentages
        # Total rebound percentage
        player_totals['trb_pct'] = 100 * (player_totals['trb'] * (team_totals['mp'] / 5)) / (
                player_totals['mp'] * (team_totals['trb'] + team_opp_totals['trb'])
        )

        # Offensive rebound percentage
        player_totals['orb_pct'] = 100 * (player_totals['orb'] * (team_totals['mp'] / 5)) / (
                player_totals['mp'] * (team_totals['orb'] + team_opp_totals['drb'])
        )

        # Defensive rebound percentage
        player_totals['drb_pct'] = 100 * (player_totals['drb'] * (team_totals['mp'] / 5)) / (
                player_totals['mp'] * (team_totals['drb'] + team_opp_totals['orb'])
        )

        # Steal percentage (steals per 100 opponent possessions)
        team_opp_poss = 0.5 * (
                (team_totals['fga'] + 0.4 * team_totals['fta'] - 1.07 * (
                        team_totals['orb'] / (team_totals['orb'] + team_opp_totals['drb'])
                ) * (team_totals['fga'] - team_totals['fg']) + team_totals['tov']) +
                (team_opp_totals['fga'] + 0.4 * team_opp_totals['fta'] - 1.07 * (
                        team_opp_totals['orb'] / (team_opp_totals['orb'] + team_totals['drb'])
                ) * (team_opp_totals['fga'] - team_opp_totals['fg']) + team_opp_totals['tov'])
        )

        player_totals['stl_pct'] = 100 * (player_totals['stl'] * (team_totals['mp'] / 5)) / (
                player_totals['mp'] * team_opp_poss
        )

        # Block percentage (blocks per 100 opponent 2-point attempts)
        opp_2pa = team_opp_totals['fga'] - team_opp_totals['3pa']
        player_totals['blk_pct'] = 100 * (player_totals['blk'] * (team_totals['mp'] / 5)) / (
                player_totals['mp'] * opp_2pa
        )

        # Points per possession
        player_totals['pts_per_poss'] = player_totals['pts'] / (
                player_totals['fga'] + 0.44 * player_totals['fta'] + player_totals['tov']
        )

        # Assist to turnover ratio
        player_totals['ast_to_ratio'] = player_totals['ast'] / player_totals['tov']

        # Per 36 minute stats
        player_totals['pts_per_36'] = (player_totals['pts'] / player_totals['mp']) * 36
        player_totals['ast_per_36'] = (player_totals['ast'] / player_totals['mp']) * 36
        player_totals['trb_per_36'] = (player_totals['trb'] / player_totals['mp']) * 36
        player_totals['stl_per_36'] = (player_totals['stl'] / player_totals['mp']) * 36
        player_totals['blk_per_36'] = (player_totals['blk'] / player_totals['mp']) * 36

        # Game score (rough measure of player's productivity)
        player_totals['game_score'] = (
                                              player_totals['pts'] +
                                              0.4 * player_totals['fg'] -
                                              0.7 * player_totals['fga'] -
                                              0.4 * (player_totals['fta'] - player_totals['ft']) +
                                              0.7 * player_totals['orb'] +
                                              0.3 * player_totals['drb'] +
                                              player_totals['stl'] +
                                              0.7 * player_totals['ast'] +
                                              0.7 * player_totals['blk'] -
                                              0.4 * player_totals['pf'] -
                                              player_totals['tov']
                                      ) / player_totals['g']

        # Handle infinite and NaN values
        player_totals = player_totals.replace([float('inf'), float('-inf')], float('nan'))

        # Fill NaN values with 0 for advanced metrics
        advanced_metrics = [
            'player_ortg', 'player_drtg', 'player_net_rtg', 'floor_pct',
            'usg_rate', 'ts_pct', 'efg_pct', 'ast_pct', 'tov_pct',
            'trb_pct', 'orb_pct', 'drb_pct', 'stl_pct', 'blk_pct',
            'pts_per_poss', 'ast_to_ratio', 'pts_per_36', 'ast_per_36',
            'trb_per_36', 'stl_per_36', 'blk_per_36', 'game_score', 'simple_per'
        ]

        for metric in advanced_metrics:
            if metric in player_totals.columns:
                player_totals[metric] = player_totals[metric].fillna(0)

        print(f"\nEngineered {len(advanced_metrics)} advanced player metrics")
        print(f"Final player dataset shape: {player_totals.shape}")

        return player_totals

    # skip aggregate data, causing issues with merge and features not needed for use
    def prepare_data(self, target_col='is_champion', time_based_split=True,
                     train_end_year=2020, test_start_year=2021):

        team_data = self.engineer_team_features()

        print(f"team data shape: {team_data.shape}")
        print(f"unique teams: {team_data['team'].nunique()}")  # number of unique elements in df
        print(f"Seasons in data: {sorted(team_data['season'].unique())}")

        excluded_cols = [target_col, 'team', 'season']
        feature_cols = [col for col in team_data.columns if col not in excluded_cols]

        X = team_data[feature_cols].select_dtypes(include=[float, int])
        y = team_data[target_col]
        seasons = team_data['season']

        # handle Nan vals
        X = X.replace([float('inf'), float('-inf')], float('nan')).fillna(0)

        if time_based_split:
            train_time_split = seasons <= train_end_year
            test_time_split = seasons >= test_start_year
            X_train, X_test = X[train_time_split], X[test_time_split]
            y_train, y_test = y[train_time_split], y[test_time_split]

            train_seasons = sorted(seasons[train_time_split].unique())
            test_seasons = sorted(seasons[test_time_split].unique())

            print(f"time based split: ")
            print(f"train: {train_seasons[0]}-{train_seasons[-1]} {len(train_seasons)} seasons")
            print(f"test: {test_seasons[0]}-{test_seasons[-1]} {len(test_seasons)}")
        else:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42, stratify=y)

        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.fit_transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )

        print(f"Training set: {X_train_scaled.shape}")
        print(f"Testingset: {X_test_scaled.shape}")

        return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, scaler

    def train_model(self, X_train, X_test, y_train, y_test, feature_names):

        # Handle class imbalance (1 champion vs 29 non-champions)
        if y_train.sum() == 0:
            print("Warning: no positive (champion) values found in y_train")
            scale = 1.0
        else:
            scale = (len(y_train) - y_train.sum()) / y_train.sum()

        print(f"Class imbalance ratio: {scale:.2f}\n")

        # Initialize model
        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale,
            random_state=42,
            objective='binary:logistic',
            eval_metric='logloss',
            early_stopping_rounds=20
        )

        # Evaluation sets
        eval_set = [(X_train, y_train), (X_test, y_test)]

        # Train model
        print("Training model...")
        start_time = time.time()
        model.fit(X_train, y_train, eval_set=eval_set, verbose=10)
        training_time = time.time() - start_time
        print("\n✓ Training completed!\n")

        # Predictions
        y_pred = model.predict(X_test)
        y_pred_prob = model.predict_proba(X_test)[:, 1]

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1 Score: {f1:.4f}")

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        print("\nClassification Report:")
        try:
            print(classification_report(
                y_test, y_pred,
                target_names=['Not Champion', 'Champion'],
                zero_division=0
            ))
        except ValueError:
            print("Only one class present in y_test or y_pred — skipping detailed classification report.")

        # Feature importance
        print("\n" + "=" * 60)
        print("TOP 20 MOST IMPORTANT FEATURES")
        print("=" * 60)

        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        print(feature_importance.head(20).to_string(index=False))

        # Plot feature importance
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 8))
            plot_importance(model, max_num_features=20, height=0.5)
            plt.title('Top 20 Feature Importances')
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            print("\nFeature importance plot saved as 'feature_importance.png'")
        except Exception as e:
            print(f"\nCould not plot feature importance: {e}")

        return model,{
            'accuracy': accuracy,
            'f1_score': f1,
            'feature_importance': feature_importance,
            'training_time': training_time
        }



    # predictions
    def predict_champions(self, model, scaler, feature_names, n=10):
        print("predicitng champion based on team features:")
        team_data = self.engineer_team_features()
        latest_season = team_data['season'].max()
        season_data = team_data[team_data['season'] == latest_season].copy()

        if season_data.empty:
            raise ValueError("No valid team data found for prediction.")

        # check duplicate values
        if season_data.duplicated(subset='team').any():
            season_data = season_data.drop_duplicates(subset='team', keep='first')

        print(f"found {len(season_data)} teams for {latest_season}")

        # features for prediction
        X_predict = season_data[feature_names].replace(
            [float('inf'), float('-inf')], float('nan')
        ).fillna(0)

        X_scaled = pd.DataFrame(scaler.transform(X_predict), columns=feature_names)

        # predictions
        try:
            probs = model.predict_proba(X_scaled)[:, 1]
        except Exception:
            probs = model.predict(X_scaled)

        season_data['championship_prob'] = probs

        # Rank and get top N teams
        top_teams = season_data.sort_values(by='championship_prob', ascending=False).head(n)

        print(f"\nTop {n} predicted champions for next season ({latest_season + 1}):\n")
        for i, row in enumerate(top_teams.itertuples(), start=1):
            print(f"{i}. {row.team:<25} ({row.championship_prob * 100:.2f}%)")

        print("Prediction complete.\n")
        return top_teams[['team', 'championship_prob']]


if __name__ == "__main__":
    features = Features()
    X_train, X_test, y_train, y_test, feature_names, scaler = features.prepare_data(
        target_col='is_champion',
        time_based_split=True,
        train_end_year=2020,
        test_start_year=2024
    )

    print("Training model...")
    model, metrics = features.train_model(X_train, X_test, y_train, y_test, feature_names)

    # predictions
    top_predictions = features.predict_champions(model, scaler, feature_names, n=10)
    print("finished")