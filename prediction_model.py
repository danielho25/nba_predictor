import time
import pandas as pd
import sqlite3

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, plot_importance
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from scrape_data import (
    clean_team_pg_data,
    clean_team_total_data,
    clean_team_adv_data,
    clean_team_opp_totals,
    clean_player_data,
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

    def aggregate_data(self, players_df):
        """
        measures individual statistics in a way to show affect on a team performance (how valuable a player is to a team)
        :param players_df: dataframe of all players and stats
        :return: aggregated player stats dataframe
        """

        # define the aggregation metrics of player data
        agg_dict = {
            # Offensive metrics
            'player_ortg': ['mean', 'std'],
            'pts': ['mean', 'std'],
            'ts_pct': ['mean', 'std'],
            'efg_pct': ['mean', 'std'],
            'usg_rate': ['mean', 'std'],
            'floor_pct': ['mean', 'std'],

            # Playmaking
            'ast': ['mean', 'std'],
            'ast_pct': ['mean', 'std'],
            'ast_to_ratio': ['mean', 'std'],

            # Rebounding
            'trb': ['mean', 'std'],
            'trb_pct': ['mean', 'std'],
            'orb_pct': ['mean', 'std'],
            'drb_pct': ['mean', 'std'],

            # Defense
            'player_drtg': ['mean', 'std'],
            'stl': ['mean', 'std'],
            'blk': ['mean', 'std'],
            'stl_pct': ['mean', 'std'],
            'blk_pct': ['mean', 'std'],

            # Efficiency
            'player_net_rtg': ['mean', 'std'],
            'pts_per_poss': ['mean'],
            'game_score': ['mean', 'std'],

            # Per 36 stats
            'pts_per_36': ['mean', 'std'],
            'ast_per_36': ['mean', 'std'],
            'trb_per_36': ['mean', 'std'],

            # Negative stats
            'tov': ['mean'],
            'tov_pct': ['mean'],
            'pf': ['mean'],

            # Minutes and games
            'mp': ['sum', 'mean', 'std'],
            'g': ['sum', 'mean'],
        }

        if players_df is None:
            players_df = self.engineer_player_features()

        agg_dict_filtered = {k: v for k, v in agg_dict.items() if k in players_df.columns}

        player_agg = players_df.groupby(['team', 'season']).agg(agg_dict_filtered)
        player_agg.columns = ['_'.join(col).strip() for col in player_agg.columns]
        player_agg = player_agg.reset_index()

        rename_cols = {col: f'player_{col}' for col in player_agg.columns if col not in ['team', 'season']}
        player_agg.rename(columns=rename_cols, inplace=True)

        # Depth metric
        if 'player_mp_sum' in player_agg.columns and 'player_mp_mean' in player_agg.columns:
            player_agg['player_rotation_depth'] = player_agg['player_mp_sum'] / player_agg['player_mp_mean']

        # Distribution metric
        if 'player_pts_std' in player_agg.columns:
            player_agg['player_scoring_balance'] = 1 / (1 + player_agg['player_pts_std'])

        print(f"Aggregated player stats: {player_agg.shape}")

        return player_agg

    def prepare_data(self, target_col='is_champion', test_size=0.2, random_seed=42, time_based_split=True,
                     train_end_year=2020, test_start_year=2021):
        """
        Prepare data for model training
        Combines team and player features, handles missing values, scales features
        """
        print('training model...')

        tdf = self.engineer_team_features()
        pdf = self.engineer_player_features()
        agg_df = self.aggregate_data(pdf)

        # Merge team and player data
        all_data = tdf.merge(agg_df, on=['team', 'season'], how='left')
        print(f"Merged df shape: {all_data.shape}")


        # Define columns to exclude from features
        exclude_cols = [target_col, 'team', 'season']
        feature_col = [col for col in all_data.columns if col not in exclude_cols]
        X = all_data[feature_col].select_dtypes(include=[float, int])
        y = all_data[target_col]
        # split data on time based values
        seasons = all_data['season']

        # Handle infinite and NaN values
        X = X.replace([float('inf'), float('-inf')], float('nan')).fillna(0)

        available_seasons = sorted(seasons.unique())
        latest_season = max(available_seasons)
        if train_end_year is None:
            train_end_year = latest_season - 1
        if test_start_year is None:
            test_start_year = latest_season

        print(f"\nAvailable seasons: {available_seasons}")
        print(f"Training seasons ≤ {train_end_year}")
        print(f"Testing season(s) ≥ {test_start_year}")

        # use last 5 seasons to split test and train data
        if time_based_split:
            train_mask = seasons <= train_end_year
            test_mask = seasons >= test_start_year

            X_train = X[train_mask]
            X_test = X[test_mask]
            y_train = y[train_mask]
            y_test = y[test_mask]

            train_seasons = sorted(seasons[train_mask].unique())
            test_seasons = sorted(seasons[test_mask].unique())

            print(f"\nTime-based split:")
            print(f"Train years: {train_seasons[0]}-{train_seasons[-1]} ({len(train_seasons)} seasons)")
            print(f"Test years: {test_seasons[0]}-{test_seasons[-1]} ({len(test_seasons)} seasons)")
            print(f"Train samples: {len(X_train)}")
            print(f"Test samples: {len(X_test)}")
        else:
            print("using stratefied split")
            # Stratified split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_seed, stratify=y
            )

        print("\nScaling features...")
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )

        print(f"\nTraining set: {X_train_scaled.shape}")
        print(f"Test set: {X_test_scaled.shape}")
        print(f"Class distribution - Train: {y_train.value_counts().to_dict()}")
        print(f"Class distribution - Test: {y_test.value_counts().to_dict()}\n")
        print(f"Feature count: {len(feature_col)}\n")

        return X_train_scaled, X_test_scaled, y_train, y_test, feature_col, scaler

    def train_model(self, X_train, X_test, y_train, y_test, feature_names):
        """
        Train and evaluate XGBoost model for championship prediction

        Args:
            X_train, X_test: Training and test feature matrices
            y_train, y_test: Training and test labels
            feature_names: List of feature names

        Returns:
            Tuple of (trained_model, metrics_dict)
        """
        print("=" * 60)
        print("MODEL TRAINING")
        print("=" * 60 + "\n")

        # Handle class imbalance
        if y_train.sum() == 0:
            print(f"warning: no positive values found")
            scale = 1.0
        else:
            scale = (len(y_train) - y_train.sum()) / y_train.sum()

        print(f"Class imbalance ratio: {scale: .2f}\n")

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

        # Set evaluation data
        eval_set = [(X_train, y_train), (X_test, y_test)]

        # Train model
        print("Training model...")
        start_time = time.time()
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=10
        )
        training_time = time.time() - start_time
        print("\n✓ Training completed!\n")

        # Predictions
        y_pred = model.predict(X_test)
        y_pred_prob = model.predict_proba(X_test)[:, 1]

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
            print("Only one class present - skipping detailed classification report")

        # Feature importance
        print("\n" + "=" * 60)
        print("TOP 20 MOST IMPORTANT FEATURES")
        print("=" * 60)

        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        print(feature_importance.head(20).to_string(index=False))

        return model, {
            'accuracy': accuracy,
            'f1_score': f1,
            'feature_importance': feature_importance,
            'training_time': training_time
        }

    def predict_outcomes(self, model, scaler, feature_names, season=2025, n=10,
                         use_partial_season_data=False):
        print("predicting top 10 possible champions:")

        print(f"Step 1: Engineering features for {season} season...")
        tdf = self.engineer_team_features()
        pdf = self.engineer_player_features()
        agg_df = self.aggregate_data(pdf)

        # Merge team and player data
        all_data = tdf.merge(agg_df, on=['team', 'season'], how='left')

        # Filter for the target season
        season_data = all_data[all_data['season'] == season].copy()

        if season_data.empty:
            print(f"no data available for season {season}")
            return

        print(f"num rows for {season}: {season_data.shape[0]}")

        team_names = season_data['team'].values
        excluded_cols = ['is_champion', 'team', 'season']
        available_features = [col for col in season_data.columns if col not in excluded_cols]

        missing_features = set(feature_names) - set(available_features)
        if missing_features:
            print(f"missing features: {missing_features}")
            # set missing to 0
            for f in missing_features:
                season_data[f] = 0

        X_predict = season_data[feature_names].copy()

        X_predict = X_predict.replace([float('inf'), float('-inf')], float('nan'))
        X_predict = X_predict.fillna(0)

        print(f"prepared {len(feature_names)} features for prediction")

        # scale predictions
        Xp_scaled = scaler.transform(X_predict)
        Xp_scaled = pd.DataFrame(Xp_scaled, columns=feature_names)

        # make a prediction
        prob = model.predict_proba(Xp_scaled)[:, 1]
        prediction = model.predict(Xp_scaled)
        results = pd.DataFrame({
            'Rank': range(1, len(team_names) + 1),
            'Team': team_names,
            'Championship_Probability': prob,
            'pc': prediction
        })

        results = results.sort_values('Championship_Probability', ascending=False)
        results['Rank'] = range(1, len(results) + 1)
        results['prob'] = (results['Championship_Probability'] * 100).round(2)

        # display results
        print(f"top {n} contenders for {season} season: ")
        top_teams = results.head(n)
        for i, row in top_teams.iterrows():
            champ = '[pc]' if row['pc'] == 1 else ''
            print(f"{row['Rank']:2d}. {row['Team']:30s} {row['prob']:6.2f}% {champ}")

        print(f"\nPrediction Summary:")
        print(f"  Total teams analyzed: {len(results)}")
        print(f"  Teams with >10% chance: {len(results[results['prob'] > 10])}")
        print(f"  Teams with >5% chance: {len(results[results['prob'] > 5])}")
        print(f"  Highest probability: {results['prob'].max():.2f}%")
        print(f"  Lowest probability: {results['prob'].min():.2f}%")
        print(f"  Mean probability: {results['prob'].mean():.2f}%")

        # Show probability distribution
        print(f"\nProbability Distribution:")
        print(f"  >20%: {len(results[results['prob'] > 20])} teams")
        print(f"  10-20%: {len(results[(results['prob'] >= 10) & (results['prob'] <= 20)])} teams")
        print(f"  5-10%: {len(results[(results['prob'] >= 5) & (results['prob'] < 10)])} teams")
        print(f"  <5%: {len(results[results['prob'] < 5])} teams")

        return results


if __name__ == "__main__":
    print("NBA CHAMPIONSHIP PREDICTION MODEL")

    # Initialize Features class
    features = Features()

    # Prepare data for XGBoost
    X_train, X_test, y_train, y_test, feature_names, scaler = features.prepare_data(
        target_col='is_champion',
        test_size=0.2,
        random_seed=42,
        time_based_split=True,
        train_end_year=2020,  # Train on 2015-2020
        test_start_year=2021
    )

    # Train model
    model, metrics = features.train_model(
        X_train, X_test, y_train, y_test, feature_names
    )

    # Display results
    print("FINAL RESULTS")
    print(f"\nAccuracy: {metrics['accuracy']: .4f}")
    print(f"F1 Score: {metrics['f1_score']: .4f}")
    print(f"Training Time: {metrics['training_time']: .2f} seconds")

    print("\n5 most important features for prediction:")
    print(metrics['feature_importance'].head(5).to_string(index=False))

    print("current season champ predictions:")
    predictions_2026 = features.predict_outcomes(
        model=model,
        scaler=scaler,
        feature_names=feature_names,
        season=2024,  # Current season
        n=10,
        use_partial_season_data=False
    )

    if predictions_2026 is not None:
        print("these predictions are made on 2024-2025 season data and should not be taken seriously")
        print("any bets or other monetary transactions made on this data will not be allowed")