import time
import pandas as pd
import sqlite3

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, plot_importance
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


class Features:
    def __init__(self, team_data: pd.DataFrame = None, player_data: pd.DataFrame = None):
        self.team_data = team_data.copy()
        self.player_data = player_data.copy()
        if isinstance(player_data, pd.DataFrame):
            self.features = None

    def ensure_numeric(self, df=pd.DataFrame):
        """
        helper method to convert all data cols to numeric type
        :param df: dataframe of values
        :return: cleaned df of all numeric
        """
        df = df.apply(pd.to_numeric, errors='ignore')
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def clean_team_pg_data(self):
        team_pg_data = []
        with sqlite3.connect('nba_data.db') as self.conn:
            df = pd.read_sql_query("SELECT * from all_team_pg_data", self.conn)
            df.columns = df.columns.str.lower()
            team_pg_data.append(df)
            print(f"loaded {len(df)} rows")

        combined_team_pg_data = pd.concat(team_pg_data, ignore_index=True)
        return self.ensure_numeric(combined_team_pg_data)

    def clean_team_total_data(self):
        team_total_data = []
        with sqlite3.connect('nba_data.db') as self.conn:
            df = pd.read_sql_query("SELECT * FROM all_team_pg_data", self.conn)
            wl = pd.read_sql_query("SELECT w, l, [w/l%], team FROM all_standings", self.conn)
            df = pd.merge(df, wl, on='team', how='left')
            df['g'] = df['w'] + df['l']

            # add champions column
            champions = {
                2015: "GSW", 2016: "CLE", 2017: "GSW", 2018: "GSW", 2019: "TOR", 2020: "LAL",
                2021: "MIL", 2022: "GSW", 2023: "DEN", 2024: "BOS", 2025: "OKC"
            }

            df.columns = df.columns.str.lower()

            if 'season' not in df.columns:
                raise ValueError("Expected a 'season' column in all_team_pg_data")

            df['champion_team'] = df['season'].map(champions)
            df['champion'] = (df['team'] == df['champion_team']).astype(int)

            team_total_data.append(df)
            print(f"loaded {len(df)} rows")

        combined_team_total_data = pd.concat(team_total_data, ignore_index=True)
        return self.ensure_numeric(combined_team_total_data)

    def clean_team_adv_data(self):
        team_adv_data = []
        with sqlite3.connect('nba_data.db') as self.conn:
            df = pd.read_sql_query("SELECT * from all_team_adv_data", self.conn)
            df.columns = df.columns.str.lower()
            team_adv_data.append(df)
            print(f"loaded {len(df)} rows")

        combined_team_adv_data = pd.concat(team_adv_data, ignore_index=True)
        return self.ensure_numeric(combined_team_adv_data)

    def clean_team_opp_totals(self):
        all_team_opp_totals = []
        with sqlite3.connect("nba_data.db") as self.conn:
            df = pd.read_sql_query("SELECT * from all_opp_team_totals", self.conn)
            df.columns = df.columns.str.lower()
            all_team_opp_totals.append(df)
            print(f"loaded {len(df)} rows from all_opp_team_totals")

        combined_opp_totals = pd.concat(all_team_opp_totals, ignore_index=True)
        return self.ensure_numeric(combined_opp_totals)

    def clean_player_data(self):
        all_players = []
        with sqlite3.connect("nba_data.db") as self.conn:
            df = pd.read_sql_query("SELECT * from player_data", self.conn)
            df.columns = df.columns.str.lower()
            # cleaned_df = df.drop('player_additional', axis=1)
            all_players.append(df)
            print(f"loaded {len(df)} rows")

        combined_players = pd.concat(all_players, ignore_index=True)
        return self.ensure_numeric(combined_players)

    def clean_advanced_data(self):
        all_players_adv = []
        with sqlite3.connect("nba_data.db") as self.conn:
            df = pd.read_sql_query("SELECT * from player_advanced", self.conn)
            df.columns = df.columns.str.lower()
            # cleaned_df = df.drop('player_additional', axis=1)
            all_players_adv.append(df)
            print(f"loaded {len(df)} rows from player_advanced")

        combined_adv = pd.concat(all_players_adv, ignore_index=True)
        return self.ensure_numeric(combined_adv)

    def clean_player_totals_data(self):
        all_player_totals = []
        with sqlite3.connect("nba_data.db") as self.conn:
            df = pd.read_sql_query("SELECT * from player_stat_totals", self.conn)
            df.columns = df.columns.str.lower()
            # cleaned_df = df.drop('player_additional', axis=1)

            # add seasons

            all_player_totals.append(df)
            print(f"loaded {len(df)} rows from player_advanced")

        combined_totals = pd.concat(all_player_totals, ignore_index=True)
        self.conn.close()

        return self.ensure_numeric(combined_totals)

    def engineer_team_features(self):
        """engineer features for the team section"""
        team_totals = self.clean_team_total_data()
        opp_teams_df = self.clean_team_opp_totals()
        team_adv_data = self.clean_team_adv_data()

        team_train_data = pd.DataFrame()

        # set team col and season
        team_train_data['team'] = team_totals['team']
        team_train_data['season'] = team_totals['season']

        # set champion col
        team_train_data['is_champion'] = team_totals['champion_team']


        # note: margin of victory (MOV), SOS (strength of schedule), and SRS (combo of mov, sos) are already calculated

        # calc net_rtg, OER, DER
        team_train_data['net_rtg'] = team_adv_data['ortg'] - team_adv_data['drtg']
        team_train_data['possessions'] = team_totals['fga'] - team_totals['orb'] + team_totals['tov'] + (0.44 * team_totals['fta'])
        team_train_data['opp_pos'] = opp_teams_df['fga'] - opp_teams_df['orb'] + opp_teams_df['tov'] + (
                0.44 * opp_teams_df['fta'])
        team_train_data['off_eff'] = 100 * (team_totals['pts'] / team_train_data['possessions'])
        team_train_data['def_eff'] = 100 * (opp_teams_df['pts'] / team_train_data['opp_pos'])

        # get other team features
        team_train_data['mov'] = team_adv_data['mov']
        team_train_data['sos'] = team_adv_data['sos']
        team_train_data['srs'] = team_adv_data['srs']
        team_train_data['ortg'] = team_adv_data['ortg']
        team_train_data['drtg'] = team_adv_data['drtg']
        team_train_data['nrtg'] = team_adv_data['nrtg']
        team_train_data['pace'] = team_adv_data['pace']
        team_train_data['ts%'] = team_adv_data['ts%']
        team_train_data['efg%'] = team_adv_data['efg%']
        team_train_data['tov%'] = team_adv_data['tov%']

        return self.ensure_numeric(team_train_data)

    def compute_player_ortg(self, include_floor_pct=False):
        player_totals = self.clean_player_totals_data()
        team_totals = self.clean_team_total_data()  # needed for calculations for player ORTG
        team_opp_totals = self.clean_team_opp_totals()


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
        player_totals = self.clean_player_totals_data()
        team_totals = self.clean_team_total_data()  # needed for calculations for player ORTG
        team_opp_totals = self.clean_team_opp_totals()
        team_adv = self.clean_team_adv_data()


        dfg_pct = team_opp_totals['fg'] / team_opp_totals['fga']
        dor_pct = team_opp_totals['orb'] / (team_opp_totals['orb'] + team_opp_totals['drb'])
        # forced miss weight
        FMwt = (dfg_pct * (1 - dor_pct)) / (dfg_pct * (1 - dor_pct) + (1 - dfg_pct) * dor_pct)

        # calculate stops
        stops1 = player_totals['stl'] + player_totals['blk'] * FMwt * (1 - 1.07 * dor_pct) + player_totals['drb'] * (
                1 - FMwt)

        stops2 = (((team_opp_totals['fga'] - team_opp_totals['fg'] - team_opp_totals['blk']) / team_opp_totals['mp']) * FMwt
                  * (1 - 1.07 * dor_pct) + ((team_opp_totals['tov'] - team_opp_totals['stl']) / team_opp_totals['mp'])) * \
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
        player_advanced = self.clean_advanced_data()
        player_totals = self.clean_player_totals_data()
        team_totals = self.clean_team_total_data()
        team_opp_totals = self.clean_team_opp_totals()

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
            'player_ortg': ['mean', 'max', 'std'],
            'pts': ['sum', 'mean', 'max'],
            'fg': ['sum', 'mean'],
            'fga': ['sum', 'mean'],
            'three_p': ['sum', 'mean', 'max'],
            'three_pa': ['sum', 'mean'],
            'ft': ['sum', 'mean'],
            'fta': ['sum', 'mean'],
            'ts_pct': ['mean', 'max'],
            'efg_pct': ['mean', 'max'],
            'usg_rate': ['mean', 'max'],
            'floor_pct': ['mean', 'max'],

            # Playmaking
            'ast': ['sum', 'mean', 'max'],
            'ast_pct': ['mean', 'max'],
            'ast_to_ratio': ['mean', 'max'],

            # Rebounding
            'trb': ['sum', 'mean', 'max'],
            'orb': ['sum', 'mean'],
            'drb': ['sum', 'mean'],
            'trb_pct': ['mean', 'max'],
            'orb_pct': ['mean', 'max'],
            'drb_pct': ['mean', 'max'],

            # Defense
            'player_drtg': ['mean', 'min', 'std'],
            'stl': ['sum', 'mean', 'max'],
            'blk': ['sum', 'mean', 'max'],
            'stl_pct': ['mean', 'max'],
            'blk_pct': ['mean', 'max'],

            # Efficiency
            'player_net_rtg': ['mean', 'max', 'std'],
            'pts_per_poss': ['mean', 'max'],
            'game_score': ['mean', 'max', 'sum'],
            'simple_per': ['mean', 'max'],

            # Per 36 stats
            'pts_per_36': ['mean', 'max'],
            'ast_per_36': ['mean', 'max'],
            'trb_per_36': ['mean', 'max'],

            # Negative stats
            'tov': ['sum', 'mean'],
            'tov_pct': ['mean', 'min'],
            'pf': ['sum', 'mean'],

            # Minutes and games
            'mp': ['sum', 'mean', 'max'],
            'g': ['sum', 'mean'],
        }

        if players_df is None:
            players_df = self.engineer_player_features()

        # Only aggregate columns that exist in the dataframe
        agg_dict_filtered = {k: v for k, v in agg_dict.items() if k in players_df.columns}

        # Group by team and season
        player_agg = players_df.groupby(['team', 'season']).agg(agg_dict_filtered)

        # Flatten multi-level columns
        player_agg.columns = ['_'.join(col).strip() for col in player_agg.columns]

        # Reset index to make team and season regular columns
        player_agg = player_agg.reset_index()

        # Add prefix to distinguish player aggregate features
        rename_cols = {col: f'player_{col}' for col in player_agg.columns if col not in ['team', 'season']}
        player_agg.rename(columns=rename_cols, inplace=True)

        # Calculate additional aggregate metrics
        # Top player contribution (percentage of team points from top scorer)
        if 'player_pts_max' in player_agg.columns and 'player_pts_sum' in player_agg.columns:
            player_agg['player_top_scorer_contribution'] = player_agg['player_pts_max'] / player_agg['player_pts_sum']

        # Depth metric (number of players with significant minutes)
        if 'player_mp_sum' in player_agg.columns and 'player_mp_mean' in player_agg.columns:
            player_agg['player_rotation_depth'] = player_agg['player_mp_sum'] / player_agg['player_mp_mean']

        print(f"Aggregated player stats: {player_agg.shape}")

        return player_agg

    def prepare_data(self, target_col='is_champion', test_size=0.2, random_seed=42):
        """
        prepare data for model training
        :param target_col: the target variable (championship)
        :param test_size: portion of data for testing (default)
        :param random_seed: random seed for testing model
        :return: data for the model to use in train test split
        """
        tdf = self.engineer_team_features()
        pdf = self.engineer_player_features()
        agg_df = self.aggregate_data(pdf)


        # merge
        all_data = tdf.merge(agg_df, on=['team', 'season'], how='left')
        all_data[target_col] = all_data[target_col].fillna(0)

        exclude_cols = [
            target_col, 'team', 'season', 'TEAM', 'W', 'L']

        feature_col = [col for col in all_data.columns if col not in exclude_cols]

        X = all_data[feature_col].select_dtypes(include=[float, int])
        y = all_data[target_col]

        # Handle infinite and NaN values
        X = X.replace([float('inf'), float('-inf')], float('nan'))
        X = X.fillna(0)

        # Split data
        print(f"\nSplitting data: {len(X)} samples, {len(feature_col)} features")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed, stratify=y
        )

        # Scale features
        print("Scaling features...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        feature_names = X_train.columns.tolist()

        # Convert back to DataFrames to preserve feature names
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

        print(f"\nTraining set: {X_train_scaled.shape}")
        print(f"Test set: {X_test_scaled.shape}")
        print(f"Class distribution - Train: {y_train.value_counts().to_dict()}")
        print(f"Class distribution - Test: {y_test.value_counts().to_dict()}")

        return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names

    def train_model(self, X_train, X_test, y_train, y_test, feature_names):
        """
        train and evaluate xgboost performance
        :param X_train: array of features
        :param X_test: array of features
        :param y_train: training and test labels
        :param y_test: training and test labels
        :param feature_names: name of features list
        :return: trained xgboost trees model
        """

        print("Model Training Started...")

        # handle class imbalance (1 championship col to 29 other non champs)
        scale = (len(y_train) - y_train.sum()) / y_train.sum()
        print(f"\nClass imbalance ratio: {scale:.2f}")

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

        # set training data
        eval_set = [(X_train, y_train), (X_test, y_test)]

        # model training:
        print(f"model training started...")
        start_time = time.time()
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=10
        )
        training_time = time.time()
        print("Training Completed!")

        # predicitons:
        y_pred = model.predict(X_test)
        y_pred_prob = model.predict_proba(X_test)[:, 1]

        confidence_rate = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"\nAccuracy: {confidence_rate:.4f}")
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
            print("⚠️ Only one class present in y_test or y_pred — skipping detailed classification report.")

        # Feature importance
        print("\n" + "=" * 80)
        print("TOP 20 MOST IMPORTANT FEATURES")
        print("=" * 80)

        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        print(feature_importance.head(20))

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

        return model, {
            'accuracy': confidence_rate,
            'f1_score': f1,
            'feature_importance': feature_importance,
            'training_time': training_time
        }


if __name__ == "__main__":
    # Initialize with empty dataframes (not used for this test)
    features = Features(team_data=pd.DataFrame(), player_data=pd.DataFrame())

    # Engineer team features
    print("Loading and engineering team features...")
    teams_df = features.engineer_team_features()

    features = Features(team_data=pd.DataFrame(), player_data=pd.DataFrame())

    # Prepare data for XGBoost
    print("Preparing data for XGBoost...")
    X_train, X_test, y_train, y_test, feature_names, scaler = features.prepare_data(
        target_col='is_champion',
        test_size=0.2,
        random_seed=42
    )

    # Train model
    model, metrics = features.train_model(
        X_train, X_test, y_train, y_test, feature_names
    )

    # results
    print("Model Predictions:")
    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"Training Time: {metrics['training_time']:.2f} seconds")

    print("TOP 10 MOST IMPORTANT FEATURES")
    print(metrics['feature_importance'].head(10).to_string(index=False))

