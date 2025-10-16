import time
import pandas as pd
import sqlite3

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, plot_importance
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from basketball_reference_scraper.teams import get_team_stats, get_opp_stats


class Features:
    def __init__(self, team_data: pd.DataFrame, player_data: pd.DataFrame):
        self.team_data = team_data.copy()
        self.player_data = player_data.copy()
        self.features = None
        self.conn = sqlite3.connect("nba_data.db")

    def clean_team_data(self):
        """
        Clean data and combine the team_stats into 1 dataframe
        """
        all_teams = []
        start = 2015
        end = 2025

        # Load data from all seasons
        for year in range(start, end + 1):
            name = f'team_data_{year}'
            df = pd.read_sql_query(f"SELECT * from {name}", self.conn)
            df['season'] = year
            all_teams.append(df)
            print(f"loaded {name}: {len(df)} rows")

        combined_teams = pd.concat(all_teams, ignore_index=True)
        self.conn.close()

        # Fill missing games with 82 (standard NBA season)
        combined_teams['G'] = combined_teams['G'].fillna(82)

        # Fetch team totals and opponent totals for each team/season
        all_team_totals = []
        all_opp_totals = []

        for i, row in combined_teams.iterrows():
            team = row['team']
            season = row['season']

            try:
                tp_season = get_team_stats(team=team, season_end_year=season, data_format="TOTALS")
                top_season = get_opp_stats(team=team, season_end_year=season, data_format="TOTALS")

                if isinstance(tp_season, pd.Series):
                    tp_season['team'] = team
                    tp_season['season'] = season
                    all_team_totals.append(tp_season)

                if isinstance(top_season, pd.Series):
                    top_season['team'] = team
                    top_season['season'] = season
                    all_opp_totals.append(top_season)

            except Exception as e:
                print(f"Error fetching data for {team} in {season}: {e}")

        # Convert lists of Series to DataFrames and merge with combined_teams
        if all_team_totals:
            team_totals_df = pd.DataFrame(all_team_totals)
            # Track which columns came from team_totals_df (excluding join keys)
            team_total_cols = [col for col in team_totals_df.columns if col not in ['team', 'season']]

            combined_teams = combined_teams.merge(team_totals_df, on=['team', 'season'], how='left',
                                                  suffixes=('', '_total'))

            # Rename only the columns that came from team_totals_df
            cols_to_rename = {col: f'team_{col}' for col in team_total_cols if col in combined_teams.columns}
            combined_teams.rename(columns=cols_to_rename, inplace=True)

        if all_opp_totals:
            opp_totals_df = pd.DataFrame(all_opp_totals)
            # Add 'opp_' prefix to opponent columns (except team and season)
            opp_cols_rename = {col: f'opp_{col}' for col in opp_totals_df.columns if col not in ['team', 'season']}
            opp_totals_df.rename(columns=opp_cols_rename, inplace=True)
            combined_teams = combined_teams.merge(opp_totals_df, on=['team', 'season'], how='left')

        # Adjust for COVID-shortened 2020 season
        covid_games = {
            "ATL": 67, "BOS": 72, "BKN": 72, "CHA": 65, "CLE": 65, "DAL": 75, "DEN": 73,
            "DET": 66, "GSW": 65, "HOU": 72, "IND": 73, "LAC": 72, "LAL": 71, "MEM": 73,
            "MIA": 73, "MIL": 73, "MIN": 64, "NOP": 72, "NYK": 66, "OKC": 72, "ORL": 73,
            "PHI": 73, "PHO": 73, "POR": 74, "SAC": 72, "SAS": 71, "TOR": 72, "UTA": 72,
            "WAS": 72
        }

        for team, games in covid_games.items():
            combined_teams.loc[(combined_teams['season'] == 2020) & (combined_teams['team'] == team), 'G'] = games

        return combined_teams

    def clean_player_data(self):
        all_players = []
        df = pd.read_sql_query("SELECT * from player_data", self.conn)
        cleaned_df = df.drop('player_additional', axis=1)
        all_players.append(cleaned_df)
        print(f"loaded {len(cleaned_df)} rows")
        combined_players = pd.concat(all_players, ignore_index=True)
        self.conn.close()

        return combined_players

    def clean_advanced_data(self):
        all_players_adv = []
        df = pd.read_sql_query("SELECT * from player_advanced", self.conn)
        cleaned_df = df.drop('player_additional', axis=1)
        all_players_adv.append(cleaned_df)
        print(f"loaded {len(cleaned_df)} rows from player_advanced")
        combined_adv = pd.concat(all_players_adv, ignore_index=True)
        self.conn.close()

        return combined_adv

    def clean_player_totals_data(self):
        all_player_totals = []
        df = pd.read_sql_query("SELECT * from player_stat_totals", self.conn)
        cleaned_df = df.drop('player_additional', axis=1)
        all_player_totals.append(cleaned_df)
        print(f"loaded {len(cleaned_df)} rows from player_advanced")
        combined_totals = pd.concat(all_player_totals, ignore_index=True)
        self.conn.close()

        return combined_totals

    def engineer_team_features(self):
        """engineer features for the team section"""
        teams_df = self.clean_team_data()

        champions = {
            2015: "GSW", 2016: "CLE", 2017: "GSW", 2018: "GSW", 2019: "TOR", 2020: "LAL",
            2021: "MIL", 2022: "GSW", 2023: "DEN", 2024: "BOS", 2025: "OKC"
        }

        # add champions col
        for i, row in teams_df.iterrows():
            season = row['season']
            team = row['team']
            if champions.get(season) == team:
                teams_df.at[i, "is_champion"] = 1

        # note: margin of victory (MOV), SOS (strength of schedule), and SRS (combo of mov, sos) are already calculated

        # calc win pct, net_rtg, OER, DER
        teams_df['win_pct'] = teams_df['W'] / (teams_df['W'] + teams_df["L"])
        teams_df['net_rtg'] = teams_df['ORtg'] - teams_df['DRtg']
        teams_df['possessions'] = teams_df['FGA'] - teams_df['ORB'] + teams_df['TOV'] + (0.44 * teams_df['FTA'])
        teams_df['opp_pos'] = teams_df['opp_FGA'] - teams_df['opp_ORB'] + teams_df['opp_TOV'] + (
                0.44 * teams_df['opp_FTA'])
        teams_df['off_eff'] = 100 * (teams_df['PTS'] / teams_df['possessions'])
        teams_df['def_eff'] = 100 * (teams_df['OPP_PTS'] / teams_df['opp_pos'])

        return teams_df

    def compute_player_ortg(self, include_floor_pct=False):
        player_totals = self.clean_player_totals_data()
        team_data = self.clean_team_data()  # needed for calculations for player ORTG

        # Merge team_data with player_totals on team and season
        # This ensures team stats align with each player's team/season
        player_totals = player_totals.merge(team_data, on=['team', 'season'], how='left')

        # Player offensive rating: https://www.basketball-reference.com/about/ratings.html

        # Calculate qAST (quality of assists)
        qAST = (player_totals['mp'] / (player_totals['team_MP'] / 5)) * \
               (1.14 * ((player_totals['team_ast'] - player_totals['ast']) / player_totals['team_fg'])) + \
               ((player_totals['team_ast'] / player_totals['team_mp'] * player_totals['mp'] * 5 - player_totals[
                   'ast']) /
                (player_totals['team_fg'] / player_totals['team_mp'] * player_totals['mp'] * 5 - player_totals['fg'])) * \
               (1 - (player_totals['mp'] / player_totals['team_mp'] / 5))

        # Field goal part of scoring possessions
        fg_part = (player_totals['fg']) * (1 - 0.5 * (
                (player_totals['pts'] - player_totals['ft']) / (2 * player_totals['fga'])) * qAST)

        # Assist part of scoring possessions
        ast_part = 0.5 * (((player_totals['team_pts'] - player_totals['team_ft']) - (
                player_totals['pts'] - player_totals['ft'])) /
                          (2 * (player_totals['team_fga'] - player_totals['fga']))) * player_totals['ast']

        # Free throw part of scoring possessions
        ft_part = (1 - (1 - (player_totals['ft'] / player_totals['fta'])) ** 2) * 0.4 * player_totals['fta']

        # Team scoring possessions
        team_scoring_poss = player_totals['team_fg'] + (
                1 - (1 - (player_totals['team_ft'] / player_totals['team_fta'])) ** 2) * player_totals[
                                'team_fta'] * 0.4

        # Team offensive rebound percentage
        team_orb_pct = player_totals['team_orb'] / (
                player_totals['team_orb'] + player_totals['opp_TRB'] - player_totals['opp_ORB'])

        # Team play percentage
        team_play_pct = team_scoring_poss / (
                player_totals['team_fga'] + player_totals['team_fta'] * 0.4 + player_totals['team_tov'])

        # Team offensive rebound weight
        team_orb_weight = ((1 - team_orb_pct) * team_play_pct) / (
                (1 - team_orb_pct) * team_play_pct + team_orb_pct * (1 - team_play_pct))

        # Offensive rebound part of scoring possessions
        orb_part = player_totals['orb'] * team_orb_weight * team_play_pct

        # Scoring possessions
        scoring_pos = (fg_part + ast_part + ft_part) * (
                1 - (player_totals['team_orb'] / team_scoring_poss) * team_orb_weight * team_play_pct) + orb_part

        # Calculate missed fg and missed ft possessions
        missed_fg_poss = (player_totals['fga'] - player_totals['fg']) * (1 - 1.07 * team_orb_pct)
        missed_ft_poss = ((1 - (player_totals['ft'] / player_totals['fta'])) ** 2) * 0.4 * player_totals['fta']

        # Total possessions
        total_poss = scoring_pos + missed_fg_poss + missed_ft_poss + player_totals['tov']

        # Calculate elements for individual points produced by a player
        pprod_fg_part = 2 * (player_totals['fg'] + 0.5 * player_totals['three_p']) * \
                        (1 - 0.5 * ((player_totals['pts'] - player_totals['ft']) / (2 * player_totals['fga'])) * qAST)

        pprod_ast_part = 2 * (
                ((team_data['team_fg'] - player_totals['fg']) + 0.5 * (team_data['team_3P'] - player_totals['three_p']))
                / (team_data['team_fg'] - player_totals['fg'])
        ) * 0.5 * (
                                 ((team_data['team_pts'] - team_data['team_ft']) - (
                                         player_totals['pts'] - player_totals['ft']))
                                 / (2 * (team_data['team_fga'] - player_totals['fga']))
                         ) * player_totals['ast']

        pprod_orb_part = (
                player_totals['orb']
                * team_orb_weight
                * team_play_pct
                * (
                        team_data['team_pts']
                        / (
                                team_data['team_fg']
                                + (1 - (1 - (team_data['team_ft'] / team_data['team_fta'])) ** 2)
                                * 0.4
                                * team_data['team_fta']
                        )
                )
        )

        # points produced
        pprod = (pprod_fg_part + pprod_ast_part + player_totals['ft']) * (
                1 - (team_data['orb'] / team_scoring_poss) * team_orb_weight * team_play_pct) + pprod_orb_part

        # finally, player ortg
        player_ortg = 100 * (pprod / total_poss)

        # optional floor pos calculation
        floor_pct = scoring_pos / total_poss

        if include_floor_pct:
            return player_ortg, floor_pct
        else:
            return player_ortg

        # note on ortg: must be measured correctly by usage rate. if player usage rate is high, harder to maintain ortg.

    # def compute_player_defrtg(self):
    #     players_df = self.clean_player_data()
    #     player_advanced = self.clean_advanced_data()
    #     player_totals = self.clean_player_totals_data()
    #     team_data = self.clean_team_data()  # needed for calculations for player ORTG
    #
    #     # Merge team_data with player_totals on team and season
    #     # This ensures team stats align with each player's team/season
    #     player_totals = player_totals.merge(team_data, on=['team', 'season'], how='left')
    #
    #     dfg_pct = team_data['opp_fg'] /team_data['opp_fga']
    #     dor_pct = team_data['opp_orb'] / (team_data['opp_orb']+team_data['team_drb'])
    #     # forced miss weight
    #     FMwt = (dfg_pct * (1-dor_pct)) / (dfg_pct*(1-dor_pct) + (1-dfg_pct)* dor_pct)
    #
    #     # calculate stops
    #     stops1 = player_totals['stl'] + player_totals['blk'] * FMwt * (1-1.07 * dor_pct) + player_totals['drb'] * (1- FMwt)
    #
    #     stops2 = (((team_data['opp_fga']-team_data['opp_fg']- team_data['team_blk'])/team_data['team_MP']) * FMwt \
    #              * (1-1.07*dor_pct) + ((team_data['opp_tov']-team_data['team_stl']) / team_data['team_MP'])) * player_totals['mp'] \
    #              + (player_totals['pf']/team_data['team_pf']) * 0.4 * team_data['opp_fta'] * (1-(team_data['opp_ft']/team_data['opp_fta']))**2
    #
    #     stops = stops1 + stops2
    #     # calculate stop pct
    #     stop_pct = (stops*team_data['opp_mp']) / () # need to get team possesions.


    def engineer_player_features(self):
        """
        Engineer player offensive rating features
        :return:
        """
        players_df = self.clean_player_data()
        player_advanced = self.clean_advanced_data()
        player_totals = self.clean_player_totals_data()
        team_data = self.clean_team_data()  # needed for calculations for player ORTG

        # Merge team_data with player_totals on team and season
        # This ensures team stats align with each player's team/season
        player_totals = player_totals.merge(team_data, on=['team', 'season'], how='left')


    







if __name__ == "__main__":
    # Initialize with empty dataframes (not used for this test)
    features = Features(team_data=pd.DataFrame(), player_data=pd.DataFrame())

    # Engineer team features
    print("Loading and engineering team features...")
    teams_df = features.engineer_team_features()

    # Print the head and column info
    print("\n" + "=" * 80)
    print("TEAMS DATAFRAME HEAD:")
    print("=" * 80)
    print(teams_df.head())

    print("\n" + "=" * 80)
    print("COLUMNS PRESENT:")
    print("=" * 80)
    print(teams_df.columns.tolist())

    print("\n" + "=" * 80)
    print("DATAFRAME INFO:")
    print("=" * 80)
    print(teams_df.info())
