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
        clean data and combine the team_stats into 1 dataframe
        """
        all_teams = []
        start = 2015
        end = 2025
        for year in range(start, end + 1):
            name = f'nba_data_{year}'
            df = pd.read_sql_query(f"SELECT * from {name}", self.conn)
            df['season'] = year
            all_teams.append(df)
            print(f"loaded {name}: {len(df)} rows")

        combined_teams = pd.concat(all_teams, ignore_index=True)
        self.conn.close()

        combined_teams['G'] = combined_teams['G'].fillna(82)

        pts = []
        opp_pts = []
        for i, row in combined_teams.iterrows():
            team = row['team']
            season = row['season']
            team_pts = None
            opp_team_pts = None

            try:
                tp_season = get_team_stats(team=team, season_end_year=season, data_format="TOTALS")
                top_season = get_opp_stats(team=team, season_end_year=season, data_format="TOTALS")
                if isinstance(tp_season, pd.Series):
                    team_pts = tp_season['PTS']
                if isinstance(top_season, pd.Series):
                    opp_team_pts = top_season['OPP_PTS']
            except Exception as e:
                print(f"Error fetching PTS for {team} in {season}: {e}")

            pts.append(team_pts)
            opp_pts.append(opp_team_pts)

        combined_teams['PTS'] = pts
        combined_teams['OPP_PTS'] = opp_pts

        covid_games = {
            "ATL": 67, "BOS": 72, "BKN": 72, "CHA": 65, "CLE": 65, "DAL": 75, "DEN": 73,
            "DET": 66, "GSW": 65, "HOU": 72, "IND": 73, "LAC": 72, "LAL": 71, "MEM": 73,
            "MIA": 73, "MIL": 73, "MIN": 64, "NOP": 72, "NYK": 66, "OKC": 72, "ORL": 73,
            "PHI": 73, "PHO": 73, "POR": 74, "SAC": 72, "SAS": 71, "TOR": 72, "UTA": 72,
            "WAS": 72
        }

        for team, games in covid_games.items():
            combined_teams.loc[(combined_teams['season'] == 2020) & (combined_teams['team'] == team), 'games'] = games

        return combined_teams

    def clean_player_data(self):
        all_players = []
        df = pd.read_sql_query("SELECT * from player_data", self.conn)
        cleaned_df = df.drop(['Awards', 'player_additional'], axis=1)
        all_players.append(cleaned_df)
        print(f"loaded {len(cleaned_df)} rows")
        combined_players = pd.concat(all_players, ignore_index=True)
        self.conn.close()

        return combined_players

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

    def engineer_player_features(self):
        """
        captures star power, depth, player efficiency ratings,
        :return:
        """
        players_df = self.clean_player_data()

        # VORP, WS, BPM, PER, TS%, DRTG, ORTG, USG

