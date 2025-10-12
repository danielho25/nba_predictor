import pandas as pd
import numpy as np
import sqlite3
from dotenv import load_dotenv
import os
from basketball_reference_scraper.teams import (
    get_roster,
    get_team_stats,
    get_opp_stats,
    get_roster_stats,
    get_team_misc,
    get_team_ratings
)
from basketball_reference_scraper.players import (
    get_stats,
    get_game_logs,
    get_player_headshot
)
from basketball_reference_scraper.shot_charts import get_shot_chart
from basketball_reference_scraper.injury_report import get_injury_report

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, plot_importance
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

load_dotenv()


class Database:
    def __init__(self):
        self.conn = sqlite3.connect('nba_db.db')
        self.teams_data_schema = """
        CREATE TABLE IF NOT EXISTS team_stats (
    team_id TEXT,
    team_name TEXT,
    season TEXT,
    games INT,
    minutes REAL,
    fg REAL,
    fga REAL,
    fg_pct REAL,
    three_p REAL,
    three_pa REAL,
    three_pct REAL,
    two_p REAL,
    two_pa REAL,
    two_pct REAL,
    efg_pct REAL,
    ft REAL,
    fta REAL,
    ft_pct REAL,
    orb REAL,
    drb REAL,
    trb REAL,
    ast REAL,
    stl REAL,
    blk REAL,
    tov REAL,
    pf REAL,
    pts REAL,
    wins INT,
    losses INT,
    win_pct REAL,
    points REAL,
    field_goals_made REAL,
    field_goal_attempts REAL,
    three_pointers_made REAL,
    three_point_attempts REAL,
    three_pt_pct REAL,
    two_pointers_made REAL,
    two_point_attempts REAL,
    two_pt_pct REAL,
    free_throws_made REAL,
    free_throw_attempts REAL,
    ft_pct REAL,
    oreb REAL,
    dreb REAL,
    total_reb REAL,
    assists REAL,
    steals REAL,
    blocks REAL,
    turnovers REAL,
    offensive_rating REAL,
    defensive_rating REAL,
    net_rating REAL,
    pace REAL,
    tov_pct REAL,
    orb_pct REAL,
    ft_rate REAL,
    three_pt_rate REAL,
    opp_ppg REAL,
    opp_fg_pct REAL,
    opp_3p_pct REAL,
    opp_oreb REAL,
    opp_dreb REAL,
    margin_of_victory REAL,
    offensive_reb REAL,
    possessions REAL,
    drb_pct REAL,
    is_playoffs BOOLEAN DEFAULT 0,
    UNIQUE(team_id, season, is_playoffs)
);

        """
        self.player_stats_schema = """
            CREATE TABLE IF NOT EXISTS player_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    player_name TEXT NOT NULL,
    team TEXT NOT NULL,
    season TEXT NOT NULL,
    age INTEGER,
    pos TEXT,
    g INTEGER,
    gs INTEGER,
    mp REAL,
    fg REAL,
    fga REAL,
    fg_pct REAL,
    three_p REAL,
    three_pa REAL,
    three_pct REAL,
    two_p REAL,
    two_pa REAL,
    two_pct REAL,
    efg_pct REAL,
    ft REAL,
    fta REAL,
    ft_pct REAL,
    orb REAL,
    drb REAL,
    trb REAL,
    ast REAL,
    stl REAL,
    blk REAL,
    tov REAL,
    pf REAL,
    pts REAL,
    position TEXT,
    height TEXT,
    weight INTEGER,
    birth_date DATE,
    experience INTEGER,
    college TEXT,
    games INTEGER,
    games_started INTEGER,
    minutes_played REAL,
    field_goals REAL,
    field_goal_attempts REAL,
    three_pointers REAL,
    three_point_attempts REAL,
    three_pt_pct REAL,
    two_pointers REAL,
    two_point_attempts REAL,
    two_pt_pct REAL,
    free_throws REAL,
    free_throw_attempts REAL,
    offensive_rebounds REAL,
    defensive_rebounds REAL,
    total_rebounds REAL,
    assists REAL,
    steals REAL,
    blocks REAL,
    turnovers REAL,
    personal_fouls REAL,
    points REAL,
    ts_pct REAL,
    usage_estimate REAL,
    assist_to_turnover REAL,
    rebound_rate REAL,
    simple_per REAL,
    player_efficiency_rating REAL,
    true_shooting_pct REAL,
    win_shares REAL,
    rebounds REAL
);

        """

    def create_database_tables(self):
        try:
            self.conn.execute(self.teams_data_schema)
            self.conn.execute(self.player_stats_schema)
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_team_season ON team_stats(team_id, season)")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_player_season ON player_stats(player_name, season)")
            self.conn.commit()
        except Exception as e:
            print(f"Error occurred: {e}")
            self.conn.rollback()

    def populate_tables(self, team, season, conn):
        stats = get_team_stats(team, season, data_format='PER_GAME')
        misc = get_team_misc(team, season)
        opp = get_opp_stats(team, season, data_format='PER_GAME')
        team_data = {
            'team_id': team,
            'team_name': team,
            'season': season,
            'wins': misc['W'],
            'losses': misc['L'],
            'win_pct': misc['W'] / (misc['W'] + misc['L']),
            'points': stats['PTS'],
            'field_goals_made': stats['FG'],
            'field_goal_attempts': stats['FGA'],
            'fg_pct': stats['FG%'],
            'three_pointers_made': stats['3P'],
            'three_point_attempts': stats['3PA'],
            'three_pt_pct': stats['3P%'],
            'two_pointers_made': stats['2P'],
            'two_point_attempts': stats['2PA'],
            'two_pt_pct': stats['2P%'],
            'free_throws_made': stats['FT'],
            'free_throw_attempts': stats['FTA'],
            'ft_pct': stats['FT%'],
            'oreb': stats['ORB'],
            'dreb': stats['DRB'],
            'total_reb': stats['TRB'],
            'assists': stats['AST'],
            'steals': stats['STL'],
            'blocks': stats['BLK'],
            'tov': stats['TOV'],
            'pf': stats['PF'],
            'offensive_rating': misc['ORtg'],
            'defensive_rating': misc['DRtg'],
            'net_rating': misc['ORtg'] - misc['DRtg'],
            'pace': misc['Pace'],
            'efg_pct': misc['eFG%'],
            'tov_pct': misc['TOV%'],
            'orb_pct': misc['ORB%'],
            'ft_rate': misc['FT/FGA'],
            'three_pt_rate': misc['3PAr'],
            'opp_ppg': opp['OPP_PTS'],
            'opp_fg_pct': opp['OPP_FG%'],
            'opp_3p_pct': opp['OPP_3P%'],
            'margin_of_victory': misc['MOV'],
            'is_playoffs': 0
        }
        pd.DataFrame([team_data]).to_sql('team_stats', conn, if_exists='append', index=False)

    def populate_team_data(self):
        self.create_database_tables()

        all_teams_df = get_team_ratings(2025)
        team_list = all_teams_df['TEAM'].unique().tolist()

        start = 1980
        end = 2025

        for season in range(start, end + 1):
            season_rows = []

            for team in team_list:
                try:
                    team_stats_df = get_team_stats(team, season, data_format='PER_GAME')

                    for _, row in team_stats_df.iterrows():
                        season_rows.append((
                            team,
                            season,
                            row['G'],
                            row['MP'],
                            row['FG'],
                            row['FGA'],
                            row['FG%'],
                            row['3P'],
                            row['3PA'],
                            row['3P%'],
                            row['2P'],
                            row['2PA'],
                            row['2P%'],
                            row['eFG%'],
                            row['FT'],
                            row['FTA'],
                            row['FT%'],
                            row['ORB'],
                            row['DRB'],
                            row['TRB'],
                            row['AST'],
                            row['STL'],
                            row['BLK'],
                            row['TOV'],
                            row['PF'],
                            row['PTS']
                        ))
                except Exception as e:
                    print(f"Error fetching {team} for season {season}: {e}")

            if season_rows:
                self.conn.execute("BEGIN TRANSACTION;")
                self.conn.executemany("""
                    INSERT INTO team_stats (
                        team_name, season, games, minutes, fg, fga, fg_pct,
                        three_p, three_pa, three_pct, two_p, two_pa, two_pct,
                        efg_pct, ft, fta, ft_pct, orb, drb, trb, ast, stl,
                        blk, tov, pf, pts
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, season_rows)
                self.conn.commit()

            print(f"Inserted season {season} ({len(season_rows)} rows)")

        self.conn.close()
        print("Finished loading all seasons into SQLite.")

    def populate_player_data(self):
        self.create_database_tables()

        all_teams_df = get_team_ratings(2025)
        team_list = all_teams_df['TEAM'].unique().tolist()

        start = 1980
        end = 2025

        for season in range(start, end + 1):
            season_rows = []

            for team in team_list:
                try:
                    roster = get_roster(team, season)
                    for _, player in roster.iterrows():
                        name = player['PLAYER']
                        try:
                            stats_df = get_stats(name, stat_type='PER_GAME', playoffs=False, career=False)

                            stats_df = stats_df[stats_df['SEASON'] == f"{season}-{str(season + 1)[-2:]}"]

                            for _, row in stats_df.iterrows():
                                season_rows.append((
                                    name,
                                    team,
                                    season,
                                    row['AGE'],
                                    row['POS'],
                                    row['G'],
                                    row['GS'],
                                    row['MP'],
                                    row['FG'],
                                    row['FGA'],
                                    row['FG%'],
                                    row['3P'],
                                    row['3PA'],
                                    row['3P%'],
                                    row['2P'],
                                    row['2PA'],
                                    row['2P%'],
                                    row['eFG%'],
                                    row['FT'],
                                    row['FTA'],
                                    row['FT%'],
                                    row['ORB'],
                                    row['DRB'],
                                    row['TRB'],
                                    row['AST'],
                                    row['STL'],
                                    row['BLK'],
                                    row['TOV'],
                                    row['PF'],
                                    row['PTS']
                                ))
                        except Exception as e:
                            print(f"Error fetching player {name} ({team}, {season}): {e}")

                except Exception as e:
                    print(f"Error fetching roster for {team} in {season}: {e}")

            if season_rows:
                self.conn.execute("BEGIN TRANSACTION;")
                self.conn.executemany("""
                    INSERT INTO player_stats (
                        player_name, team, season, age, pos, g, gs, mp,
                        fg, fga, fg_pct, three_p, three_pa, three_pct,
                        two_p, two_pa, two_pct, efg_pct, ft, fta, ft_pct,
                        orb, drb, trb, ast, stl, blk, tov, pf, pts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, season_rows)
                self.conn.commit()

            print(f"Inserted {len(season_rows)} player records for season {season}")

        self.conn.close()
        print("Finished loading all player data into SQLite.")


class Features:
    def __init__(self, team_data, opp_data, player_data):
        self.team_data = team_data
        self.opp_data = opp_data
        self.conn = sqlite3.connect('nba_db.db')
        self.NetRtg = team_data['net_rating']
        self.OffRtg = team_data['offensive_rating']
        self.DefRtg = team_data['defensive_rating']
        self.Win_Pct = team_data['win_pct']
        self.EFG = team_data['efg_pct']
        self.opp_EFG = team_data['opp_fg_pct']
        self.att_3pa = team_data['three_pt_rate']
        self.tov_rate = team_data['tov_pct']
        self.oreb_pct = team_data['orb_pct']
        self.dreb_pct = team_data['dreb'] / (team_data['dreb'] + opp_data['OPP_ORB'])
        self.player_data = player_data

    @staticmethod
    def get_opp_data(team, season, data_format='PER_GAME'):
        return get_opp_stats(team, season, data_format)

    def team_features(self):
        df = pd.read_sql_query("SELECT * FROM team_stats", self.conn)

        df["true_shooting_pct"] = df["points"] / (2 * (df["field_goal_attempts"] + 0.44 * df["free_throw_attempts"]))
        df["effective_fg_pct"] = (df["field_goals_made"] + 0.5 * df["three_pointers_made"]) / df["field_goal_attempts"]
        df["three_point_rate"] = df["three_point_attempts"] / df["field_goal_attempts"]
        df["ft_rate"] = df["free_throw_attempts"] / df["field_goal_attempts"]

        df["possessions"] = (
                df["field_goal_attempts"] - df["offensive_reb"] +
                df["turnovers"] + 0.44 * df["free_throw_attempts"]
        )

        df["pace"] = df["possessions"] / df["games"]

        df["orb_pct"] = df["offensive_reb"] / (df["offensive_reb"] + df["opp_dreb"])
        df["drb_pct"] = df["dreb"] / (df["dreb"] + df["opp_oreb"])

        df["net_rating"] = df["offensive_rating"] - df["defensive_rating"]

        df.to_sql("team_stats", self.conn, if_exists="replace", index=False)
        print("Engineered team features added.")

    def player_features(self):
        df = pd.read_sql_query("SELECT * FROM player_stats", self.conn)

        df["ts_pct"] = df["points"] / (2 * (df["field_goal_attempts"] + 0.44 * df["free_throw_attempts"]))
        df["efg_pct"] = (df["field_goals"] + 0.5 * df["three_pointers"]) / df["field_goal_attempts"]
        df["usage_estimate"] = (df["field_goal_attempts"] + 0.44 * df["free_throw_attempts"] + df["turnovers"]) / df[
            "minutes_played"]
        df["assist_to_turnover"] = df["assists"] / df["turnovers"].replace(0, 1)
        df["rebound_rate"] = df["total_rebounds"] / df["minutes_played"]

        df["simple_per"] = (
                                   (df["points"] + df["rebounds"] + df["assists"] + df["steals"] + df["blocks"]) -
                                   (df["field_goal_attempts"] - df["field_goals"]) -
                                   (df["free_throw_attempts"] - df["free_throws"]) - df["turnovers"]
                           ) / df["games"]

        df.to_sql("player_stats", self.conn, if_exists="replace", index=False)
        print("Engineered player features added.")


class PredictionModel:
    def __init__(self, db_path="nba_db.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.model = None
        self.scaler = StandardScaler()

    def load_data(self):
        team_query = "SELECT * FROM team_stats"
        player_query = "SELECT * FROM player_stats"

        team_df = pd.read_sql_query(team_query, self.conn)
        player_df = pd.read_sql_query(player_query, self.conn)

        player_agg = (
            player_df.groupby(["team", "season"])
            .agg({
                "points": "mean",
                "assists": "mean",
                "rebounds": "mean",
                "player_efficiency_rating": "mean",
                "true_shooting_pct": "mean",
                "win_shares": "mean",
            })
            .reset_index()
        )
        player_agg.rename(
            columns={
                "points": "avg_player_pts",
                "assists": "avg_player_ast",
                "rebounds": "avg_player_reb",
                "player_efficiency_rating": "avg_player_per",
                "true_shooting_pct": "avg_player_ts",
                "win_shares": "avg_player_ws",
            },
            inplace=True,
        )

        df = pd.merge(team_df, player_agg, on=["team", "season"], how="left")
        return df

    def engineer_features(self, conn):
        team_df = pd.read_sql("SELECT * FROM team_stats WHERE is_playoffs=0", conn)
        player_df = pd.read_sql("SELECT * FROM player_stats", conn)

        features = team_df.copy()

        features['true_shooting_pct'] = features['points'] / (
                    2 * (features['field_goal_attempts'] + 0.44 * features['free_throw_attempts']))
        features['eFG_pct'] = (features['field_goals_made'] + 0.5 * features['three_pointers_made']) / features[
            'field_goal_attempts']
        features['opp_eFG_pct'] = features['opp_fg_pct']
        features['assist_to_turnover'] = features['assists'] / (features['tov'] + 1e-5)
        features['three_point_efficiency'] = features['three_pt_pct'] * features['three_pt_rate']
        features['efficiency_margin'] = features['offensive_rating'] - features['defensive_rating']
        features['def_efficiency'] = features['defensive_rating']
        features['avg_margin_victory'] = features['margin_of_victory']
        features['rebound_ratio'] = features['total_reb'] / (features['total_reb'] + features['opp_ppg'])
        features['shooting_diff'] = features['efg_pct'] - features['opp_fg_pct']
        features['turnover_control'] = 100 - features['tov_pct']

        features['win_pct'] = features['wins'] / (features['wins'] + features['losses'])
        features['seed'] = features.groupby('season')['win_pct'].rank(ascending=False, method='dense')

        exp_scores = []
        for team, season in zip(features['team_id'], features['season']):
            roster = player_df[(player_df['team'] == team) & (player_df['season'] == str(season))]
            if roster.empty:
                exp_scores.append(0)
                continue
            team_exp_scores = []
            for player in roster['player_name']:
                try:
                    playoff_stats = get_stats(player, playoffs=True, career=False)
                    yearly_games = playoff_stats.groupby('SEASON')['G'].sum()
                    depth_weights = []
                    for g in yearly_games:
                        if g <= 6:
                            w = 1.0
                        elif g <= 12:
                            w = 1.2
                        elif g <= 18:
                            w = 1.4
                        else:
                            w = 1.6
                        depth_weights.append(w)
                    player_score = sum(depth_weights)
                    team_exp_scores.append(player_score)
                except Exception:
                    continue
            exp_scores.append(np.mean(team_exp_scores) if team_exp_scores else 0)

        features['avg_playoff_experience'] = exp_scores

        selected_cols = [
            'team_id', 'team_name', 'season',
            'win_pct', 'seed', 'eFG_pct', 'opp_eFG_pct',
            'avg_margin_victory', 'def_efficiency', 'efficiency_margin',
            'assist_to_turnover', 'three_point_efficiency',
            'rebound_ratio', 'avg_playoff_experience'
        ]
        features = features[selected_cols]

        numeric_cols = features.select_dtypes(include=[np.number]).columns
        scaler = StandardScaler()
        features[numeric_cols] = scaler.fit_transform(features[numeric_cols])

        return features

    def train_test_split_data(self, features):
        champions_list = pd.read_csv('nba_champs.csv')
        champions_df = champions_list.rename(columns={"year": "season", "champions": "team_name"})
        features = features.merge(champions_df, on=["team_name", "season"], how="left", indicator=True)
        features["is_champion"] = (features["_merge"] == "both").astype(int)
        features = features.drop(columns=["_merge"])

        train_df = features[features["season"] < 2018]
        test_df = features[features["season"] >= 2018]

        X_train = train_df.drop(columns=["is_champion", "team_id", "team_name", "season"])
        y_train = train_df["is_champion"]

        X_test = test_df.drop(columns=["is_champion", "team_id", "team_name", "season"])
        y_test = test_df["is_champion"]

        return X_train, X_test, y_train, y_test

    def add_champion_target(self, features_df, champions_df):
        features_df["team_name"] = features_df["team_name"].str.lower().str.strip()
        champions_df["team_name"] = champions_df["team_name"].str.lower().str.strip()
        champions_df = champions_df.rename(columns={"year": "season", "champions": "team_name"})

        merged = features_df.merge(champions_df, on=["team_name", "season"], how="left", indicator=True)
        merged["is_champion"] = (merged["_merge"] == "both").astype(int)
        merged = merged.drop(columns=["_merge"])
        return merged

    def train_xgboost_model(self, features_df):
        X = features_df.drop(columns=["is_champion", "team_id", "team_name", "season"])
        y = features_df["is_champion"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        model = XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='logloss',
            random_state=42
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        print(f"\nModel Accuracy: {acc:.4f}")
        print("\nClassification Report:\n", classification_report(y_test, y_pred))
        print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

        return model


def main():
    load_dotenv()

    db = Database()
    conn = db.conn

    if not os.path.exists('nba_db.db'):
        print(f"populating tables with team 1980-2025 nba data from basketball-reference.com...")
        db.populate_team_data()

        print(f"populating tables with player 1980-2025 nba data from basketball-reference.com...")
        db.populate_player_data()
    else:
        print(f"data is already entered!")

    pm = PredictionModel()
    features_df = pm.engineer_features(conn)
    print(f"Engineered {len(features_df)} feature rows")

    champions = {
        "year": [2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2016, 2015],
        "champions": [
            "Boston Celtics", "Denver Nuggets", "Golden State Warriors", "Golden State Warriors",
            "Milwaukee Bucks", "Los Angeles Lakers", "Toronto Raptors", "Golden State Warriors",
            "Golden State Warriors", "Cleveland Cavaliers", "Golden State Warriors"
        ]
    }
    champions_df = pd.DataFrame(champions)
    features_with_target = pm.add_champion_target(features_df, champions_df)
    print("Added champion target column")

    model = pm.train_xgboost_model(features_with_target)

    import joblib
    joblib.dump(model, "xgb_nba_champ_predictor.pkl")
    print("\nModel saved to xgb_nba_champ_predictor.pkl")


if __name__ == "__main__":
    main()





