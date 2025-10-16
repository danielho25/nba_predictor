import datetime
import sqlite3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import os
import time
from typing import List, Dict, Optional
from dotenv import load_dotenv

# NBA API imports
from nba_api.stats.static import teams, players
from nba_api.stats.endpoints import (
    teamyearbyyearstats,
    teamdashboardbyshootingsplits,
    leaguedashplayerstats,
    playercareerstats
)

"""
NBA Team Performance Prediction Model using Player Rosters

Changelog:
v0.2.0 (10/06/2025): Reorganized with Database class and minimal dependencies
v0.1.0 (10/02/2025): Added player-based roster system
v0.0.1 (09/30/2025): Initial commit
"""

load_dotenv()


# ============================================================================
# DATABASE CLASS
# ============================================================================

class Database:
    """Handles all database operations for NBA data"""

    def __init__(self):
        """
        use sqlite3 not psycopg2
        """
        self.conn = sqlite3.Connection("nba_db.db")

    def setup_db(self):
        """Create database schema"""
        cursor = self.conn.cursor()

        # Players table - minimal info, no commonplayerinfo
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS players (
                player_id INTEGER PRIMARY KEY,
                player_name TEXT NOT NULL
            )
        ''')

        # Player season stats table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS player_season_stats (
                id SERIAL PRIMARY KEY,
                player_id INTEGER,
                season TEXT,
                team_id INTEGER,
                team_name TEXT,
                games_played INTEGER,
                games_started INTEGER,
                minutes_per_game REAL,
                points_per_game REAL,
                rebounds_per_game REAL,
                assists_per_game REAL,
                steals_per_game REAL,
                blocks_per_game REAL,
                turnovers_per_game REAL,
                field_goal_pct REAL,
                three_point_pct REAL,
                free_throw_pct REAL,
                plus_minus REAL,
                FOREIGN KEY (player_id) REFERENCES players(player_id)
            )
        ''')

        # Team rosters table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS team_rosters (
                id SERIAL PRIMARY KEY,
                team_id INTEGER,
                team_name TEXT,
                season TEXT,
                player_id INTEGER,
                is_starter BOOLEAN,
                FOREIGN KEY (player_id) REFERENCES players(player_id)
            )
        ''')

        # Team performance table (target variable)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS team_performance (
                id SERIAL PRIMARY KEY,
                team_id INTEGER,
                team_name TEXT,
                season TEXT,
                wins INTEGER,
                losses INTEGER,
                win_pct REAL,
                playoff_appearance BOOLEAN,
                playoff_wins INTEGER,
                championship BOOLEAN
            )
        ''')

        # Team year-by-year stats
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS team_stats (
                id SERIAL PRIMARY KEY,
                team_id INTEGER,
                team_name TEXT,
                season TEXT,
                games_played INTEGER,
                wins INTEGER,
                losses INTEGER,
                win_pct REAL,
                pts_per_game REAL,
                opp_pts_per_game REAL
            )
        ''')

        self.conn.commit()
        print("Database schema created successfully")

    def fetch_and_populate_players(self, season="2024-25", limit=None):
        """
        Fetch player stats for a season and populate database

        Args:
            season: Season string (e.g., '2024-25')
            limit: Optional limit on number of players
        """
        print(f"Fetching player stats for season {season}...")

        try:
            # Fetch all players for the season
            league_players = leaguedashplayerstats.LeagueDashPlayerStats(
                season=season,
                per_mode_detailed='PerGame'
            )
            df = league_players.get_data_frames()[0]

            if limit:
                df = df.head(limit)

            cursor = self.conn.cursor()

            for _, row in df.iterrows():
                player_id = row['PLAYER_ID']
                player_name = row['PLAYER_NAME']

                # Insert player
                cursor.execute('''
                    INSERT INTO players (player_id, player_name)
                    VALUES (?, ?)
                    ON CONFLICT (player_id) DO NOTHING
                ''', (player_id, player_name))

                # Insert season stats
                cursor.execute('''
                    INSERT INTO player_season_stats
                    (player_id, season, team_id, team_name, games_played, 
                     games_started, minutes_per_game, points_per_game, 
                     rebounds_per_game, assists_per_game, steals_per_game, 
                     blocks_per_game, turnovers_per_game, field_goal_pct, 
                     three_point_pct, free_throw_pct, plus_minus)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    player_id,
                    season,
                    row['TEAM_ID'],
                    row['TEAM_ABBREVIATION'],
                    row['GP'],
                    row['GS'],
                    row['MIN'],
                    row['PTS'],
                    row['REB'],
                    row['AST'],
                    row['STL'],
                    row['BLK'],
                    row['TOV'],
                    row['FG_PCT'],
                    row['FG3_PCT'],
                    row['FT_PCT'],
                    row.get('PLUS_MINUS', 0)
                ))

            self.conn.commit()
            print(f"Successfully populated {len(df)} players for season {season}")

        except Exception as e:
            print(f"Error fetching player data: {e}")
            self.conn.rollback()

    def fetch_and_populate_teams(self, output_csv='combined_ss_stats.csv'):
        """Fetch team data and populate database"""
        all_teams = teams.get_teams()
        team_ids = [tid["id"] for tid in all_teams]
        team_names = [tn["full_name"] for tn in all_teams]

        cursor = self.conn.cursor()
        all_team_stats = []
        all_team_ss = []

        for team_id, team_name in zip(team_ids, team_names):
            print(f"Fetching data for {team_name}...")

            # Fetch year-by-year stats
            team_yby_stats = teamyearbyyearstats.TeamYearByYearStats(team_id=team_id)
            df = team_yby_stats.get_data_frames()[0]
            df['team_name'] = team_name
            all_team_stats.append(df.tail(5))

            # Insert into database
            for _, row in df.tail(5).iterrows():
                cursor.execute('''
                    INSERT INTO team_stats
                    (team_id, team_name, season, games_played, wins, losses, 
                     win_pct, pts_per_game, opp_pts_per_game)
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    team_id,
                    team_name,
                    row['YEAR'],
                    row['GP'],
                    row['WINS'],
                    row['LOSSES'],
                    row['WIN_PCT'],
                    row.get('PTS', 0) / row['GP'] if row['GP'] > 0 else 0,
                    row.get('OPP_PTS', 0) / row['GP'] if row['GP'] > 0 else 0
                ))

            # Fetch shooting splits
            team_shooting_splits = teamdashboardbyshootingsplits.TeamDashboardByShootingSplits(
                team_id=team_id
            )
            ss_df = team_shooting_splits.get_data_frames()[0]
            ss_df['team_name'] = team_name
            all_team_ss.append(ss_df)

            time.sleep(1.0)  # Rate limiting

        # Save shooting splits to CSV
        combined_ss_stats = pd.concat(all_team_ss, ignore_index=True)
        combined_ss_stats.to_csv(output_csv, index=False)

        self.conn.commit()
        print(f"Team data populated successfully")

    def get_team_roster(self, team_name, season):
        """
        Retrieve team roster from database

        Returns:
            DataFrame with player stats
        """
        query = '''
            SELECT 
                p.player_name,
                pss.*
            FROM player_season_stats pss
            JOIN players p ON pss.player_id = p.player_id
            WHERE pss.team_name = ? AND pss.season = ?
            ORDER BY pss.minutes_per_game DESC
        '''

        return pd.read_sql_query(query, self.conn, params=(team_name, season))

    def close(self):
        """Close database connection"""
        self.conn.close()


# ============================================================================
# TEAM ROSTER CLASS
# ============================================================================

class TeamRoster:
    """Represents a team roster with player composition"""

    def __init__(self, team_name: str, team_id: int, season: str = "2024-25",
                 players_dict: Optional[Dict] = None):
        """
        Initialize team roster

        Args:
            team_name: Name of the team
            team_id: NBA team ID
            season: Season string (e.g., '2024-25')
            players_dict: Dict of {player_name: player_stats_dict}
        """
        self.team_name = team_name
        self.team_id = team_id
        self.season = season
        self.players = players_dict if players_dict else {}
        self.picks_in = []  # Draft picks acquired
        self.picks_out = []  # Draft picks traded away
        self.cash_considerations = {}

    def add_player(self, player_name: str, player_stats: Dict):
        """Add a player to the roster"""
        self.players[player_name] = player_stats

    def remove_player(self, player_name: str) -> Optional[Dict]:
        """Remove a player from the roster"""
        if player_name in self.players:
            return self.players.pop(player_name)
        return None

    def get_team_features(self) -> Optional[Dict]:
        """
        Aggregate player stats into team-level features for ML model

        Returns:
            Dictionary of team-level features
        """
        if not self.players:
            return None

        players_list = list(self.players.values())

        # Sort players by minutes played
        players_sorted = sorted(
            players_list,
            key=lambda x: x.get('minutes_per_game', 0),
            reverse=True
        )

        # Top 5 players (starters)
        top_5 = players_sorted[:5] if len(players_sorted) >= 5 else players_sorted
        # Bench players (6-10)
        bench = players_sorted[5:10] if len(players_sorted) > 5 else []

        def safe_avg(stat_name, player_list):
            """Safely calculate average, handling missing values"""
            values = [p.get(stat_name, 0) for p in player_list if p.get(stat_name) is not None]
            return np.mean(values) if values else 0

        def weighted_avg(stat_name, player_list):
            """Calculate weighted average by minutes played"""
            total_minutes = sum(p.get('minutes_per_game', 0) for p in player_list)
            if total_minutes == 0:
                return 0
            weighted_sum = sum(
                p.get(stat_name, 0) * p.get('minutes_per_game', 0)
                for p in player_list
            )
            return weighted_sum / total_minutes

        features = {
            # Overall team stats (weighted by minutes)
            'team_ppg_weighted': weighted_avg('points_per_game', players_sorted),
            'team_rpg_weighted': weighted_avg('rebounds_per_game', players_sorted),
            'team_apg_weighted': weighted_avg('assists_per_game', players_sorted),
            'team_spg_weighted': weighted_avg('steals_per_game', players_sorted),
            'team_bpg_weighted': weighted_avg('blocks_per_game', players_sorted),
            'team_topg_weighted': weighted_avg('turnovers_per_game', players_sorted),
            'team_fg_pct': weighted_avg('field_goal_pct', players_sorted),
            'team_3p_pct': weighted_avg('three_point_pct', players_sorted),
            'team_ft_pct': weighted_avg('free_throw_pct', players_sorted),

            # Top 5 (starters) stats
            'top5_avg_ppg': safe_avg('points_per_game', top_5),
            'top5_avg_rpg': safe_avg('rebounds_per_game', top_5),
            'top5_avg_apg': safe_avg('assists_per_game', top_5),
            'top5_avg_fg_pct': safe_avg('field_goal_pct', top_5),

            # Star power (max player stats)
            'max_player_ppg': max([p.get('points_per_game', 0) for p in players_sorted]),
            'max_player_rpg': max([p.get('rebounds_per_game', 0) for p in players_sorted]),
            'max_player_apg': max([p.get('assists_per_game', 0) for p in players_sorted]),

            # Depth metrics
            'roster_size': len(players_sorted),
            'bench_ppg': safe_avg('points_per_game', bench) if bench else 0,
            'bench_depth': len(bench),

            # Balance metrics
            'ppg_std': np.std([p.get('points_per_game', 0) for p in players_sorted]),
            'scoring_balance': 1 / (1 + np.std([p.get('points_per_game', 0) for p in top_5])),

            # Total team output (sum of top 8)
            'total_ppg_top8': sum(p.get('points_per_game', 0) for p in players_sorted[:8]),
            'total_rpg_top8': sum(p.get('rebounds_per_game', 0) for p in players_sorted[:8]),
            'total_apg_top8': sum(p.get('assists_per_game', 0) for p in players_sorted[:8]),

            # Games played (availability indicator)
            'avg_games_played': safe_avg('games_played', players_sorted),
            'starter_games_avg': safe_avg('games_played', top_5),
        }

        return features

    def collect_trade_input(self) -> Optional[Dict]:
        """
        Interactive function to collect trade details from user input

        Returns:
            Trade details dictionary
        """
        num_teams = int(input("How many teams are involved in this trade? "))

        team_names = []
        for i in range(num_teams):
            name = input(f"Enter name for Team {i + 1}: ")
            team_names.append(name)

        print("\nNow specify what each team gives and receives:")
        trade_details = {}

        for team_name in team_names:
            print(f"\n--- {team_name} ---")

            # Players giving away
            gives_input = input(f"Players {team_name} is GIVING AWAY (comma-separated): ")
            gives = [p.strip() for p in gives_input.split(',') if p.strip()]

            # Players receiving
            receives_input = input(f"Players {team_name} is RECEIVING (comma-separated): ")
            receives = [p.strip() for p in receives_input.split(',') if p.strip()]

            trade_details[team_name] = {
                'gives': gives,
                'receives': receives
            }

        # Validation: Check trade balance
        all_gives = []
        all_receives = []

        for details in trade_details.values():
            all_gives.extend(details['gives'])
            all_receives.extend(details['receives'])

        if sorted(all_gives) != sorted(all_receives):
            print("\n⚠️  WARNING: Trade doesn't balance!")
            print(f"Given: {all_gives}")
            print(f"Received: {all_receives}")
            confirm = input("Continue anyway? (y/n): ")
            if confirm.lower() != 'y':
                return None

        return trade_details

    def trade_player(self, other_teams: List['TeamRoster'],
                     trade_details: Dict) -> Dict:
        """
        Execute a multi-team trade

        Args:
            other_teams: List of TeamRoster objects (doesn't include self)
            trade_details: Dict structured as:
                {
                    'Team A': {'gives': [...], 'receives': [...]},
                    'Team B': {'gives': [...], 'receives': [...]}
                }

        Returns:
            Trade results dictionary
        """
        # Build complete team dictionary
        all_teams = {self.team_name: self}
        for team in other_teams:
            all_teams[team.team_name] = team

        # STEP 1: Validation
        validation_errors = []

        for team_name, details in trade_details.items():
            # Check team exists
            if team_name not in all_teams:
                validation_errors.append(f"Team '{team_name}' not found in trade participants")
                continue

            team = all_teams[team_name]

            # Check all players being given away exist on the team
            for player_name in details.get('gives', []):
                if player_name not in team.players:
                    validation_errors.append(
                        f"Player '{player_name}' not found on {team_name} roster"
                    )

        if validation_errors:
            return {
                'success': False,
                'errors': validation_errors,
                'message': 'Trade validation failed'
            }

        # STEP 2: Remove all players being traded (hold in temporary storage)
        player_pool = {}  # {player_name: (player_data, original_team)}

        for team_name, details in trade_details.items():
            team = all_teams[team_name]

            for player_name in details.get('gives', []):
                player_data = team.remove_player(player_name)
                if player_data:
                    player_pool[player_name] = (player_data, team_name)

        # STEP 3: Distribute players to receiving teams
        for team_name, details in trade_details.items():
            team = all_teams[team_name]

            for player_name in details.get('receives', []):
                if player_name in player_pool:
                    player_data, from_team = player_pool[player_name]
                    team.add_player(player_name, player_data)

        # STEP 4: Build detailed trade results
        trade_summary = {
            'success': True,
            'date': datetime.datetime.now().isoformat(),
            'season': self.season,
            'teams_involved': list(trade_details.keys()),
            'changes': {}
        }

        for team_name, details in trade_details.items():
            trade_summary['changes'][team_name] = {
                'gave': details.get('gives', []),
                'received': details.get('receives', []),
                'net_players': len(details.get('receives', [])) - len(details.get('gives', []))
            }

        return trade_summary

    def validate_trade(self, trade_summary: Dict, salary_cap: float = 140000000,
                       roster_size: int = 15, two_way_slots: int = 3) -> Dict:
        """
        Validate trade based on NBA rules

        Args:
            trade_summary: Trade summary from trade_player()
            salary_cap: Current salary cap
            roster_size: Max roster size
            two_way_slots: Two-way contract slots

        Returns:
            Validation results
        """
        validation_results = {
            'valid': True,
            'warnings': [],
            'errors': []
        }

        # Check roster size limits
        current_roster = len(self.players)
        if current_roster > roster_size:
            validation_results['errors'].append(
                f"Roster size exceeds limit: {current_roster}/{roster_size}"
            )
            validation_results['valid'] = False

        # Check if trade occurred during season
        # Note: This is simplified - real validation would check trade deadline
        today = datetime.datetime.now()
        trade_deadline = datetime.datetime(today.year, 2, 10)  # Approx Feb 10

        if today > trade_deadline and today.month < 7:  # Before offseason
            validation_results['warnings'].append(
                "Trade may be past deadline - verify current date"
            )

        return validation_results

    def __repr__(self):
        return f"TeamRoster({self.team_name}, {self.season}, {len(self.players)} players)"


# ============================================================================
# MACHINE LEARNING MODEL
# ============================================================================

def build_team_rosters_from_db(db: Database, season: str = '2024-25') -> Dict[str, TeamRoster]:
    """
    Build TeamRoster objects for all teams from database

    Args:
        db: Database instance
        season: Season to build rosters for

    Returns:
        Dictionary of {team_name: TeamRoster}
    """
    query = '''
        SELECT 
            pss.team_name,
            pss.team_id,
            p.player_name,
            pss.*
        FROM player_season_stats pss
        JOIN players p ON pss.player_id = p.player_id
        WHERE pss.season = ?
        ORDER BY pss.team_name, pss.minutes_per_game DESC
    '''

    df = pd.read_sql_query(query, db.conn, params=(season,))

    rosters = {}

    for team_name in df['team_name'].unique():
        team_data = df[df['team_name'] == team_name]
        team_id = team_data['team_id'].iloc[0]

        roster = TeamRoster(team_name, team_id, season)

        for _, row in team_data.iterrows():
            player_stats = {
                'player_id': row['player_id'],
                'games_played': row['games_played'],
                'games_started': row['games_started'],
                'minutes_per_game': row['minutes_per_game'],
                'points_per_game': row['points_per_game'],
                'rebounds_per_game': row['rebounds_per_game'],
                'assists_per_game': row['assists_per_game'],
                'steals_per_game': row['steals_per_game'],
                'blocks_per_game': row['blocks_per_game'],
                'turnovers_per_game': row['turnovers_per_game'],
                'field_goal_pct': row['field_goal_pct'],
                'three_point_pct': row['three_point_pct'],
                'free_throw_pct': row['free_throw_pct'],
                'plus_minus': row['plus_minus']
            }

            roster.add_player(row['player_name'], player_stats)

        rosters[team_name] = roster

    return rosters


def train_model(db: Database, seasons: List[str]) -> tuple:
    """
    Train Random Forest model to predict playoff appearance

    Args:
        db: Database instance
        seasons: List of seasons to train on

    Returns:
        (model, metrics, feature_names)
    """
    X = []
    y = []

    for season in seasons:
        rosters = build_team_rosters_from_db(db, season)

        # Get performance data
        perf_query = '''
            SELECT team_name, wins, losses, win_pct, playoff_appearance
            FROM team_performance
            WHERE season = ?
        '''
        perf_df = pd.read_sql_query(perf_query, db.conn, params=(season,))

        for team_name, roster in rosters.items():
            features = roster.get_team_features()

            if features is None:
                continue

            team_perf = perf_df[perf_df['team_name'] == team_name]

            if not team_perf.empty:
                X.append(list(features.values()))
                y.append(team_perf['playoff_appearance'].iloc[0])

    if not X:
        raise ValueError("No training data available")

    feature_names = list(rosters[list(rosters.keys())[0]].get_team_features().keys())

    X = np.array(X)
    y = np.array(y)

    # Split and train
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Metrics
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)

    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\nModel Accuracy: {accuracy:.3f}")
    print(f"Top 10 Features:\n{feature_importance.head(10)}")

    return model, {'accuracy': accuracy, 'confusion_matrix': conf_matrix}, feature_names


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("NBA Team Performance Prediction System")
    print("=" * 50)

    # Example workflow:
    # 1. Initialize database (set DATABASE_CONN env variable first)
    db = Database()

    # 2. Populate with player data
    db.fetch_and_populate_players(season='2024-25', limit=100)

    # 3. Populate team data
    db.fetch_and_populate_teams()

    # 4. Build rosters
    rosters = build_team_rosters_from_db(db, '2024-25')

    # 5. Example: View Lakers roster
    lakers = rosters.get('LAL')
    if lakers:
        print(f"\n{lakers}")
        print(f"Features: {lakers.get_team_features()}")

    # 6. Simulate a trade
    # trade_details = lakers.collect_trade_input()
    # if trade_details:
    #     result = lakers.trade_player(other_teams, trade_details)
    #     print(f"\nTrade Result: {result}")

    # 7. Train model
    model, metrics, features = train_model(db, ['2023-24', '2024-25'])

    db.close()

    print("\nSetup complete. Uncomment sections to run full workflow.")
    print("Remember to set DATABASE_CONN environment variable!")
