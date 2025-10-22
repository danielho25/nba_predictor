import sqlite3
import pandas as pd

"""
changed logic of prediction model to separate data scraping and training logic,
was getting issues with rate limiting

changelog
v0.0.1: initial web scraper to scrape team and player data (all basic stats from basketball-reference.com)
v0.0.2: web scraper for player data is currently broken as basketball-reference.com has changed table structure
v0.0.3: changed to just use csvs for computed feature data. can use api for live game prediction or shot charts/other
"""

# since the datascraper is currently not working as bball reference has changed table structure, load from a big csv

# configure the database and required data for setting up data
DB_NAME = 'nba_data.db'
CHAMPIONS = {
    2015: "Golden State Warriors", 2016: "Cleveland Cavaliers", 2017: "Golden State Warriors", 2018: "Golden State Warriors", 2019: "Toronto Raptors",
    2020: "Los Angeles Lakers", 2021: "Milwaukee Bucks", 2022: "Golden State Warriors", 2023: "Denver Nuggets",
    2024: "Boston Celtics", 2025: "Oklahoma City Thunder"
}

PRESERVE_COLS = ['team', 'season', 'player', 'champion_team', 'tm', 'pos']  # cols not needed to convert to numeric


# ------- helper functions --------


# method to ensure numeric datatypes are set correctly
def ensure_numeric(df, exclude_cols=None):
    """
    Convert only specific columns to numeric, preserving identifiers
    """
    if exclude_cols is None:
        # Default columns to preserve as strings
        exclude_cols = PRESERVE_COLS

    # Convert column names to lowercase for comparison
    exclude_cols_lower = [col.lower() for col in exclude_cols]

    for col in df.columns:
        # Skip excluded columns
        if col.lower() in exclude_cols_lower:
            continue

        # Try to convert to numeric
        if df[col].dtype == 'object':
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df


# helper to clean team names
def clean_team_names(df, team_col='Team'):
    if team_col in df.columns:
        df[team_col] = df[team_col].str.replace('[*#@]', '', regex=True)
    return df


# helper to add season column to data
def add_season_col(df, teams_per_season=30, start=2015):
    df['season'] = start + (df.index // teams_per_season)
    return df


# --------- data loading into sqlite ---------
def load_standings():
    """need w/l records and percentages"""
    try:
        conn = sqlite3.connect(DB_NAME)
        all_standings = pd.read_csv('data/all_team_standings.csv')

        all_standings = add_season_col(all_standings)

        all_standings = all_standings.rename(columns={'W': 'west', 'E': 'east'})

        all_standings = clean_team_names(all_standings)

        all_standings.columns = all_standings.columns.str.lower()

        all_standings.to_sql('all_standings', conn, if_exists='replace', index=False)
        print(f"successfully loaded {len(all_standings)} rows to sql")
        conn.close()
    except sqlite3.OperationalError as se:
        print(f"sqlite operational error: {se}")
    except Exception as e:
        print(f"exception occurred: {e}")


def load_team_data():
    """load per game stam stats from csv, finished csv"""
    try:
        conn = sqlite3.connect('nba_data.db')
        all_team_pg_data = pd.read_csv('data/all_team_basic_per_game_data.csv')

        # Add season column (30 teams per season, starting from 2015)
        all_team_pg_data = add_season_col(all_team_pg_data)

        # strip unneeded chars
        all_team_pg_data = clean_team_names(all_team_pg_data)

        # rename cols to lower
        all_team_pg_data.columns = all_team_pg_data.columns.str.lower()

        all_team_pg_data.to_sql('all_team_pg_data', conn, if_exists='replace', index=False)
        print(f"successfully loaded {len(all_team_pg_data)} rows into all_team_pg_data table")
    except sqlite3.OperationalError as se:
        print(f"sqlite operation failed: {se}")
    except Exception as e:
        print(f"error inserting data: {e}")


def load_team_adv_data():
    """need csv, done"""
    try:
        conn = sqlite3.connect('nba_data.db')
        all_team_adv_data = pd.read_csv('data/all_team_adv_data.csv')

        # Add season column (30 teams per season, starting from 2015)
        all_team_adv_data = add_season_col(all_team_adv_data)

        # strip unneeded chars
        all_team_adv_data = clean_team_names(all_team_adv_data)

        # rename cols to lower
        all_team_adv_data.columns = all_team_adv_data.columns.str.lower()

        all_team_adv_data.to_sql('all_team_adv_data', conn, if_exists='replace', index=False)
        print(f"successfully loaded {len(all_team_adv_data)} rows into all_team_adv_data table")
    except sqlite3.OperationalError as se:
        print(f"sqlite operation failed: {se}")
    except Exception as e:
        print(f"error inserting data: {e}")


def load_team_totals():
    """need csv"""
    try:
        conn = sqlite3.connect('nba_data.db')
        all_team_total_data = pd.read_csv('data/all_team_totals.csv')

        # Add season column (30 teams per season, starting from 2015)
        all_team_total_data = add_season_col(all_team_total_data)

        # strip unneeded chars
        all_team_total_data = clean_team_names(all_team_total_data)

        # rename cols to lower
        all_team_total_data.columns = all_team_total_data.columns.str.lower()

        all_team_total_data.to_sql('all_team_total_data', conn, if_exists='replace', index=False)
        print(f"successfully loaded {len(all_team_total_data)} rows into all_team_total_data table")
    except sqlite3.OperationalError as se:
        print(f"sqlite operation failed: {se}")
    except Exception as e:
        print(f"error inserting data: {e}")


def load_team_opp_totals():
    try:
        conn = sqlite3.connect('nba_data.db')
        all_opp_stat_totals = pd.read_csv('data/all_opp_team_totals.csv')

        # Add season column (30 teams per season, starting from 2015)
        all_opp_stat_totals = add_season_col(all_opp_stat_totals)

        # strip unneeded chars
        all_opp_stat_totals = clean_team_names(all_opp_stat_totals)

        # rename cols to lower
        all_opp_stat_totals.columns = all_opp_stat_totals.columns.str.lower()

        all_opp_stat_totals.to_sql('all_opp_team_totals', conn, if_exists='replace', index=False)
        print(f"successfully loaded {len(all_opp_stat_totals)} rows into all_opp_team_totals table")
    except Exception as e:
        print(f"error inserting data: {e}")


def load_player_data():
    try:
        conn = sqlite3.connect('nba_data.db')
        # Read CSV
        all_player_data = pd.read_csv('data/all_player_data.csv', encoding='utf-8')

        # Add season column (30 teams per season, starting from 2015)
        all_player_data = add_season_col(all_player_data)

        # Drop unwanted columns
        all_player_data = all_player_data.drop(['Awards', 'Player-addition'], axis=1, errors='ignore')

        # strip unneeded chars
        all_player_data = clean_team_names(all_player_data)

        # rename cols to lower
        all_player_data.columns = all_player_data.columns.str.lower()

        # Load into database
        all_player_data.to_sql('player_data', conn, if_exists='replace', index=False)

        print(f"Successfully loaded {len(all_player_data)} rows into player_data table")
    except sqlite3.OperationalError as se:
        print(f"sqlite3 operation failed: {se}")
    except Exception as e:
        print(f"Error occurred when loading data: {e}")


def load_player_adv_data():
    try:
        conn = sqlite3.connect('nba_data.db')

        # Read CSV
        all_player_advanced = pd.read_csv('data/all_players_advanced.csv', encoding='utf-8')

        # Add season column (30 teams per season, starting from 2015)
        all_player_advanced = add_season_col(all_player_advanced)

        # Drop unwanted columns
        all_player_advanced = all_player_advanced.drop('Awards', axis=1, errors='ignore')

        # strip unneeded chars
        all_player_advanced = clean_team_names(all_player_advanced)

        # rename cols to lower
        all_player_advanced.columns = all_player_advanced.columns.str.lower()

        # Load into database
        all_player_advanced.to_sql('player_advanced', conn, if_exists='replace', index=False)

        print(f"Successfully loaded {len(all_player_advanced)} rows into player_advanced table")

        conn.close()
    except Exception as e:
        print(f"Error occurred when loading data: {e}")


def load_player_stat_totals():
    try:
        conn = sqlite3.connect('nba_data.db')

        # Read CSV
        all_player_stat_totals = pd.read_csv('data/all_player_totals.csv', encoding='utf-8')

        # Add season column (30 teams per season, starting from 2015)
        all_player_stat_totals = add_season_col(all_player_stat_totals)

        # Drop unwanted columns
        all_player_stat_totals = all_player_stat_totals.drop('Awards', axis=1, errors='ignore')

        # strip unneeded chars
        all_player_stat_totals = clean_team_names(all_player_stat_totals)

        # rename cols to lower
        all_player_stat_totals.columns = all_player_stat_totals.columns.str.lower()

        # Load into database
        all_player_stat_totals.to_sql('player_stat_totals', conn, if_exists='replace', index=False)

        print(f"Successfully loaded {len(all_player_stat_totals)} rows into player_stat_totals table")
    except Exception as e:
        print(f"Error inserting data: {e}")


# -------- data cleaning --------
def clean_team_pg_data():
    """Load and clean team per-game data from database"""
    with sqlite3.connect(DB_NAME) as conn:
        df = pd.read_sql_query("SELECT * FROM all_team_pg_data", conn)
        df.columns = df.columns.str.lower()
        df = ensure_numeric(df)
        print(f"✓ Cleaned {len(df)} rows from all_team_pg_data")
        return df


def clean_team_total_data():
    """Load and clean team totals, add W/L records and championship flags"""
    with sqlite3.connect(DB_NAME) as conn:
        df = pd.read_sql_query("SELECT * FROM all_team_total_data", conn)
        wl = pd.read_sql_query("SELECT w, l, [w/l%], team FROM all_standings", conn)

        df = pd.merge(df, wl, on='team', how='left')
        df['g'] = df['w'] + df['l']
        df.columns = df.columns.str.lower()

        # Add championship information
        if 'season' not in df.columns:
            raise ValueError("Expected a 'season' column in all_team_pg_data")

        df['champion_team'] = df['season'].map(CHAMPIONS)
        df['champion'] = (df['team'] == df['champion_team']).astype(int)

        print(f"✓ Found {df['champion'].sum()} champion teams")

        # Preserve identifiers before numeric conversion
        preserved_team = df['team'].copy()
        preserved_season = df['season'].copy()
        preserved_champion_team = df['champion_team'].copy()

        df = ensure_numeric(df)

        # Restore identifiers
        df['team'] = preserved_team
        df['season'] = preserved_season
        df['champion_team'] = preserved_champion_team

        print(f"✓ Cleaned {len(df)} rows from team totals")
        return df


def clean_team_adv_data():
    """Load and clean team advanced stats from database"""
    with sqlite3.connect(DB_NAME) as conn:
        df = pd.read_sql_query("SELECT * FROM all_team_adv_data", conn)
        df.columns = df.columns.str.lower()
        df = ensure_numeric(df)
        print(f"✓ Cleaned {len(df)} rows from all_team_adv_data")
        return df


def clean_team_opp_totals():
    """Load and clean opponent team totals from database"""
    with sqlite3.connect(DB_NAME) as conn:
        df = pd.read_sql_query("SELECT * FROM all_opp_team_totals", conn)
        df.columns = df.columns.str.lower()
        df = ensure_numeric(df)
        print(f"✓ Cleaned {len(df)} rows from all_opp_team_totals")
        return df


def clean_player_data():
    """Load and clean basic player stats from database"""
    with sqlite3.connect(DB_NAME) as conn:
        df = pd.read_sql_query("SELECT * FROM player_data", conn)
        df.columns = df.columns.str.lower()
        df = ensure_numeric(df)
        print(f"✓ Cleaned {len(df)} rows from player_data")
        return df


def clean_advanced_data():
    """Load and clean player advanced stats from database"""
    with sqlite3.connect(DB_NAME) as conn:
        df = pd.read_sql_query("SELECT * FROM player_advanced", conn)
        df.columns = df.columns.str.lower()
        df = ensure_numeric(df)
        print(f"✓ Cleaned {len(df)} rows from player_advanced")
        return df


def clean_player_totals_data():
    """Load and clean player stat totals from database"""
    with sqlite3.connect(DB_NAME) as conn:
        df = pd.read_sql_query("SELECT * FROM player_stat_totals", conn)
        df.columns = df.columns.str.lower()
        df = ensure_numeric(df)
        print(f"✓ Cleaned {len(df)} rows from player_stat_totals")
        return df


# ------ db utility ------
def check_database_status():
    """Check what tables exist in the database and their row counts"""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    existing_tables = [table[0] for table in cursor.fetchall()]

    print("\n" + "=" * 60)
    print("DATABASE STATUS")
    print("=" * 60)

    if not existing_tables:
        print("No tables found in database")
    else:
        for table in existing_tables:
            cursor.execute(f"SELECT COUNT(*) FROM {table};")
            count = cursor.fetchone()[0]
            print(f"  {table}: {count} rows")

    print("=" * 60 + "\n")
    conn.close()


def load_all_data():
    """Load all CSV data into the database"""
    print("\n" + "=" * 60)
    print("LOADING DATA FROM CSV TO DATABASE")
    print("=" * 60 + "\n")

    # Team data
    print("Loading team data...")
    load_standings()
    load_team_data()
    load_team_adv_data()
    load_team_totals()
    load_team_opp_totals()

    print("\nLoading player data...")
    load_player_data()
    load_player_adv_data()
    load_player_stat_totals()

    print("\n" + "=" * 60)
    print("DATA LOADING COMPLETE")
    print("=" * 60 + "\n")


def main():
    check_database_status()
    load_all_data()
    check_database_status()


if __name__ == "__main__":
    main()
