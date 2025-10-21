import sqlite3
import time
import pandas as pd
from basketball_reference_scraper.teams import get_team_stats, get_team_misc, get_opp_stats, get_roster
from basketball_reference_scraper.players import get_stats
import csv

"""
changed logic of prediction model to separate data scraping and training logic,
was getting issues with rate limiting

changelog
v0.0.1: initial web scraper to scrape team and player data (all basic stats from basketball-reference.com)
v0.0.2: web scraper for player data is currently broken as basketball-reference.com has changed table structure
v0.0.3: changed to just use csvs for computed feature data. can use api for live game prediction or shot charts/other
"""

# change to csv, api is too slow
# def scrape_team_data(start: int = 2015, end: int = 2025):
#     conn = sqlite3.connect('nba_data.db')
#
#     teams_list = ['ATL', 'BOS', 'BRK', 'CHO', 'CHI', 'CLE', 'DAL', 'DEN',
#                   'DET', 'GSW', 'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA',
#                   'MIL', 'MIN', 'NOP', 'NYK', 'OKC', 'ORL', 'PHI', 'PHO',
#                   'POR', 'SAC', 'SAS', 'TOR', 'UTA', 'WAS']
#
#     for season in range(start, end + 1):
#         nba_teams_data_season = []  # the list of all the nba teams data for one season only
#         for team in teams_list:
#             try:
#                 # api returns all stats as a pandas df
#
#                 # all team stats (pts, reb, ast, etc)
#                 team_stats = get_team_stats(team, season, data_format="PER_GAME")
#
#                 # opponent stats (opp_ppg, etc)
#                 opp_team_stats = get_opp_stats(team, season, data_format="PER_GAME")
#
#                 # team miscellaneous stats (tov%, etc)
#                 team_misc_stats = get_team_misc(team, season, data_format="TOTALS")
#
#                 # Convert to DataFrame if they are Series
#                 if isinstance(team_stats, pd.Series):
#                     team_stats_df = team_stats.to_frame().T
#                 else:
#                     team_stats_df = team_stats
#
#                 if isinstance(opp_team_stats, pd.Series):
#                     opp_team_stats_df = opp_team_stats.to_frame().T
#                 else:
#                     opp_team_stats_df = opp_team_stats
#
#                 if isinstance(team_misc_stats, pd.Series):
#                     team_misc_stats_df = team_misc_stats.to_frame().T
#                 else:
#                     team_misc_stats_df = team_misc_stats
#
#                 # drop unwanted cols from the data
#                 opp_team_stats_df = opp_team_stats_df.drop(['OPP_G', 'OPP_MP'], axis=1, errors='ignore')
#                 team_misc_stats_df = team_misc_stats_df.drop(['Arena', 'Attendance', 'eFG%', 'TOV%', 'FT/FGA'], axis=1,
#                                                              errors='ignore')
#
#                 merged = pd.concat(
#                     [team_stats_df, team_misc_stats_df, opp_team_stats_df.add_prefix("opp_")],
#                     axis=1
#                 )
#
#                 merged["team"] = team
#                 merged["season"] = season
#                 nba_teams_data_season.append(merged)
#
#             except Exception as e:
#                 print(f"error occurred when scraping data for {team} in {season}: {e}")
#                 continue
#
#         if nba_teams_data_season:
#             nba_teams_data = pd.concat(nba_teams_data_season, ignore_index=True)
#
#             # push to the database for each season
#             nba_teams_data.to_sql(
#                 f"team_data_{season}",
#                 conn,
#                 if_exists='replace',
#                 index=False,
#                 method='multi'
#             )
#             print(f"Inserted {len(nba_teams_data)} rows for season {season}")
#
#     conn.close()
#     print("all seasons inserted successfully")


# def get_player_list(season):
#     # to get all players from each season to compute stats: iterate through team list and pull roster
#     teams_list = ['ATL', 'BOS', 'BRK', 'CHO', 'CHI', 'CLE', 'DAL', 'DEN',
#                   'DET', 'GSW', 'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA',
#                   'MIL', 'MIN', 'NOP', 'NYK', 'OKC', 'ORL', 'PHI', 'PHO',
#                   'POR', 'SAC', 'SAS', 'TOR', 'UTA', 'WAS']
#
#     # get the list of players for each year
#     all_players = []
#     for team in teams_list:
#         try:
#             sr = get_roster(team, season_end_year=season)
#             if 'PLAYER' in sr.columns:
#                 all_players.extend(sr['PLAYER'].tolist())
#                 if team == 'ATL':
#                     print(f"Sample names from {team}: {sr['PLAYER'].head().tolist()}")
#         except Exception as e:
#             print(f"error fetching roster for {team} at season {season}: {e}")
#             continue
#
#     # remove instances where players were traded
#     all_players_unique = list(set(all_players))
#     print(f"Found {len(all_players_unique)} unique players for {season}")
#     return all_players_unique
#
#
# def scrape_player_data(start: int = 2015, end: int = 2025):
#     conn = sqlite3.connect('nba_data.db')
#
#     # record unique players when iterating and getting career stats
#     processed_players = set()
#
#     for season in range(start, end + 1):
#         # get list of players for each season
#         players_list = get_player_list(season=season)
#         player_stats = []
#
#         # get stats for each player
#         for player in players_list:
#             if player in processed_players:
#                 print(f"Skipping {player} - already processed")
#                 continue
#
#             try:
#                 # get dataframe of player stats per year
#                 player_stats_df = get_stats(player, stat_type="PER_GAME", playoffs=True, career=False)
#
#                 if player_stats_df is not None and not player_stats_df.empty:
#                     # remove league column from df
#                     player_stats_df = player_stats_df.drop('Lg', axis=1, errors='ignore')
#                     player_stats_df['PLAYER'] = player
#                     player_stats.append(player_stats_df)
#                     processed_players.add(player)
#                     print(f"Successfully scraped data for player {player}")
#                 # time.sleep(3)
#             except Exception as e:
#                 print(f"error fetching player data for {player}: {e}")
#                 processed_players.add(player)
#                 continue
#
#         # batch insertion
#         if player_stats:
#             player_stats_combined = pd.concat(player_stats, ignore_index=True)
#             player_stats_combined.to_sql("player_stats", conn, if_exists="append", index=False)
#             print(f"inserted {len(player_stats_combined)} player data for {season}")
#
#     conn.close()
#     print(f"all player data entered successfully!")

# since the datascraper is currently not working as bball reference has changed table structure, load from a big csv
def load_standings():
    """need w/l records and percentages"""
    try:
        conn = sqlite3.connect('nba_data.db')
        all_standings = pd.read_csv('data/all_team_standings.csv')

        all_standings['season'] = 2015 + (all_standings.index // 30)

        all_standings = all_standings.rename(columns={'W': 'west', 'E': 'east'})

        all_standings['Team'] = all_standings['Team'].str.replace('[*#@]', '', regex=True)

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
        all_team_pg_data['season'] = 2015 + (all_team_pg_data.index // 30)

        # strip unneeded chars
        all_team_pg_data['Team'] = all_team_pg_data['Team'].str.replace('[*#@]', '', regex=True)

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
        all_team_adv_data['season'] = 2015 + (all_team_adv_data.index // 30)

        # strip unneeded chars
        all_team_adv_data['Team'] = all_team_adv_data['Team'].str.replace('[*#@]', '', regex=True)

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
        all_team_total_data['season'] = 2015 + (all_team_total_data.index // 30)

        # strip unneeded chars
        all_team_total_data['Team'] = all_team_total_data['Team'].str.replace('[*#@]', '', regex=True)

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
        all_opp_stat_totals['season'] = 2015 + (all_opp_stat_totals.index // 30)

        # strip unneeded chars
        all_opp_stat_totals['Team'] = all_opp_stat_totals['Team'].str.replace('[*#@]', '', regex=True)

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
        all_player_data['season'] = 2015 + (all_player_data.index // 30)

        # Drop unwanted columns
        all_player_data = all_player_data.drop(['Awards', 'Player-addition'], axis=1, errors='ignore')

        # strip unneeded chars
        all_player_data['Team'] = all_player_data['Team'].str.replace('[*#@]', '', regex=True)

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
        all_player_advanced['season'] = 2015 + (all_player_advanced.index // 30)

        # Drop unwanted columns
        all_player_advanced = all_player_advanced.drop('Awards', axis=1, errors='ignore')

        # strip unneeded chars
        all_player_advanced['Team'] = all_player_advanced['Team'].str.replace('[*#@]', '', regex=True)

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
        all_player_stat_totals['season'] = 2015 + (all_player_stat_totals.index // 30)

        # Drop unwanted columns
        all_player_stat_totals = all_player_stat_totals.drop('Awards', axis=1, errors='ignore')

        # strip unneeded chars
        all_player_stat_totals['Team'] = all_player_stat_totals['Team'].str.replace('[*#@]', '', regex=True)

        # rename cols to lower
        all_player_stat_totals.columns = all_player_stat_totals.columns.str.lower()

        # Load into database
        all_player_stat_totals.to_sql('player_stat_totals', conn, if_exists='replace', index=False)

        print(f"Successfully loaded {len(all_player_stat_totals)} rows into player_stat_totals table")
    except Exception as e:
        print(f"Error inserting data: {e}")


# simple method to drop the old name
# def drop_incorrect():
#     try:
#         conn = sqlite3.connect('nba_data.db')
#         cur = conn.cursor()
#         cur.execute("""
#             DROP TABLE "all_opp_team_totals.csv";
#         """)
#         print(f"successfully dropped!")
#     except sqlite3.OperationalError as se:
#         print(f"sqlite operation failed: {se}")
#     except Exception as e:
#         print(f"error: {e}")




def main():
    start = 2015
    end = 2025

    # Check what's already in the database
    conn = sqlite3.connect('nba_data.db')
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    existing_tables = [table[0] for table in cursor.fetchall()]

    if 'player_stats' in existing_tables:
        cursor.execute("SELECT COUNT(DISTINCT PLAYER) FROM player_stats;")
        unique_players = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM player_stats;")
        total_rows = cursor.fetchone()[0]
        print(f"Player stats: {unique_players} unique players, {total_rows} total rows")
    else:
        print("No player_stats table found yet")

    conn.close()
    # #
    # # # Determine which seasons to scrape
    # team_seasons_done = [int(t.replace('team_data_', '')) for t in existing_tables if t.startswith('team_data_')]
    #
    # print(f"Existing tables: {existing_tables}")
    # print(f"Team seasons already scraped: {sorted(team_seasons_done)}")

    # standings
    load_standings()

    # team data
    load_team_data()
    load_team_adv_data()
    load_team_totals()
    load_team_opp_totals()

    # player data
    load_player_data()
    load_player_adv_data()
    load_player_stat_totals()
    load_team_opp_totals()
    # drop_incorrect()
    # conn = sqlite3.connect('nba_data.db')
    # cur = conn.cursor()
    # cur.execute("SELECT * FROM player_advanced LIMIT 5;")
    # rows = cur.fetchall()
    # for row in rows:
    #     print(row)


if __name__ == "__main__":
    main()