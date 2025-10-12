#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# this is a random forest machine learning project on the the last 2 nba seasons prior to the current 2024-2025 season. This project aims to predict a winner based on the defensive rating, offensive rating, playoff seeding, overall record, and total win shares.

# In[ ]:


# import statements

import pandas as pd
import sklearn
import numpy as mp
import matplotlib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

from google.colab import drive
drive.mount('/content/drive')


# 

# In[ ]:


# check google mount

import os

# List contents of MyDrive
print("Contents of MyDrive:")
print(os.listdir('/content/drive/MyDrive'))

# Check if your folder exists and list its contents
folder_path = '/content/drive/MyDrive/nba_project_data'
if os.path.exists(folder_path):
    print(f"\nContents of {folder_path}:")
    print(os.listdir(folder_path))
else:
    print(f"\nFolder {folder_path} not found")


# In[ ]:


#load csv (from basketball reference)
df_2023 = pd.read_csv('/content/drive/MyDrive/nba_project_data/2022-2023-nba-data-current.csv')
df_2024 = pd.read_csv('/content/drive/MyDrive/nba_project_data/2023-2024-nba-data-current.csv')
df_2025 = pd.read_csv('/content/drive/MyDrive/nba_project_data/2024-2025-nba-data-current.csv')

# load team efficiency csv
te_2023 = pd.read_csv('/content/drive/MyDrive/nba_project_data/2022-2023-Hollinger-Efficiency.csv')
te_2024 = pd.read_csv('/content/drive/MyDrive/nba_project_data/2023-2024-Hollinger-Efficiency.csv')
te_2025 = pd.read_csv('/content/drive/MyDrive/nba_project_data/2024-2025-Hollinger-Efficiency.csv')

# convert all labels to lower
df_2023.columns = df_2023.columns.str.lower()
df_2024.columns = df_2024.columns.str.lower()
df_2025.columns = df_2025.columns.str.lower()
te_2023.columns = te_2023.columns.str.lower()
te_2024.columns = te_2024.columns.str.lower()
te_2025.columns = te_2025.columns.str.lower()

print(df_2023.head())
print(df_2024.head())
print(df_2025.head())
print(te_2023.head())
print(te_2024.head())
print(te_2025.head())


# In[ ]:


# data cleaning

df = [df_2023, df_2024, df_2025]
te = [te_2023, te_2024, te_2025]

dropped_cols_df = lower_list = ['rk', 'a', 'c', 'se', 'nw', 'p', 'sw', 'oct', 'nov', 'dec', 'jan', 'feb', 'mar', 'apr']
dropped_cols_te = ['rk']

for i in range(len(df)):
  data = df[i]
  for col in dropped_cols_df:
    if col in data.columns:
      data.drop(col, axis=1, inplace=True)
  df[i] = data

for i in range(len(te)):
  data_te = te[i]
  for col in dropped_cols_te:
    if col in data_te.columns:
      data_te.drop(col, axis=1, inplace=True)
  te[i] = data_te

print(df[0].head())
print(te[0].head())


# In[ ]:


# add a playoff wins col for df
for data in df_2023:
  po_wins_2023 = [1, 11, 7, 16, 1, 2, 3, 6, 0, 6, 6, 1, 13, 8, 1, 0, 2] + [0] * 13
  df_2023['playoff wins'] = po_wins_2023

for data in df_2024:
  po_wins_2024 = [16, 7, 6, 9, 2, 13, 7, 2, 0, 0, 5, 8, 1, 3, 2, 1] + [0] * 14
  df_2024['playoff wins'] = po_wins_2024

for data in df_2025:
  po_wins_2025 = [0] * len(df_2025)
  df_2025['playoff wins'] = po_wins_2025

for data in te_2023:
  po_wins_2023 = [1, 11, 7, 16, 1, 2, 3, 6, 0, 6, 6, 1, 13, 8, 1, 0, 2] + [0] * 13
  te_2023['playoff wins'] = po_wins_2023

for data in te_2024:
  po_wins_2024 = [16, 7, 6, 9, 2, 13, 7, 2, 0, 0, 5, 8, 1, 3, 2, 1] + [0] * 14
  te_2024['playoff wins'] = po_wins_2024

for data in te_2025:
  po_wins_2025 = [0] * len(te_2025)
  te_2025['playoff wins'] = po_wins_2025

# note, this implemntation works because we only have 3 years. This will need to get fixed later after adding mroe data

# print(df_2023)
print(te_2025)



# feature engineering section

# In[42]:


# te_2023.head()
# df_2023.head()

# feature engineering

all_datasets = [df_2023, df_2024, df_2025, te_2023, te_2024, te_2025]
df_data = [df_2023, df_2024, df_2025]
te_data = [te_2023, te_2024, te_2025]

# add champion columns
def add_champion_col(data):
  for i, data, in enumerate(te_data):
    data['champion'] = 0 * len(data)
    if i == 0:
      data.loc[data['team'] == 'Denver Nuggets', 'champion'] = 1
    elif i == 1:
      data.loc[data['team'] == 'Boston Celtics', 'champion'] = 1





# net rating = difference in off rtg - def rtg
def create_net_rating(data):
  # create net rating stat
  te_data = [te_2023, te_2024, te_2025]
  for i, data in enumerate(te_data):
    data['net rating'] = data['off eff'] - data['def eff']
    te_data[i] = data

  for i, data in enumerate(te_data):
    data['off eff'] = data['off eff'].rank(ascending = False)
    data['def eff'] = data['def eff'].rank(ascending = False)
    data['net rating'] = data['net rating'].rank(ascending = False)
    te_data[i] = data


def create_experience_factor(data):
  # create the experience factor for teams (dictionary of teams: 'champion': [teams])
  # store vals as lists since multiple teams
  playoffs_2023_results = {
    'champion': ['Denver Nuggets'],
    'finals': ['Miami Heat'],  # Only Finals runner-up, not champion
    'conf finals': ['Los Angeles Lakers', 'Boston Celtics'],  # Only conf finals losers
    'round 2': ['New York Knicks', 'Philadelphia 76ers', 'Phoenix Suns', 'Golden State Warriors'],  # Only round 2 losers
    'round 1': ['Memphis Grizzlies', 'Sacramento Kings', 'Los Angeles Clippers', 'Minnesota Timberwolves']  # Only round 1 losers
  }

  playoffs_2024_results = {
      'champion': ['Boston Celtics'],
      'finals': ['Dallas Mavericks'],  # Add this - Finals runner-up
      'conf finals': ['Indiana Pacers', 'Minnesota Timberwolves'],  # Only conf finals losers
      'round 2': ['Oklahoma City Thunder', 'Denver Nuggets', 'Cleveland Cavaliers', 'New York Knicks'],  # Only round 2 losers
      'round 1': ['Miami Heat', 'Orlando Magic', 'Milwaukee Bucks', 'Philadelphia 76ers', 'New Orleans Pelicans', 'Los Angeles Clippers', 'Phoenix Suns', 'Los Angeles Lakers']  # Only round 1 losers
  }

  season_mapping = {
    0: 2023, # df_2023
    1: 2024, # df_2024
    2: 2025, # df_2025
    3: 2023, # te_2023
    4: 2024, # te_2024
    5: 2025 # te_2025
  }

  for i, data in enumerate(all_datasets):
    data['experience'] = [0] * len(data)
    current_season = season_mapping[i]

    if current_season == 2023:
      for team in playoffs_2023_results['champion']:
        data.loc[data['team'] == team, 'experience'] = 5
      for team in playoffs_2023_results['conf finals']:
        data.loc[data['team'] == team, 'experience'] = 4
      for team in playoffs_2023_results['conf finals']:
        data.loc[data['team'] == team, 'experience'] = 3
      for team in playoffs_2023_results['round 2']:
        data.loc[data['team'] == team, 'experience'] = 2
      for team in playoffs_2023_results['round 1']:
        data.loc[data['team'] == team, 'experience'] = 1

    elif current_season == 2024:
      for team in playoffs_2024_results['champion']:
        data.loc[data['team'] == team, 'experience'] = 5
      for team in playoffs_2024_results['conf finals']:
        data.loc[data['team'] == team, 'experience'] = 4
      for team in playoffs_2024_results['conf finals']:
        data.loc[data['team'] == team, 'experience'] = 3
      for team in playoffs_2024_results['round 2']:
        data.loc[data['team'] == team, 'experience'] = 2
      for team in playoffs_2024_results['round 1']:
        data.loc[data['team'] == team, 'experience'] = 1

    all_datasets[i] = data

# define wins loss percentage (all teams since 1980 have had win % of at least .600 via https://medium.com/the-press-box/what-metrics-determine-an-nba-championship-team-2418d8d7009f)
def wins_loss_percentage(data):
  for i, data in enumerate(df_data):
    # define new columns wins
    if i == 0:
      data['wins'] = [58, 57, 54, 53, 51, 51, 48, 47, 45, 45, 44, 44, 44, 43, 42, 42, 41, 41, 40, 40, 38, 37, 35, 35, 34, 33, 27, 22, 22, 17]
      data['losses'] = [24, 25, 28, 29, 31, 31, 34, 35, 37, 37, 38, 38, 38, 39, 39, 41, 41, 42, 42, 43, 43, 44, 44, 44, 48, 49, 49, 55, 60, 65]
      data['win %'] = data['wins'] / (data['wins'] + data['losses'])
      data['historic win % threshold?'] = (data['win %'] > 0.600).astype(int)
    elif i == 1:
      data['wins'] = [64, 57, 57, 56, 51, 50, 50, 49, 49, 49, 48, 47, 47, 47, 47, 46, 46, 46, 41, 39, 36, 32, 31, 27, 25, 22, 21, 21, 15, 14]
      data['losses'] = [18, 25, 25, 26, 31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 35, 36, 36, 41, 43, 46, 50, 51, 55, 57, 60, 61, 61, 67, 68]
      data['win %'] = data['wins'] / (data['wins'] + data['losses'])
      data['historic win % threshold?'] = (data['win %'] > 0.600).astype(int)
    elif i == 2:
      data['wins'] = [68, 64, 61, 52, 51, 50, 50, 50, 50, 49, 48, 48, 48, 44, 41, 40, 40, 39, 39, 37, 36, 36, 34, 30, 26, 24, 21, 19, 18, 17]
      data['losses'] = [14, 18, 21, 30, 31, 32, 32, 32, 32, 33, 34, 34, 34, 38, 41, 42, 42, 43, 43, 45, 46, 46, 48, 52, 56, 58, 61, 63, 64, 65]
      data['win %'] = data['wins'] / (data['wins'] + data['losses'])
      data['historic win % threshold?'] = (data['win %'] > 0.600).astype(int)
    df_data[i] = data

def top_seed(data):
  for i, data in enumerate(df_data):
    data['top seed?'] = (data['seed'] <= 3).astype(int)
    all_datasets[i] = data




add_champion_col(te_data)
create_net_rating(all_datasets)
create_experience_factor(all_datasets)
wins_loss_percentage(df_data)
top_seed(df_data)




print(df_2023.head())
print(te_2023.head())
# print(df_2024.head())
print(te_2024.head())
# # print(df_2025.head()) # nothing will show up for 2024-2025 (most current season) as we will only get data for fuly completed seasons (season still in progress)
# print(te_2025.head())


# set up random forest classifier

# In[72]:


# combine data sets for df, te for each year
df1 = pd.DataFrame(df_2023)
df2 = pd.DataFrame(df_2024)
te1 = pd.DataFrame(te_2023)
te2 = pd.DataFrame(te_2024)

te1.drop(['playoff wins', 'experience', 'team'], axis=1, inplace=True)
te2.drop(['playoff wins', 'experience', 'team'], axis=1, inplace=True)

merged_df1 = pd.concat([df1, te1], axis=1)
merged_df2 = pd.concat([df2, te2], axis=1)
# change col name for dreb in merge 2: drr -> dreb
merged_df2.rename(columns={'drr': 'dreb'}, inplace=True)
# drop team names col (cant use string in random forest)
merged_df1.drop(['team', 'overall', 'home', 'road', 'e', 'w', 'pre', 'post', '≤3', '≥10'], axis=1, inplace=True)
merged_df2.drop(['team', 'overall', 'home', 'road', 'e', 'w', 'pre', 'post', '≤3', '≥10'], axis=1, inplace=True)
print("Merged df cols: ", merged_df1.columns.tolist())
print("Merged df cols: ", merged_df2.columns.tolist())

display(merged_df1)
display(merged_df2)

feature_cols = ['seed', 'playoff wins', 'experience', 'wins', 'losses', 'win %', 'historic win % threshold?', 'top seed?', 'pace', 'ast', 'to', 'orr', 'dreb', 'rebr', 'eff fg%', 'ts%', 'off eff', 'def eff', 'net rating']

# set up train test split
combined_train = pd.concat([merged_df1, merged_df2], ignore_index=True)
X_combined = combined_train[feature_cols]
y_combined = combined_train['champion']

rf_combined = RandomForestClassifier(
    n_estimators=300,  # More trees with more data
    max_depth=10,
    min_samples_split=4,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

rf_combined.fit(X_combined, y_combined)

feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_combined.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 15 Championship Predictors:")
for i, (_, row) in enumerate(feature_importance.head(15).iterrows(), 1):
    print(f"{i:2d}. {row['feature']:<20}: {row['importance']:.4f}")

# Step 4: 2025 Championship Prediction
print("\n" + "="*50)
print("2025 CHAMPIONSHIP PREDICTIONS")
print("="*50)

# setup 2025 nba data
df3 = pd.DataFrame(df_2025)
te3 = pd.DataFrame(te_2025)
te3.drop(['playoff wins', 'experience', 'team'], axis=1, inplace=True)
merged_df3 = pd.concat([df3, te3], axis=1)
merged_df3.rename(columns={'drr': 'dreb'}, inplace=True)
team_names_2025 = merged_df3['team'].copy()  # Save team names before dropping
merged_df3.drop(['team', 'overall', 'home', 'road', 'e', 'w', 'pre', 'post', '≤3', '≥10'], axis=1, inplace=True)
display(merged_df3)
print("Merged df cols: ", merged_df2.columns.tolist())

print("Model was trained on these features:")
print(feature_cols)
print(f"Number of training features: {len(feature_cols)}")

print("\n2025 data has these columns:")
print(merged_df3.columns.tolist())
print(f"Number of 2025 columns: {len(merged_df3.columns)}")

print("\nChecking if all training features exist in 2025 data:")
missing_in_2025 = []
for feature in feature_cols:
    if feature in merged_df3.columns:
        print(f"✓ {feature}")
    else:
        print(f"✗ {feature} - MISSING!")
        missing_in_2025.append(feature)
print(f"\nMissing features: {missing_in_2025}")

# setup rpediction for 2025
X_2025 = merged_df3[feature_cols].astype(float)
X_2025 = merged_df3[feature_cols]
probs_2025_combined = rf_combined.predict_proba(X_2025)





# Fixed predictions dataframe:
predictions_2025 = pd.DataFrame({
    'team': team_names_2025,                    # Add team names back
    'prob_combined': probs_2025_combined[:, 1],
}).sort_values('prob_combined', ascending=False)  # Fix: sort by 'prob_combined', not 'prob_average'

print("2025 NBA Championship Predictions:")
print(predictions_2025.head(10))

