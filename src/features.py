"""
Feature engineering for the Olympic medal prediction project.

Author: Danush Kumar Sekar (MSc Big Data and AI, 100008245)

Main rule used everywhere in this file:
    A feature for an athlete at Games in year Y may only use information
    that was already known BEFORE those Games started.
    - "History" features (past medals, country strength) only use years < Y.
    - "Entry list" features (event size, team size, delegation size) use the
      list of who is competing in year Y. This list is published before the
      Games start, so it is not leakage. They never use the Medal column.
"""

import numpy as np
import pandas as pd

# Host city -> NOC code of the host country.
# Special cases: Berlin 1936 and Garmisch 1936 were Germany (GER),
# Munich 1972 was West Germany (FRG), Moskva 1980 was the Soviet Union (URS),
# Sarajevo 1984 was Yugoslavia (YUG).
CITY_TO_HOST_NOC = {
    'Albertville': 'FRA', 'Amsterdam': 'NED', 'Antwerpen': 'BEL', 'Athina': 'GRE',
    'Atlanta': 'USA', 'Barcelona': 'ESP', 'Beijing': 'CHN', 'Berlin': 'GER',
    'Calgary': 'CAN', 'Chamonix': 'FRA', "Cortina d'Ampezzo": 'ITA',
    'Garmisch-Partenkirchen': 'GER', 'Grenoble': 'FRA', 'Helsinki': 'FIN',
    'Innsbruck': 'AUT', 'Lake Placid': 'USA', 'Lillehammer': 'NOR', 'London': 'GBR',
    'Los Angeles': 'USA', 'Melbourne': 'AUS', 'Mexico City': 'MEX', 'Montreal': 'CAN',
    'Moskva': 'URS', 'Munich': 'FRG', 'Nagano': 'JPN', 'Oslo': 'NOR', 'Paris': 'FRA',
    'Rio de Janeiro': 'BRA', 'Roma': 'ITA', 'Salt Lake City': 'USA',
    'Sankt Moritz': 'SUI', 'Sapporo': 'JPN', 'Sarajevo': 'YUG', 'Seoul': 'KOR',
    'Sochi': 'RUS', 'Squaw Valley': 'USA', 'St. Louis': 'USA', 'Stockholm': 'SWE',
    'Sydney': 'AUS', 'Tokyo': 'JPN', 'Torino': 'ITA', 'Vancouver': 'CAN',
}


def clean_data(df):
    """Remove exact duplicates and the Art Competitions, and create the target."""
    df = df.drop_duplicates().copy()
    # Art Competitions (1912-1948) were not sport and have almost no body data.
    df = df[df['Sport'] != 'Art Competitions'].copy()
    df['Medal_Won'] = df['Medal'].notna().astype(int)
    return df.reset_index(drop=True)


def _previous_cumsum(table, group_cols, value_cols):
    """For each group, sum of the values over all EARLIER rows (current row excluded).
    The table must already be sorted by Year inside each group."""
    out = table.copy()
    for col in value_cols:
        out['prev_' + col] = out.groupby(group_cols)[col].cumsum() - out[col]
    return out


def add_athlete_history(df):
    """Past Olympics and past medals of the athlete (only earlier years)."""
    # one row per athlete per year
    per_year = (df.groupby(['ID', 'Year'])
                  .agg(entries=('Medal_Won', 'size'), medals=('Medal_Won', 'sum'))
                  .reset_index()
                  .sort_values(['ID', 'Year']))
    per_year = _previous_cumsum(per_year, ['ID'], ['entries', 'medals'])
    per_year['prev_games'] = per_year.groupby('ID').cumcount()
    df = df.merge(per_year[['ID', 'Year', 'prev_games', 'prev_entries', 'prev_medals']],
                  on=['ID', 'Year'], how='left')

    # past medals of the athlete in the SAME sport
    per_sport = (df.groupby(['ID', 'Sport', 'Year'])
                   .agg(sport_medals=('Medal_Won', 'sum'))
                   .reset_index()
                   .sort_values(['ID', 'Sport', 'Year']))
    per_sport = _previous_cumsum(per_sport, ['ID', 'Sport'], ['sport_medals'])
    df = df.merge(per_sport[['ID', 'Sport', 'Year', 'prev_sport_medals']],
                  on=['ID', 'Sport', 'Year'], how='left')

    df['has_prev_medal'] = (df['prev_medals'] > 0).astype(int)
    return df


def add_country_history(df):
    """Medal rate of the country in earlier Games (same season), overall and in the same sport."""
    # country + season
    t = (df.groupby(['NOC', 'Season', 'Year'])
           .agg(c_entries=('Medal_Won', 'size'), c_medals=('Medal_Won', 'sum'))
           .reset_index()
           .sort_values(['NOC', 'Season', 'Year']))
    t = _previous_cumsum(t, ['NOC', 'Season'], ['c_entries', 'c_medals'])
    t['noc_prev_medal_rate'] = (t['prev_c_medals'] / t['prev_c_entries']).where(t['prev_c_entries'] > 0, 0)
    df = df.merge(t[['NOC', 'Season', 'Year', 'noc_prev_medal_rate']],
                  on=['NOC', 'Season', 'Year'], how='left')

    # country + sport
    s = (df.groupby(['NOC', 'Sport', 'Year'])
           .agg(s_entries=('Medal_Won', 'size'), s_medals=('Medal_Won', 'sum'))
           .reset_index()
           .sort_values(['NOC', 'Sport', 'Year']))
    s = _previous_cumsum(s, ['NOC', 'Sport'], ['s_entries', 's_medals'])
    s['noc_sport_prev_medal_rate'] = (s['prev_s_medals'] / s['prev_s_entries']).where(s['prev_s_entries'] > 0, 0)
    s['noc_sport_prev_medals'] = s['prev_s_medals']
    df = df.merge(s[['NOC', 'Sport', 'Year', 'noc_sport_prev_medal_rate', 'noc_sport_prev_medals']],
                  on=['NOC', 'Sport', 'Year'], how='left')
    return df


TEAM_SPORTS = ['Basketball', 'Football', 'Hockey', 'Ice Hockey', 'Handball', 'Volleyball',
               'Beach Volleyball', 'Water Polo', 'Rugby', 'Rugby Sevens', 'Baseball', 'Softball',
               'Lacrosse', 'Polo', 'Cricket', 'Tug-Of-War', 'Curling', 'Bobsleigh']
TEAM_WORDS = ['Team', 'Relay', 'Doubles', 'Pairs', 'Pair', 'Duet', 'Eights', 'Fours', 'Quadruple',
              'Double Sculls', 'Coxed', 'Coxless', 'Two Person', 'Three Person', 'Two-Man',
              'Four-Man', 'Two Man', 'Synchronized', 'Madison', 'Tandem', 'Multihull', 'Two Person Dinghy',
              'Kayak Doubles', 'Canadian Doubles', 'Kayak Fours', 'Group',
              'Ski Patrol', 'Naval', 'Ton', 'Keelboat', 'Skiff']


def is_team_event(df):
    """Team event = medals are shared by several athletes (football, relays, rowing eights...).
    Decided from the sport and the event name only, never from the results."""
    by_sport = df['Sport'].isin(TEAM_SPORTS)
    by_name = df['Event'].str.contains('|'.join(TEAM_WORDS), case=False, regex=True)
    by_k = df['Event'].str.contains(r'\b[KC]-?[2-4]\b|\bx\s*\d', regex=True)  # K-2, C-4, 4 x 100m
    return by_sport | by_name | by_k


def add_entry_list_features(df):
    """Features from the list of competitors of that Games (known before the Games)."""
    df['event_size'] = df.groupby(['Games', 'Event'])['ID'].transform('size')
    df['n_countries_in_event'] = df.groupby(['Games', 'Event'])['NOC'].transform('nunique')
    df['team_size'] = df.groupby(['Games', 'Event', 'NOC'])['ID'].transform('size')
    df['delegation_size'] = df.groupby(['Games', 'NOC'])['ID'].transform('size')
    # Rough "fair chance": 3 medals shared by the countries in the event
    df['base_medal_chance'] = np.minimum(1.0, 3 / df['n_countries_in_event'])
    df['is_team_event'] = is_team_event(df).astype(int)
    return df


def add_host_feature(df):
    df['is_host'] = (df['City'].map(CITY_TO_HOST_NOC) == df['NOC']).astype(int)
    return df


def add_all_features(df):
    """Run all feature steps. Input must already be cleaned with clean_data()."""
    df = add_athlete_history(df)
    df = add_country_history(df)
    df = add_entry_list_features(df)
    df = add_host_feature(df)
    return df


def impute_body(train, test, cols=('Height', 'Weight', 'Age')):
    """Fill missing Age/Height/Weight with the median of the same Sex + Sport,
    learned ONLY from the training data. Falls back to the Sex median, then the overall median.
    Also adds a flag column telling the model the value was missing, and BMI."""
    train, test = train.copy(), test.copy()
    for col in cols:
        group_median = train.groupby(['Sex', 'Sport'])[col].median()
        sex_median = train.groupby('Sex')[col].median()
        overall = train[col].median()
        for part in (train, test):
            part[col + '_missing'] = part[col].isna().astype(int)
            fill = part.set_index(['Sex', 'Sport']).index.map(group_median.to_dict().get)
            fill = pd.Series(fill, index=part.index, dtype=float)
            fill = fill.fillna(part['Sex'].map(sex_median)).fillna(overall)
            part[col] = part[col].fillna(fill)
    for part in (train, test):
        part['BMI'] = part['Weight'] / (part['Height'] / 100) ** 2
    return train, test
