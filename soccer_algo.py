import pandas as pd
import numpy as np
from scipy.stats import poisson

# Load matches CSV
df = pd.read_csv('matches.csv')

# League-average goals (for teams with missing history)
LEAGUE_AVG_HOME = 1.2
LEAGUE_AVG_AWAY = 1.0

def poisson_prob(lambda_home, lambda_away, max_goals=10):
    """Generate Poisson probabilities for a match."""
    probs = np.zeros((max_goals+1, max_goals+1))
    for i in range(max_goals+1):
        for j in range(max_goals+1):
            probs[i,j] = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)
    return probs

def expected_value(prob_matrix, odds_home, odds_draw, odds_away):
    """Calculate EV for 1X2 bet."""
    home_win_prob = np.sum(np.tril(prob_matrix, -1))  # home wins
    draw_prob = np.sum(np.diag(prob_matrix))           # draw
    away_win_prob = np.sum(np.triu(prob_matrix, 1))   # away wins

    ev_home = home_win_prob * (odds_home - 1) - (1 - home_win_prob)
    ev_draw = draw_prob * (odds_draw - 1) - (1 - draw_prob)
    ev_away = away_win_prob * (odds_away - 1) - (1 - away_win_prob)

    return ev_home, ev_draw, ev_away

results = []

for index, row in df.iterrows():
    # Use league average if the historical avg is zero
    home_avg = row['home_avg_goals'] if row['home_avg_goals'] > 0 else LEAGUE_AVG_HOME
    away_avg = row['away_avg_goals'] if row['away_avg_goals'] > 0 else LEAGUE_AVG_AWAY
    home_concede = row['home_avg_conceded'] if row['home_avg_conceded'] > 0 else LEAGUE_AVG_AWAY
    away_concede = row['away_avg_conceded'] if row['away_avg_conceded'] > 0 else LEAGUE_AVG_HOME

    # Compute expected goals (λ) for Poisson
    lambda_home = home_avg * away_concede
    lambda_away = away_avg * home_concede

    # Prevent zero λ
    lambda_home = max(lambda_home, 0.1)
    lambda_away = max(lambda_away, 0.1)

    probs = poisson_prob(lambda_home, lambda_away)

    ev_home, ev_draw, ev_away = expected_value(probs, row['odds_home'], row['odds_draw'], row['odds_away'])

    results.append({
        'match': f"{row['home_team']} vs {row['away_team']}",
        'EV_Home': round(ev_home,3),
        'EV_Draw': round(ev_draw,3),
        'EV_Away': round(ev_away,3)
    })

# Convert results to DataFrame and print
ev_df = pd.DataFrame(results)
print(ev_df)

