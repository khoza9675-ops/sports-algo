#!/usr/bin/env python3
"""
Soccer Betting Model
- Advanced Poisson
- EV, Kelly Criterion, Variance/Confidence
- 1X2, Over/Under 2.5, BTTS
- Includes Conservative Betting option
"""

import pandas as pd
import numpy as np
from scipy.stats import poisson
from typing import Dict

class AdvancedPoissonModel:
    def __init__(self, league_home: float = 1.5, league_away: float = 1.2,
                 home_adv: float = 0.3, max_goals: int = 10):
        self.league_avg_home = league_home
        self.league_avg_away = league_away
        self.home_advantage = home_adv
        self.max_goals = max_goals

    def calculate_expected_goals(self, home_avg, away_avg, home_concede, away_concede):
        home_attack = home_avg / self.league_avg_home
        away_defense = away_concede / self.league_avg_away
        away_attack = away_avg / self.league_avg_away
        home_defense = home_concede / self.league_avg_home

        lambda_home = self.league_avg_home * home_attack * away_defense + self.home_advantage
        lambda_away = self.league_avg_away * away_attack * home_defense - (self.home_advantage/2)

        lambda_home = max(min(lambda_home, 5.0), 0.3)
        lambda_away = max(min(lambda_away, 5.0), 0.3)

        return lambda_home, lambda_away

    def generate_probability_matrix(self, lambda_home, lambda_away):
        prob_matrix = np.zeros((self.max_goals+1, self.max_goals+1))
        for i in range(self.max_goals+1):
            for j in range(self.max_goals+1):
                prob_matrix[i,j] = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)
        prob_matrix /= prob_matrix.sum()
        return prob_matrix

    def calculate_1x2_probabilities(self, prob_matrix):
        home = np.sum(np.tril(prob_matrix, -1))
        draw = np.sum(np.diag(prob_matrix))
        away = np.sum(np.triu(prob_matrix, 1))
        return home, draw, away

    def calculate_over_under(self, prob_matrix, threshold=2.5):
        over = np.sum([prob_matrix[i,j] for i in range(self.max_goals+1)
                       for j in range(self.max_goals+1) if i+j>threshold])
        under = 1 - over
        return over, under

    def calculate_btts(self, prob_matrix):
        btts_yes = np.sum([prob_matrix[i,j] for i in range(1,self.max_goals+1)
                           for j in range(1,self.max_goals+1)])
        btts_no = 1 - btts_yes
        return btts_yes, btts_no

    def expected_value(self, prob, odds):
        if odds <= 1: return -1
        return prob * (odds-1) - (1-prob)

    def kelly_criterion(self, prob, odds, fraction=0.25):
        if odds <= 1: return 0.0
        b = odds-1
        kelly_full = (prob*(b+1)-1)/b
        return max(kelly_full,0)*fraction

    def calculate_variance(self, prob_matrix):
        home_var = np.var(np.tril(prob_matrix,-1))
        draw_var = np.var(np.diag(prob_matrix))
        away_var = np.var(np.triu(prob_matrix,1))
        over_var = np.var([prob_matrix[i,j] for i in range(self.max_goals+1)
                           for j in range(self.max_goals+1) if i+j>2.5])
        under_var = np.var([prob_matrix[i,j] for i in range(self.max_goals+1)
                            for j in range(self.max_goals+1) if i+j<=2.5])
        btts_yes_var = np.var([prob_matrix[i,j] for i in range(1,self.max_goals+1)
                               for j in range(1,self.max_goals+1)])
        btts_no_var = np.var([prob_matrix[i,j] for i in range(self.max_goals+1)
                              for j in range(self.max_goals+1) if i==0 or j==0])
        return {
            "home_var": home_var, "draw_var": draw_var, "away_var": away_var,
            "over_var": over_var, "under_var": under_var,
            "btts_yes_var": btts_yes_var, "btts_no_var": btts_no_var
        }

    def analyze_match(self, match_data: Dict):
        lambda_home, lambda_away = self.calculate_expected_goals(
            match_data['home_avg'], match_data['away_avg'],
            match_data['home_concede'], match_data['away_concede']
        )

        prob_matrix = self.generate_probability_matrix(lambda_home, lambda_away)
        home_prob, draw_prob, away_prob = self.calculate_1x2_probabilities(prob_matrix)
        over_prob, under_prob = self.calculate_over_under(prob_matrix)
        btts_yes_prob, btts_no_prob = self.calculate_btts(prob_matrix)

        ev_home = self.expected_value(home_prob, match_data['odds_h'])
        ev_draw = self.expected_value(draw_prob, match_data['odds_d'])
        ev_away = self.expected_value(away_prob, match_data['odds_a'])
        ev_over = self.expected_value(over_prob, match_data['odds_over'])
        ev_under = self.expected_value(under_prob, match_data['odds_under'])
        ev_btts_yes = self.expected_value(btts_yes_prob, match_data['odds_btts_yes'])
        ev_btts_no = self.expected_value(btts_no_prob, match_data['odds_btts_no'])

        kelly_home = self.kelly_criterion(home_prob, match_data['odds_h'])
        kelly_draw = self.kelly_criterion(draw_prob, match_data['odds_d'])
        kelly_away = self.kelly_criterion(away_prob, match_data['odds_a'])
        kelly_over = self.kelly_criterion(over_prob, match_data['odds_over'])
        kelly_under = self.kelly_criterion(under_prob, match_data['odds_under'])
        kelly_btts_yes = self.kelly_criterion(btts_yes_prob, match_data['odds_btts_yes'])
        kelly_btts_no = self.kelly_criterion(btts_no_prob, match_data['odds_btts_no'])

        variance = self.calculate_variance(prob_matrix)

        return {
            "match": f"{match_data['home']} vs {match_data['away']}",
            "expected_goals": (lambda_home, lambda_away),
            "home_prob": home_prob, "draw_prob": draw_prob, "away_prob": away_prob,
            "over_prob": over_prob, "under_prob": under_prob,
            "btts_yes_prob": btts_yes_prob, "btts_no_prob": btts_no_prob,
            "ev_home": ev_home, "ev_draw": ev_draw, "ev_away": ev_away,
            "ev_over": ev_over, "ev_under": ev_under,
            "ev_btts_yes": ev_btts_yes, "ev_btts_no": ev_btts_no,
            "kelly_home": kelly_home, "kelly_draw": kelly_draw, "kelly_away": kelly_away,
            "kelly_over": kelly_over, "kelly_under": kelly_under,
            "kelly_btts_yes": kelly_btts_yes, "kelly_btts_no": kelly_btts_no,
            **variance
        }

# ------------------------ Conservative Betting ------------------------ #

class ConservativeBettingModel(AdvancedPoissonModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_ev_threshold = 0.10      # Only bet if EV > 0.10
        self.max_kelly_fraction = 0.10    # 10% Kelly instead of 25%
        self.min_probability = 0.15       # Minimum 15% probability

    def kelly_criterion(self, probability, odds):
        """Super conservative Kelly"""
        if odds <= 1 or probability < self.min_probability:
            return 0.0

        b = odds - 1
        kelly_full = (probability * (b + 1) - 1) / b
        return max(kelly_full, 0) * self.max_kelly_fraction

    def analyze_match(self, match_data: Dict):
        result = super().analyze_match(match_data)
        # Filter low EV bets
        for market in ['home','draw','away','over','under','btts_yes','btts_no']:
            ev_key = f'ev_{market}'
            kelly_key = f'kelly_{market}'
            if result[ev_key] < self.min_ev_threshold:
                result[kelly_key] = 0.0
        return result

# ------------------------ Sample Data ------------------------ #

def create_sample_data():
    data = {
        'home': ['Real Madrid','Arsenal','Man City','Liverpool','Juventus','Chelsea','PSG','Union SG','PSV'],
        'away': ['Benfica','Kairat Almaty','Galatasaray','Qarabag','Monaco','Napoli','Newcastle','Atlanta','Bayern'],
        'home_avg':[1.8,1.7,2.0,1.9,1.5,1.6,1.8,1.5,1.7],
        'away_avg':[1.4,1.1,1.3,1.0,1.4,1.5,1.4,1.6,2.0],
        'home_concede':[0.8,0.9,0.7,0.8,0.9,1.0,0.9,1.1,1.0],
        'away_concede':[1.0,1.3,1.2,1.5,1.1,1.0,1.0,1.0,0.8],
        'odds_h':[1.55,1.30,1.25,1.20,1.80,2.10,1.70,2.50,4.00],
        'odds_d':[4.20,5.50,6.00,6.50,3.60,3.40,3.80,3.30,3.75],
        'odds_a':[6.00,10.00,12.00,15.00,4.50,3.50,4.80,2.80,1.85],
        'odds_over':[1.70,1.50,1.40,1.30,2.00,2.10,1.90,2.20,2.50],
        'odds_under':[2.10,2.50,2.80,3.30,1.80,1.70,1.90,1.65,1.50],
        'odds_btts_yes':[1.80,1.60,1.50,1.40,1.90,1.80,1.70,1.60,1.70],
        'odds_btts_no':[1.90,2.20,2.40,2.80,1.85,1.90,2.10,2.20,2.05]
    }
    return pd.DataFrame(data)

