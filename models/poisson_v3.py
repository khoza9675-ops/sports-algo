#!/usr/bin/env python3
"""
Soccer Betting Model v3 (Clean Rewrite)

Models:
- AdvancedPoissonModel (main engine)

Markets:
- 1X2
- Over / Under 2.5
- BTTS

Metrics:
- Probabilities
- Expected Value (EV)
- Fractional Kelly
- Variance
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson
from typing import Dict


class AdvancedPoissonModel:
    def __init__(
        self,
        league_home_avg: float = 1.5,
        league_away_avg: float = 1.2,
        home_advantage: float = 0.3,
        max_goals: int = 10,
        kelly_fraction: float = 0.25
    ):
        self.league_home_avg = league_home_avg
        self.league_away_avg = league_away_avg
        self.home_advantage = home_advantage
        self.max_goals = max_goals
        self.kelly_fraction = kelly_fraction

    # -----------------------------
    # Expected goals
    # -----------------------------
    def expected_goals(self, home_avg, away_avg, home_concede, away_concede):
        home_attack = home_avg / self.league_home_avg
        away_attack = away_avg / self.league_away_avg
        home_def = home_concede / self.league_home_avg
        away_def = away_concede / self.league_away_avg

        lambda_home = self.league_home_avg * home_attack * away_def + self.home_advantage
        lambda_away = self.league_away_avg * away_attack * home_def - self.home_advantage / 2

        lambda_home = np.clip(lambda_home, 0.3, 5.0)
        lambda_away = np.clip(lambda_away, 0.3, 5.0)

        return lambda_home, lambda_away

    # -----------------------------
    # Probability matrix
    # -----------------------------
    def probability_matrix(self, lambda_home, lambda_away):
        matrix = np.zeros((self.max_goals + 1, self.max_goals + 1))

        for i in range(self.max_goals + 1):
            for j in range(self.max_goals + 1):
                matrix[i, j] = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)

        return matrix / matrix.sum()

    # -----------------------------
    # Market probabilities
    # -----------------------------
    def prob_1x2(self, matrix):
        home = np.sum(np.tril(matrix, -1))
        draw = np.sum(np.diag(matrix))
        away = np.sum(np.triu(matrix, 1))
        return home, draw, away

    def prob_over_under(self, matrix, line=2.5):
        over = sum(
            matrix[i, j]
            for i in range(self.max_goals + 1)
            for j in range(self.max_goals + 1)
            if i + j > line
        )
        return over, 1 - over

    def prob_btts(self, matrix):
        yes = sum(
            matrix[i, j]
            for i in range(1, self.max_goals + 1)
            for j in range(1, self.max_goals + 1)
        )
        return yes, 1 - yes

    # -----------------------------
    # Betting math
    # -----------------------------
    @staticmethod
    def expected_value(prob, odds):
        if odds <= 1:
            return -1.0
        return prob * (odds - 1) - (1 - prob)

    def kelly(self, prob, odds):
        if odds <= 1:
            return 0.0
        b = odds - 1
        k = (prob * (b + 1) - 1) / b
        return max(k, 0) * self.kelly_fraction

    # -----------------------------
    # Variance (risk proxy)
    # -----------------------------
    @staticmethod
    def variance(values):
        return float(np.var(values))

    # -----------------------------
    # Full match analysis
    # -----------------------------
    def analyze_match(self, row: Dict):
        λ_home, λ_away = self.expected_goals(
            row["home_avg"],
            row["away_avg"],
            row["home_concede"],
            row["away_concede"],
        )

        matrix = self.probability_matrix(λ_home, λ_away)

        p_home, p_draw, p_away = self.prob_1x2(matrix)
        p_over, p_under = self.prob_over_under(matrix)
        p_btts_yes, p_btts_no = self.prob_btts(matrix)

        return {
            "match": f"{row['home']} vs {row['away']}",
            "xG_home": λ_home,
            "xG_away": λ_away,

            # probabilities
            "p_home": p_home,
            "p_draw": p_draw,
            "p_away": p_away,
            "p_over": p_over,
            "p_under": p_under,
            "p_btts_yes": p_btts_yes,
            "p_btts_no": p_btts_no,

            # EVs
            "ev_home": self.expected_value(p_home, row["odds_h"]),
            "ev_draw": self.expected_value(p_draw, row["odds_d"]),
            "ev_away": self.expected_value(p_away, row["odds_a"]),
            "ev_over": self.expected_value(p_over, row["odds_over"]),
            "ev_under": self.expected_value(p_under, row["odds_under"]),
            "ev_btts_yes": self.expected_value(p_btts_yes, row["odds_btts_yes"]),
            "ev_btts_no": self.expected_value(p_btts_no, row["odds_btts_no"]),

            # Kelly sizing
            "kelly_home": self.kelly(p_home, row["odds_h"]),
            "kelly_draw": self.kelly(p_draw, row["odds_d"]),
            "kelly_away": self.kelly(p_away, row["odds_a"]),
            "kelly_over": self.kelly(p_over, row["odds_over"]),
            "kelly_under": self.kelly(p_under, row["odds_under"]),
            "kelly_btts_yes": self.kelly(p_btts_yes, row["odds_btts_yes"]),
            "kelly_btts_no": self.kelly(p_btts_no, row["odds_btts_no"]),
        }

