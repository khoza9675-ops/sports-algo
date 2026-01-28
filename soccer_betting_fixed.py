#!/usr/bin/env python3
"""
Soccer Betting Model - FIXED VERSION with Home Advantage (Cleaned & Ready)
"""
import numpy as np
from scipy.stats import poisson

class FixedPoissonModel:
    def __init__(self, league_home=1.5, league_away=1.2, home_adv=0.3, max_goals=10):
        self.league_avg_home = league_home
        self.league_avg_away = league_away
        self.home_advantage = home_adv
        self.max_goals = max_goals

    def analyze_match(self, home_avg, away_avg, home_concede, away_concede,
                      odds_h, odds_d, odds_a):
        """Calculate probabilities, EVs, and Kelly stakes for a match."""
        # Expected goals with home advantage
        lambda_home = self.league_avg_home * (home_avg / self.league_avg_home) * (away_concede / self.league_avg_away) + self.home_advantage
        lambda_away = self.league_avg_away * (away_avg / self.league_avg_away) * (home_concede / self.league_avg_home) - 0.15

        lambda_home = max(lambda_home, 0.5)
        lambda_away = max(lambda_away, 0.5)

        # Generate Poisson probability matrix
        prob_matrix = np.zeros((self.max_goals + 1, self.max_goals + 1))
        for i in range(self.max_goals + 1):
            for j in range(self.max_goals + 1):
                prob_matrix[i, j] = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)

        home_win = np.sum(np.tril(prob_matrix, -1))
        draw = np.sum(np.diag(prob_matrix))
        away_win = np.sum(np.triu(prob_matrix, 1))

        # Normalize probabilities
        total = home_win + draw + away_win
        if total > 0:
            home_win /= total
            draw /= total
            away_win /= total

        # Calculate Expected Values
        ev_home = home_win * (odds_h - 1) - (1 - home_win)
        ev_draw = draw * (odds_d - 1) - (1 - draw)
        ev_away = away_win * (odds_a - 1) - (1 - away_win)

        # Kelly stake function
        def kelly(p, odds):
            if odds <= 1: 
                return 0
            return max((p * (odds - 1) - (1 - p)) / (odds - 1), 0) * 0.25  # Quarter Kelly

        return {
            'lambda_home': lambda_home,
            'lambda_away': lambda_away,
            'home_prob': home_win,
            'draw_prob': draw,
            'away_prob': away_win,
            'ev_home': ev_home,
            'ev_draw': ev_draw,
            'ev_away': ev_away,
            'kelly_home': kelly(home_win, odds_h),
            'kelly_draw': kelly(draw, odds_d),
            'kelly_away': kelly(away_win, odds_a)
        }

def main():
    print("⚽ FIXED MODEL with Home Advantage")
    print("=" * 70)

    # Matches data
    matches = [
        {'home': 'Real Madrid', 'away': 'Benfica', 'home_avg': 1.8, 'home_concede': 0.8, 'away_avg': 1.4, 'away_concede': 1.0, 'odds_h': 1.55, 'odds_d': 4.20, 'odds_a': 6.00},
        {'home': 'Arsenal', 'away': 'Kairat Almaty', 'home_avg': 1.7, 'home_concede': 0.9, 'away_avg': 1.1, 'away_concede': 1.3, 'odds_h': 1.30, 'odds_d': 5.50, 'odds_a': 10.00},
        {'home': 'Man City', 'away': 'Galatasaray', 'home_avg': 2.0, 'home_concede': 0.7, 'away_avg': 1.3, 'away_concede': 1.2, 'odds_h': 1.25, 'odds_d': 6.00, 'odds_a': 12.00},
        {'home': 'Liverpool', 'away': 'Qarabag', 'home_avg': 1.9, 'home_concede': 0.8, 'away_avg': 1.0, 'away_concede': 1.5, 'odds_h': 1.20, 'odds_d': 6.50, 'odds_a': 15.00},
        {'home': 'Juventus', 'away': 'Monaco', 'home_avg': 1.5, 'home_concede': 0.9, 'away_avg': 1.4, 'away_concede': 1.1, 'odds_h': 1.80, 'odds_d': 3.60, 'odds_a': 4.50},
        {'home': 'Chelsea', 'away': 'Napoli', 'home_avg': 1.6, 'home_concede': 1.0, 'away_avg': 1.5, 'away_concede': 1.0, 'odds_h': 2.10, 'odds_d': 3.40, 'odds_a': 3.50},
        {'home': 'PSG', 'away': 'Newcastle', 'home_avg': 1.8, 'home_concede': 0.9, 'away_avg': 1.4, 'away_concede': 1.0, 'odds_h': 1.70, 'odds_d': 3.80, 'odds_a': 4.80},
        {'home': 'Union SG', 'away': 'Atlanta', 'home_avg': 1.5, 'home_concede': 1.1, 'away_avg': 1.6, 'away_concede': 1.0, 'odds_h': 2.50, 'odds_d': 3.30, 'odds_a': 2.80},
        {'home': 'PSV', 'away': 'Bayern', 'home_avg': 1.7, 'home_concede': 1.0, 'away_avg': 2.0, 'away_concede': 0.8, 'odds_h': 4.00, 'odds_d': 3.75, 'odds_a': 1.85}
    ]

    model = FixedPoissonModel()

    for i, match in enumerate(matches, 1):
        result = model.analyze_match(
            match['home_avg'], match['away_avg'],
            match['home_concede'], match['away_concede'],
            match['odds_h'], match['odds_d'], match['odds_a']
        )

        print(f"\n{i}. {match['home']} vs {match['away']}")
        print(f"   Expected Goals: {result['lambda_home']:.1f} - {result['lambda_away']:.1f}")
        print(f"   Probabilities: Home {result['home_prob']:.1%}, Draw {result['draw_prob']:.1%}, Away {result['away_prob']:.1%}")
        print(f"   EV: Home {result['ev_home']:.3f}, Draw {result['ev_draw']:.3f}, Away {result['ev_away']:.3f}")

        # Recommended bets
        bets = []
        if result['ev_home'] > 0 and result['kelly_home'] > 0.01:
            bets.append(('HOME', match['odds_h'], result['ev_home'], result['kelly_home']))
        if result['ev_draw'] > 0 and result['kelly_draw'] > 0.01:
            bets.append(('DRAW', match['odds_d'], result['ev_draw'], result['kelly_draw']))
        if result['ev_away'] > 0 and result['kelly_away'] > 0.01:
            bets.append(('AWAY', match['odds_a'], result['ev_away'], result['kelly_away']))

        if bets:
            print("   ✅ Bets:", end=" ")
            for bet_type, odds, ev, kelly in bets:
                print(f"{bet_type}@{odds:.2f}(EV:+{ev:.3f})", end=" ")
            print()
        else:
            print("   ⚠️  No bets")

    print(f"\n{'='*70}")
    print("🎯 KEY FIXES APPLIED:")
    print("1. Home/Away league averages adjusted")
    print("2. Home advantage applied (+0.3 goals)")
    print("3. Normalized team strength vs league average")
    print("4. Min expected goals = 0.5")

if __name__ == "__main__":
    main()

