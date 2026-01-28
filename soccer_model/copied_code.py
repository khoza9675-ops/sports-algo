#!/usr/bin/env python3
"""
HIGH-PROBABILITY SOCCER BETTING MODEL v3.0
- Poisson Distribution
- 1X2, Over/Under 2.5, Both Teams To Score
- Expected Value & Kelly Criterion
- Conservative Betting Option
"""

import pandas as pd
import numpy as np
from scipy.stats import poisson
from typing import Dict, Tuple
import argparse

# ===============================
# Advanced Poisson Model
# ===============================
class AdvancedPoissonModel:
    """Complete soccer match prediction model with multiple betting markets"""
    
    def __init__(self, league_home: float = 1.5, league_away: float = 1.2, 
                 home_adv: float = 0.3, max_goals: int = 10):
        self.league_avg_home = league_home
        self.league_avg_away = league_away
        self.home_advantage = home_adv
        self.max_goals = max_goals
    
    def calculate_expected_goals(self, home_avg, away_avg, home_concede, away_concede) -> Tuple[float, float]:
        # Normalize team strengths relative to league
        home_attack = home_avg / self.league_avg_home
        away_defense = away_concede / self.league_avg_away
        away_attack = away_avg / self.league_avg_away
        home_defense = home_concede / self.league_avg_home

        # Apply home advantage
        lambda_home = self.league_avg_home * home_attack * away_defense + self.home_advantage
        lambda_away = self.league_avg_away * away_attack * home_defense - (self.home_advantage / 2)

        # Clamp realistic values
        lambda_home = max(min(lambda_home, 5.0), 0.3)
        lambda_away = max(min(lambda_away, 5.0), 0.3)

        return lambda_home, lambda_away
    
    def generate_probability_matrix(self, lambda_home, lambda_away) -> np.ndarray:
        prob_matrix = np.zeros((self.max_goals + 1, self.max_goals + 1))
        for i in range(self.max_goals + 1):
            for j in range(self.max_goals + 1):
                prob_matrix[i, j] = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)
        prob_matrix /= prob_matrix.sum()  # normalize
        return prob_matrix
    
    def calculate_1x2_probabilities(self, prob_matrix) -> Tuple[float, float, float]:
        home_win = np.sum(np.tril(prob_matrix, -1))
        draw = np.sum(np.diag(prob_matrix))
        away_win = np.sum(np.triu(prob_matrix, 1))
        return home_win, draw, away_win
    
    def calculate_over_under(self, prob_matrix, threshold=2.5) -> Tuple[float, float]:
        over = np.sum([prob_matrix[i, j] for i in range(self.max_goals+1)
                                        for j in range(self.max_goals+1) if i+j > threshold])
        under = 1 - over
        return over, under
    
    def calculate_btts(self, prob_matrix) -> Tuple[float, float]:
        btts_yes = np.sum([prob_matrix[i, j] for i in range(1, self.max_goals+1)
                                          for j in range(1, self.max_goals+1)])
        btts_no = 1 - btts_yes
        return btts_yes, btts_no
    
    def expected_value(self, probability, odds) -> float:
        if odds <= 1: return -1.0
        return probability * (odds - 1) - (1 - probability)
    
    def kelly_criterion(self, probability, odds, fraction=0.25) -> float:
        if odds <= 1: return 0.0
        b = odds - 1
        kelly_full = (probability * (b + 1) - 1) / b
        return max(kelly_full, 0) * fraction
    
    def analyze_match(self, match_data: Dict) -> Dict:
        lambda_home, lambda_away = self.calculate_expected_goals(
            match_data['home_avg'], match_data['away_avg'],
            match_data['home_concede'], match_data['away_concede']
        )
        prob_matrix = self.generate_probability_matrix(lambda_home, lambda_away)
        home_prob, draw_prob, away_prob = self.calculate_1x2_probabilities(prob_matrix)
        over_prob, under_prob = self.calculate_over_under(prob_matrix)
        btts_yes_prob, btts_no_prob = self.calculate_btts(prob_matrix)
        
        # EV
        ev_home = self.expected_value(home_prob, match_data['odds_h'])
        ev_draw = self.expected_value(draw_prob, match_data['odds_d'])
        ev_away = self.expected_value(away_prob, match_data['odds_a'])
        ev_over = self.expected_value(over_prob, match_data['odds_over'])
        ev_under = self.expected_value(under_prob, match_data['odds_under'])
        ev_btts_yes = self.expected_value(btts_yes_prob, match_data['odds_btts_yes'])
        ev_btts_no = self.expected_value(btts_no_prob, match_data['odds_btts_no'])
        
        # Kelly
        kelly_home = self.kelly_criterion(home_prob, match_data['odds_h'])
        kelly_draw = self.kelly_criterion(draw_prob, match_data['odds_d'])
        kelly_away = self.kelly_criterion(away_prob, match_data['odds_a'])
        kelly_over = self.kelly_criterion(over_prob, match_data['odds_over'])
        kelly_under = self.kelly_criterion(under_prob, match_data['odds_under'])
        kelly_btts_yes = self.kelly_criterion(btts_yes_prob, match_data['odds_btts_yes'])
        kelly_btts_no = self.kelly_criterion(btts_no_prob, match_data['odds_btts_no'])
        
        # Top 3 scorelines
        score_indices = np.unravel_index(np.argsort(-prob_matrix, axis=None)[:3], prob_matrix.shape)
        top_scores = [(i, j, prob_matrix[i,j]) for i,j in zip(*score_indices)]
        
        return {
            'match': f"{match_data['home']} vs {match_data['away']}",
            'expected_goals': (lambda_home, lambda_away),
            'home_prob': home_prob, 'draw_prob': draw_prob, 'away_prob': away_prob,
            'over_prob': over_prob, 'under_prob': under_prob,
            'btts_yes_prob': btts_yes_prob, 'btts_no_prob': btts_no_prob,
            'ev_home': ev_home, 'ev_draw': ev_draw, 'ev_away': ev_away,
            'ev_over': ev_over, 'ev_under': ev_under,
            'ev_btts_yes': ev_btts_yes, 'ev_btts_no': ev_btts_no,
            'kelly_home': kelly_home, 'kelly_draw': kelly_draw, 'kelly_away': kelly_away,
            'kelly_over': kelly_over, 'kelly_under': kelly_under,
            'kelly_btts_yes': kelly_btts_yes, 'kelly_btts_no': kelly_btts_no,
            'top_scores': top_scores,
            'total_expected_goals': lambda_home + lambda_away
        }

# ===============================
# Conservative Bet Model
# ===============================
class ConservativeBettingModel(AdvancedPoissonModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_ev_threshold = 0.10
        self.max_kelly_fraction = 0.10
        self.min_probability = 0.15
    
    def kelly_criterion(self, probability, odds):
        if odds <= 1 or probability < self.min_probability:
            return 0.0
        b = odds - 1
        kelly_full = (probability * (b + 1) - 1) / b
        return max(kelly_full, 0) * self.max_kelly_fraction
    
    def analyze_match(self, match_data):
        result = super().analyze_match(match_data)
        for market in ['home','draw','away','over','under','btts_yes','btts_no']:
            ev_key = f'ev_{market}'
            kelly_key = f'kelly_{market}'
            if result[ev_key] < self.min_ev_threshold:
                result[kelly_key] = 0.0
        return result

# ===============================
# Betting Portfolio
# ===============================
class BettingPortfolio:
    def __init__(self, initial_bankroll=1000.0, max_exposure=0.2):
        self.bankroll = initial_bankroll
        self.max_exposure = max_exposure
        self.bets = []
    
    def add_bet(self, match, bet_type, odds, ev, kelly_stake, probability):
        stake = min(kelly_stake*self.bankroll, self.bankroll*self.max_exposure/(len(self.bets)+1))
        self.bets.append({
            'match': match,
            'bet_type': bet_type,
            'odds': odds,
            'ev': ev,
            'probability': probability,
            'stake': stake,
            'potential_win': stake*(odds-1),
            'potential_loss': stake
        })
    
    def get_portfolio_summary(self):
        if not self.bets:
            return {'total_bets':0, 'total_stake':0, 'avg_ev':0}
        total_stake = sum(bet['stake'] for bet in self.bets)
        avg_ev = sum(bet['ev'] for bet in self.bets)/len(self.bets)
        return {
            'total_bets': len(self.bets),
            'total_stake': total_stake,
            'bankroll_exposure': total_stake/self.bankroll,
            'avg_ev': avg_ev,
            'expected_profit': sum(bet['ev']*bet['stake'] for bet in self.bets),
            'max_possible_loss': total_stake,
            'max_possible_win': sum(bet['potential_win'] for bet in self.bets)
        }

# ===============================
# Main
# ===============================
def create_sample_data() -> pd.DataFrame:
    data = {
        'home': ['Real Madrid', 'Arsenal', 'Man City', 'Liverpool', 'Juventus', 
                 'Chelsea', 'PSG', 'Union SG', 'PSV'],
        'away': ['Benfica', 'Kairat Almaty', 'Galatasaray', 'Qarabag', 'Monaco',
                 'Napoli', 'Newcastle', 'Atlanta', 'Bayern'],
        'home_avg': [1.8, 1.7, 2.0, 1.9, 1.5, 1.6, 1.8, 1.5, 1.7],
        'away_avg': [1.4, 1.1, 1.3, 1.0, 1.4, 1.5, 1.4, 1.6, 2.0],
        'home_concede': [0.8, 0.9, 0.7, 0.8, 0.9, 1.0, 0.9, 1.1, 1.0],
        'away_concede': [1.0, 1.3, 1.2, 1.5, 1.1, 1.0, 1.0, 1.0, 0.8],
        'odds_h': [1.55, 1.30, 1.25, 1.20, 1.80, 2.10, 1.70, 2.50, 4.00],
        'odds_d': [4.20, 5.50, 6.00, 6.50, 3.60, 3.40, 3.80, 3.30, 3.75],
        'odds_a': [6.00, 10.00, 12.00, 15.00, 4.50, 3.50, 4.80, 2.80, 1.85],
        'odds_over': [1.70, 1.50, 1.40, 1.30, 2.00, 2.10, 1.90, 2.20, 2.50],
        'odds_under': [2.10, 2.50, 2.80, 3.30, 1.80, 1.70, 1.90, 1.65, 1.50],
        'odds_btts_yes': [1.80, 1.60, 1.50, 1.40, 1.90, 1.80, 1.70, 1.60, 1.70],
        'odds_btts_no': [1.90, 2.20, 2.40, 2.80, 1.85, 1.90, 2.10, 2.20, 2.05]
    }
    return pd.DataFrame(data)

def main():
    parser = argparse.ArgumentParser(description='High-Probability Soccer Betting Model')
    parser.add_argument('--file','-f', default='matches.csv', help='CSV file with match data')
    parser.add_argument('--bankroll','-b', type=float, default=1000.0, help='Initial bankroll')
    parser.add_argument('--verbose','-v', action='store_true', help='Show detailed output')
    parser.add_argument('--conservative','-c', action='store_true', help='Use conservative betting mode')
    args = parser.parse_args()
    
    # Load data
    try:
        df = pd.read_csv(args.file)
        print(f"📊 Loaded {len(df)} matches from {args.file}")
    except FileNotFoundError:
        print(f"❌ {args.file} not found. Creating sample data...")
        df = create_sample_data()
        df.to_csv(args.file, index=False)
        print(f"✅ Sample data saved to {args.file}")
    
    # Choose model
    model = ConservativeBettingModel() if args.conservative else AdvancedPoissonModel()
    portfolio = BettingPortfolio(initial_bankroll=args.bankroll)
    
    # Mapping for CSV odds columns
    odds_column_map = {
        'home':'odds_h', 'draw':'odds_d', 'away':'odds_a',
        'over':'odds_over', 'under':'odds_under',
        'btts_yes':'odds_btts_yes','btts_no':'odds_btts_no'
    }
    
    # Analyze matches
    for _, row in df.iterrows():
        analysis = model.analyze_match(row.to_dict())
        for market in ['home','draw','away','over','under','btts_yes','btts_no']:
            ev_key = f'ev_{market}'
            kelly_key = f'kelly_{market}'
            odds_key = odds_column_map[market]
            prob_key = f"{market}_prob"
            if analysis[kelly_key] > 0:
                portfolio.add_bet(
                    analysis['match'],
                    market.upper(),
                    row[odds_key],
                    analysis[ev_key],
                    analysis[kelly_key],
                    analysis[prob_key]
                )
    
    # Portfolio summary
    summary = portfolio.get_portfolio_summary()
    print(f"\n💰 BETTING PORTFOLIO SUMMARY")
    print(f"Total bets: {summary['total_bets']} | Total stake: ${summary['total_stake']:.2f} | Bankroll exposure: {summary['bankroll_exposure']:.1%} | Expected profit: ${summary['expected_profit']:.2f}")

if __name__ == "__main__":
    main()

