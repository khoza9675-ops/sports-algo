#!/usr/bin/env python3
"""
Soccer Betting Predictor - Final Version
"""
import sys
import pandas as pd
import numpy as np
from scipy.stats import poisson

# Add src to Python path
sys.path.insert(0, 'src')

class PoissonBettingModel:
    def __init__(self, league_avg_home=1.2, league_avg_away=1.0, max_goals=10):
        self.league_avg_home = league_avg_home
        self.league_avg_away = league_avg_away
        self.max_goals = max_goals
    
    def poisson_prob_matrix(self, lambda_home, lambda_away):
        """Generate Poisson probability matrix."""
        probs = np.zeros((self.max_goals + 1, self.max_goals + 1))
        for i in range(self.max_goals + 1):
            for j in range(self.max_goals + 1):
                probs[i, j] = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)
        return probs
    
    def match_probabilities(self, lambda_home, lambda_away):
        """Calculate win/draw/loss probabilities."""
        prob_matrix = self.poisson_prob_matrix(lambda_home, lambda_away)
        
        home_win = np.sum(np.tril(prob_matrix, -1))
        draw = np.sum(np.diag(prob_matrix))
        away_win = np.sum(np.triu(prob_matrix, 1))
        
        # Normalize
        total = home_win + draw + away_win
        if total > 0:
            home_win /= total
            draw /= total
            away_win /= total
        
        return home_win, draw, away_win
    
    def calculate_ev(self, home_prob, draw_prob, away_prob, odds_home, odds_draw, odds_away):
        """Calculate Expected Value for each outcome."""
        ev_home = home_prob * (odds_home - 1) - (1 - home_prob)
        ev_draw = draw_prob * (odds_draw - 1) - (1 - draw_prob)
        ev_away = away_prob * (odds_away - 1) - (1 - away_prob)
        return ev_home, ev_draw, ev_away
    
    def kelly_stake(self, probability, odds):
        """Calculate Kelly Criterion stake."""
        if odds <= 1:
            return 0
        kelly = (probability * (odds - 1) - (1 - probability)) / (odds - 1)
        return max(kelly, 0) * 0.25  # Quarter Kelly for safety
    
    def analyze_match(self, home_avg_goals, away_avg_goals, 
                      home_avg_conceded, away_avg_conceded,
                      odds_home, odds_draw, odds_away):
        """Complete match analysis."""
        # Calculate expected goals
        lambda_home = max(home_avg_goals * away_avg_conceded, 0.1)
        lambda_away = max(away_avg_goals * home_avg_conceded, 0.1)
        
        # Get probabilities
        home_prob, draw_prob, away_prob = self.match_probabilities(lambda_home, lambda_away)
        
        # Calculate EV
        ev_home, ev_draw, ev_away = self.calculate_ev(
            home_prob, draw_prob, away_prob, odds_home, odds_draw, odds_away
        )
        
        # Calculate Kelly stakes
        kelly_home = self.kelly_stake(home_prob, odds_home)
        kelly_draw = self.kelly_stake(draw_prob, odds_draw)
        kelly_away = self.kelly_stake(away_prob, odds_away)
        
        return {
            'lambda_home': lambda_home,
            'lambda_away': lambda_away,
            'home_prob': home_prob,
            'draw_prob': draw_prob,
            'away_prob': away_prob,
            'ev_home': ev_home,
            'ev_draw': ev_draw,
            'ev_away': ev_away,
            'kelly_home': kelly_home,
            'kelly_draw': kelly_draw,
            'kelly_away': kelly_away
        }

def main():
    print("⚽ HIGH-PROBABILITY SOCCER BETTING MODEL")
    print("=" * 70)
    
    # Your 9 matches data (simplified version)
    matches = [
        {
            'home': 'Real Madrid', 'away': 'Benfica',
            'home_avg': 1.8, 'home_concede': 0.8,
            'away_avg': 1.4, 'away_concede': 1.0,
            'odds_h': 1.55, 'odds_d': 4.20, 'odds_a': 6.00
        },
        {
            'home': 'Arsenal', 'away': 'Kairat Almaty',
            'home_avg': 1.7, 'home_concede': 0.9,
            'away_avg': 1.1, 'away_concede': 1.3,
            'odds_h': 1.30, 'odds_d': 5.50, 'odds_a': 10.00
        },
        {
            'home': 'Man City', 'away': 'Galatasaray',
            'home_avg': 2.0, 'home_concede': 0.7,
            'away_avg': 1.3, 'away_concede': 1.2,
            'odds_h': 1.25, 'odds_d': 6.00, 'odds_a': 12.00
        },
        {
            'home': 'Liverpool', 'away': 'Qarabag',
            'home_avg': 1.9, 'home_concede': 0.8,
            'away_avg': 1.0, 'away_concede': 1.5,
            'odds_h': 1.20, 'odds_d': 6.50, 'odds_a': 15.00
        },
        {
            'home': 'Juventus', 'away': 'Monaco',
            'home_avg': 1.5, 'home_concede': 0.9,
            'away_avg': 1.4, 'away_concede': 1.1,
            'odds_h': 1.80, 'odds_d': 3.60, 'odds_a': 4.50
        },
        {
            'home': 'Chelsea', 'away': 'Napoli',
            'home_avg': 1.6, 'home_concede': 1.0,
            'away_avg': 1.5, 'away_concede': 1.0,
            'odds_h': 2.10, 'odds_d': 3.40, 'odds_a': 3.50
        },
        {
            'home': 'PSG', 'away': 'Newcastle',
            'home_avg': 1.8, 'home_concede': 0.9,
            'away_avg': 1.4, 'away_concede': 1.0,
            'odds_h': 1.70, 'odds_d': 3.80, 'odds_a': 4.80
        },
        {
            'home': 'Union SG', 'away': 'Atlanta',
            'home_avg': 1.5, 'home_concede': 1.1,
            'away_avg': 1.6, 'away_concede': 1.0,
            'odds_h': 2.50, 'odds_d': 3.30, 'odds_a': 2.80
        },
        {
            'home': 'PSV', 'away': 'Bayern',
            'home_avg': 1.7, 'home_concede': 1.0,
            'away_avg': 2.0, 'away_concede': 0.8,
            'odds_h': 4.00, 'odds_d': 3.75, 'odds_a': 1.85
        }
    ]
    
    # Initialize model
    model = PoissonBettingModel()
    
    print("\n📊 MATCH ANALYSIS & BETTING RECOMMENDATIONS")
    print("=" * 70)
    
    all_bets = []
    
    for i, match in enumerate(matches, 1):
        print(f"\n{i}. {match['home']} vs {match['away']}")
        print("-" * 50)
        
        # Analyze match
        result = model.analyze_match(
            match['home_avg'], match['away_avg'],
            match['home_concede'], match['away_concede'],
            match['odds_h'], match['odds_d'], match['odds_a']
        )
        
        # Display probabilities
        print(f"Expected Goals: {result['lambda_home']:.1f} - {result['lambda_away']:.1f}")
        print(f"Probabilities: Home {result['home_prob']:.1%}, Draw {result['draw_prob']:.1%}, Away {result['away_prob']:.1%}")
        
        # Display odds
        print(f"Market Odds: Home {match['odds_h']:.2f}, Draw {match['odds_d']:.2f}, Away {match['odds_a']:.2f}")
        
        # Display EV (your outputs)
        print(f"Expected Value: Home {result['ev_home']:.3f}, Draw {result['ev_draw']:.3f}, Away {result['ev_away']:.3f}")
        
        # Betting recommendations
        bets = []
        
        # Check for positive EV bets
        if result['ev_home'] > 0 and result['kelly_home'] > 0.01:
            bets.append(('HOME', match['odds_h'], result['ev_home'], result['kelly_home']))
        if result['ev_draw'] > 0 and result['kelly_draw'] > 0.01:
            bets.append(('DRAW', match['odds_d'], result['ev_draw'], result['kelly_draw']))
        if result['ev_away'] > 0 and result['kelly_away'] > 0.01:
            bets.append(('AWAY', match['odds_a'], result['ev_away'], result['kelly_away']))
        
        if bets:
            print("✅ RECOMMENDED BETS:")
            for bet_type, odds, ev, kelly in bets:
                print(f"  • {bet_type} @ {odds:.2f}")
                print(f"    EV: +{ev:.3f} | Stake: {kelly:.1%} of bankroll")
                all_bets.append({
                    'match': f"{match['home']} vs {match['away']}",
                    'bet': bet_type,
                    'odds': odds,
                    'ev': ev,
                    'stake': kelly
                })
        else:
            print("⚠️  No recommended bets (negative or zero EV)")
    
    # Summary
    print(f"\n{'='*70}")
    print("📈 SUMMARY")
    print(f"{'='*70}")
    
    if all_bets:
        print(f"\nTotal recommended bets: {len(all_bets)}")
        
        # Calculate average EV
        avg_ev = sum(b['ev'] for b in all_bets) / len(all_bets)
        print(f"Average EV per bet: +{avg_ev:.3f}")
        
        # Strongest bets (EV > 0.5)
        strong_bets = [b for b in all_bets if b['ev'] > 0.5]
        if strong_bets:
            print(f"\n💪 STRONG BETS (EV > 0.5):")
            for bet in strong_bets:
                print(f"  • {bet['match']} - {bet['bet']} @ {bet['odds']:.2f} (EV: +{bet['ev']:.3f})")
        
        # Moderate bets (0 < EV ≤ 0.5)
        moderate_bets = [b for b in all_bets if 0 < b['ev'] <= 0.5]
        if moderate_bets:
            print(f"\n🟡 MODERATE BETS (0 < EV ≤ 0.5):")
            for bet in moderate_bets:
                print(f"  • {bet['match']} - {bet['bet']} @ {bet['odds']:.2f} (EV: +{bet['ev']:.3f})")
        
        print(f"\n💰 BANKROLL MANAGEMENT:")
        print(f"  • Use quarter-Kelly stakes shown above")
        print(f"  • For $1000 bankroll, stakes range from ${min(b['stake']*1000 for b in all_bets):.0f} to ${max(b['stake']*1000 for b in all_bets):.0f}")
        print(f"  • Total exposure: {sum(b['stake'] for b in all_bets):.1%} of bankroll")
    else:
        print("\n⚠️  No positive EV bets found in these matches")
        print("   Consider waiting for better odds or analyzing different matches")
    
    print(f"\n{'='*70}")
    print("🎯 MODEL PERFORMANCE NOTES:")
    print("  • Positive EV = Expected long-term profit")
    print("  • Kelly stake = Optimal bet size for bankroll growth")
    print("  • Quarter-Kelly reduces risk by 75%")
    print("  • Only bet when EV > 0 and stake > 1% of bankroll")

if __name__ == "__main__":
    main()
