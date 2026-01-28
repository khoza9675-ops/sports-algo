cat > models/odds_validator.py << 'EOF'
"""
Odds Validation and Market Analysis
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional

class OddsValidator:
    def __init__(self):
        self.bookmakers = ['bet365', 'pinnacle', 'williamhill', 'betfair', 'unibet']
    
    def calculate_overround(self, odds_h: float, odds_d: float, odds_a: float) -> float:
        """
        Calculate bookmaker margin (overround)
        
        Formula: (1/odds_h + 1/odds_d + 1/odds_a - 1) * 100
        """
        if any(od <= 0 for od in [odds_h, odds_d, odds_a]):
            return 999.0  # Invalid odds
        
        implied_prob = (1/odds_h + 1/odds_d + 1/odds_a)
        overround = (implied_prob - 1) * 100
        return overround
    
    def calculate_fair_odds(self, odds_h: float, odds_d: float, odds_a: float) -> Tuple[float, float, float]:
        """Remove bookmaker margin to get fair odds"""
        total_implied = 1/odds_h + 1/odds_d + 1/odds_a
        
        if total_implied <= 0:
            return odds_h, odds_d, odds_a
        
        fair_h = odds_h * total_implied
        fair_d = odds_d * total_implied
        fair_a = odds_a * total_implied
        
        return fair_h, fair_d, fair_a
    
    def find_arbitrage(self, odds_dict: Dict[str, Tuple[float, float, float]]) -> List[Dict]:
        """
        Find arbitrage opportunities across bookmakers
        
        Args:
            odds_dict: {bookmaker: (odds_h, odds_d, odds_a)}
            
        Returns:
            List of arbitrage opportunities
        """
        arbitrage_ops = []
        
        # Get all bookmakers
        bookies = list(odds_dict.keys())
        if len(bookies) < 2:
            return arbitrage_ops
        
        # Find best odds for each outcome
        best_h = max(odds_dict[b][0] for b in bookies)
        best_d = max(odds_dict[b][1] for b in bookies)
        best_a = max(odds_dict[b][2] for b in bookies)
        
        # Find which bookmaker offers each best odd
        best_h_bookie = [b for b in bookies if odds_dict[b][0] == best_h][0]
        best_d_bookie = [b for b in bookies if odds_dict[b][1] == best_d][0]
        best_a_bookie = [b for b in bookies if odds_dict[b][2] == best_a][0]
        
        # Calculate total implied probability
        total_implied = 1/best_h + 1/best_d + 1/best_a
        
        if total_implied < 1.0:
            # Arbitrage exists!
            profit_margin = (1 - total_implied) * 100
            
            # Calculate optimal stakes for $100 return
            stake_h = 100 / (best_h * total_implied)
            stake_d = 100 / (best_d * total_implied)
            stake_a = 100 / (best_a * total_implied)
            total_stake = stake_h + stake_d + stake_a
            
            arbitrage_ops.append({
                'profit_margin': profit_margin,
                'total_stake': total_stake,
                'guaranteed_return': 100,
                'net_profit': 100 - total_stake,
                'roi': ((100 - total_stake) / total_stake) * 100,
                'stakes': {
                    'home': {'bookmaker': best_h_bookie, 'odds': best_h, 'stake': stake_h},
                    'draw': {'bookmaker': best_d_bookie, 'odds': best_d, 'stake': stake_d},
                    'away': {'bookmaker': best_a_bookie, 'odds': best_a, 'stake': stake_a}
                }
            })
        
        return arbitrage_ops
    
    def detect_value(self, model_prob: float, market_odds: float, 
                    threshold: float = 0.05) -> Optional[Dict]:
        """
        Detect value bets comparing model vs market
        
        Args:
            model_prob: Model's predicted probability
            market_odds: Market decimal odds
            threshold: Minimum edge required
            
        Returns:
            Value analysis or None if no value
        """
        if market_odds <= 1:
            return None
        
        implied_prob = 1 / market_odds
        edge = model_prob - implied_prob
        
        if edge > threshold:
            # Calculate Kelly stake
            kelly_full = (model_prob * (market_odds - 1) - (1 - model_prob)) / (market_odds - 1)
            
            # Rate the value
            if edge > 0.10:
                rating = 'EXCELLENT'
            elif edge > 0.05:
                rating = 'GOOD'
            elif edge > 0.02:
                rating = 'MODERATE'
            else:
                rating = 'WEAK'
            
            return {
                'model_prob': model_prob,
                'implied_prob': implied_prob,
                'market_odds': market_odds,
                'edge': edge,
                'kelly_full': kelly_full,
                'rating': rating,
                'expected_value': model_prob * (market_odds - 1) - (1 - model_prob)
            }
        
        return None
    
    def analyze_market(self, odds_df: pd.DataFrame) -> Dict:
        """
        Analyze market efficiency
        
        Args:
            odds_df: DataFrame with columns: ['bookmaker', 'odds_h', 'odds_d', 'odds_a']
            
        Returns:
            Market analysis
        """
        if odds_df.empty:
            return {}
        
        analysis = {
            'bookmakers': [],
            'overrounds': [],
            'fair_odds_comparison': [],
            'arbitrage_opportunities': []
        }
        
        # Calculate for each bookmaker
        for _, row in odds_df.iterrows():
            overround = self.calculate_overround(row['odds_h'], row['odds_d'], row['odds_a'])
            fair_h, fair_d, fair_a = self.calculate_fair_odds(row['odds_h'], row['odds_d'], row['odds_a'])
            
            analysis['bookmakers'].append({
                'name': row.get('bookmaker', 'unknown'),
                'overround': overround,
                'fair_odds': {'home': fair_h, 'draw': fair_d, 'away': fair_a}
            })
        
        # Check for arbitrage if multiple bookmakers
        if len(odds_df) >= 2:
            odds_dict = {}
            for _, row in odds_df.iterrows():
                bookie = row.get('bookmaker', f'bookie_{len(odds_dict)}')
                odds_dict[bookie] = (row['odds_h'], row['odds_d'], row['odds_a'])
            
            arbitrage = self.find_arbitrage(odds_dict)
            analysis['arbitrage_opportunities'] = arbitrage
        
        # Calculate average overround
        if analysis['overrounds']:
            analysis['avg_overround'] = np.mean(analysis['overrounds'])
            analysis['min_overround'] = np.min(analysis['overrounds'])
            analysis['max_overround'] = np.max(analysis['overrounds'])
        
        return analysis

# Quick test
if __name__ == "__main__":
    validator = OddsValidator()
    
    # Test overround calculation
    odds_h, odds_d, odds_a = 1.80, 3.60, 4.50
    overround = validator.calculate_overround(odds_h, odds_d, odds_a)
    fair_h, fair_d, fair_a = validator.calculate_fair_odds(odds_h, odds_d, odds_a)
    
    print(f"Market Odds: Home {odds_h:.2f}, Draw {odds_d:.2f}, Away {odds_a:.2f}")
    print(f"Overround: {overround:.2f}%")
    print(f"Fair Odds: Home {fair_h:.2f}, Draw {fair_d:.2f}, Away {fair_a:.2f}")
    
    # Test value detection
    model_prob = 0.55
    market_odds = 2.00
    value = validator.detect_value(model_prob, market_odds, threshold=0.02)
    
    if value:
        print(f"\n✅ VALUE BET DETECTED!")
        print(f"Model Probability: {value['model_prob']:.1%}")
        print(f"Market Implied: {value['implied_prob']:.1%}")
        print(f"Edge: {value['edge']:.1%}")
        print(f"Rating: {value['rating']}")
        print(f"Kelly Stake: {value['kelly_full']:.1%}")
EOF
