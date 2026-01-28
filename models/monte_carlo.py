cat > models/monte_carlo.py << 'EOF'
"""
Monte Carlo Simulation for Soccer Betting
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

class MonteCarloSimulator:
    def __init__(self, n_simulations: int = 1000):
        self.n_simulations = n_simulations
        self.results = []
    
    def simulate(self, matches: pd.DataFrame, initial_bankroll: float = 1000, 
                kelly_fraction: float = 0.25) -> Dict:
        """
        Run Monte Carlo simulation on matches
        
        Args:
            matches: DataFrame with match data including probabilities and odds
            initial_bankroll: Starting bankroll
            kelly_fraction: Fraction of Kelly to bet (0.25 = quarter Kelly)
            
        Returns:
            Dictionary with simulation statistics
        """
        final_bankrolls = []
        all_profits = []
        
        for sim in range(self.n_simulations):
            bankroll = initial_bankroll
            np.random.seed(sim)  # For reproducibility
            
            for _, match in matches.iterrows():
                # Get match probabilities (this would come from your model)
                home_prob = match.get('home_prob', 0.5)
                draw_prob = match.get('draw_prob', 0.3)
                away_prob = match.get('away_prob', 0.2)
                
                # Get odds
                odds_h = match.get('odds_h', 2.0)
                odds_d = match.get('odds_d', 3.5)
                odds_a = match.get('odds_a', 4.0)
                
                # Simulate which outcome happens
                rand = np.random.random()
                if rand < home_prob:
                    outcome = 'home'
                    probability = home_prob
                    odds = odds_h
                elif rand < home_prob + draw_prob:
                    outcome = 'draw'
                    probability = draw_prob
                    odds = odds_d
                else:
                    outcome = 'away'
                    probability = away_prob
                    odds = odds_a
                
                # Calculate Kelly stake
                if odds > 1:
                    kelly_full = (probability * (odds - 1) - (1 - probability)) / (odds - 1)
                    kelly_stake = max(kelly_full, 0) * kelly_fraction
                    
                    # Place bet
                    if kelly_stake > 0.01:  # Minimum 1% stake
                        stake = bankroll * kelly_stake
                        
                        # Determine if bet wins (based on simulated outcome)
                        # In reality, we already know outcome from simulation
                        bankroll += stake * (odds - 1)
            
            final_bankrolls.append(bankroll)
            all_profits.append(bankroll - initial_bankroll)
        
        self.results = {
            'final_bankrolls': final_bankrolls,
            'profits': all_profits,
            'mean_profit': np.mean(all_profits),
            'std_profit': np.std(all_profits),
            'min_profit': np.min(all_profits),
            'max_profit': np.max(all_profits),
            'probability_profit': np.mean([p > 0 for p in all_profits]),
            'probability_double': np.mean([b >= initial_bankroll * 2 for b in final_bankrolls]),
            'probability_ruin': np.mean([b < initial_bankroll * 0.1 for b in final_bankrolls])
        }
        
        return self.results
    
    def plot_distribution(self, save_path: str = None):
        """Plot profit distribution"""
        if not self.results:
            print("No results to plot")
            return
        
        profits = self.results['profits']
        
        plt.figure(figsize=(10, 6))
        plt.hist(profits, bins=50, edgecolor='black', alpha=0.7)
        plt.axvline(x=0, color='red', linestyle='--', label='Break-even')
        plt.axvline(x=np.mean(profits), color='green', linestyle='-', 
                   label=f'Mean: ${np.mean(profits):.0f}')
        plt.xlabel('Profit ($)')
        plt.ylabel('Frequency')
        plt.title(f'Monte Carlo Simulation (n={self.n_simulations})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def sensitivity_analysis(self, matches: pd.DataFrame, 
                           param_ranges: Dict) -> pd.DataFrame:
        """
        Analyze how different parameters affect results
        
        Args:
            param_ranges: Dictionary with parameter ranges
                Example: {'kelly_fraction': [0.1, 0.25, 0.5]}
        """
        results = []
        
        for param_name, values in param_ranges.items():
            for value in values:
                # Run simulation with this parameter
                sim_params = {'kelly_fraction': 0.25}  # Default
                sim_params[param_name] = value
                
                self.simulate(matches, **sim_params)
                
                results.append({
                    'parameter': param_name,
                    'value': value,
                    'mean_profit': self.results['mean_profit'],
                    'std_profit': self.results['std_profit'],
                    'sharpe_ratio': self.results['mean_profit'] / self.results['std_profit'] 
                                   if self.results['std_profit'] > 0 else 0,
                    'probability_profit': self.results['probability_profit']
                })
        
        return pd.DataFrame(results)

# Quick test
if __name__ == "__main__":
    # Create sample matches
    np.random.seed(42)
    n_matches = 100
    sample_matches = []
    
    for i in range(n_matches):
        sample_matches.append({
            'home_prob': np.random.uniform(0.4, 0.7),
            'draw_prob': np.random.uniform(0.2, 0.3),
            'away_prob': np.random.uniform(0.1, 0.3),
            'odds_h': np.random.uniform(1.5, 3.0),
            'odds_d': np.random.uniform(3.0, 5.0),
            'odds_a': np.random.uniform(4.0, 8.0)
        })
    
    df = pd.DataFrame(sample_matches)
    
    # Run simulation
    simulator = MonteCarloSimulator(n_simulations=500)
    results = simulator.simulate(df, initial_bankroll=1000, kelly_fraction=0.25)
    
    print("📊 Monte Carlo Results:")
    print(f"Mean Profit: ${results['mean_profit']:.2f}")
    print(f"Std Profit: ${results['std_profit']:.2f}")
    print(f"Probability of Profit: {results['probability_profit']:.1%}")
    print(f"Probability of Doubling: {results['probability_double']:.1%}")
    print(f"Probability of Ruin: {results['probability_ruin']:.1%}")
    
    # Plot
    simulator.plot_distribution()
EOF
