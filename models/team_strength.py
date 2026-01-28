"""
Team Strength Analysis Module for Soccer Betting System
Calculates attacking and defensive strengths based on historical data
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

class TeamStrengthAnalyzer:
    def __init__(self, league: str = 'EPL', seasons: int = 3):
        """
        Initialize team strength analyzer
        
        Args:
            league: League name (EPL, LaLiga, SerieA, etc.)
            seasons: Number of previous seasons to consider
        """
        self.league = league
        self.seasons = seasons
        self.team_ratings = {}
        self.scaler = StandardScaler()
        self.feature_weights = {}
        
    def calculate_basic_ratings(self, matches: pd.DataFrame) -> Dict:
        """
        Calculate basic team ratings from match data
        
        Args:
            matches: DataFrame with columns:
                    ['home_team', 'away_team', 'home_score', 'away_score', 'date']
                    
        Returns:
            Dictionary with team ratings
        """
        if matches.empty:
            return {}
            
        # Initialize dictionaries
        team_stats = {}
        
        # Process each match
        for _, match in matches.iterrows():
            home = match['home_team']
            away = match['away_team']
            home_goals = match['home_score']
            away_goals = match['away_score']
            
            # Initialize team stats if not exists
            if home not in team_stats:
                team_stats[home] = {
                    'games': 0, 'goals_for': 0, 'goals_against': 0,
                    'home_games': 0, 'away_games': 0,
                    'shots': 0, 'shots_on_target': 0,
                    'expected_goals': 0
                }
            if away not in team_stats:
                team_stats[away] = {
                    'games': 0, 'goals_for': 0, 'goals_against': 0,
                    'home_games': 0, 'away_games': 0,
                    'shots': 0, 'shots_on_target': 0,
                    'expected_goals': 0
                }
            
            # Update home team stats
            team_stats[home]['games'] += 1
            team_stats[home]['home_games'] += 1
            team_stats[home]['goals_for'] += home_goals
            team_stats[home]['goals_against'] += away_goals
            
            # Update away team stats
            team_stats[away]['games'] += 1
            team_stats[away]['away_games'] += 1
            team_stats[away]['goals_for'] += away_goals
            team_stats[away]['goals_against'] += home_goals
            
            # Add xG if available
            if 'home_xg' in match and 'away_xg' in match:
                team_stats[home]['expected_goals'] += match['home_xg']
                team_stats[away]['expected_goals'] += match['away_xg']
            
            # Add shots if available
            if 'home_shots' in match and 'away_shots' in match:
                team_stats[home]['shots'] += match['home_shots']
                team_stats[away]['shots'] += match['away_shots']
                
            if 'home_shots_on_target' in match and 'away_shots_on_target' in match:
                team_stats[home]['shots_on_target'] += match['home_shots_on_target']
                team_stats[away]['shots_on_target'] += match['away_shots_on_target']
        
        # Calculate advanced metrics
        ratings = {}
        league_avg_goals = 0
        total_matches = len(matches)
        
        if total_matches > 0:
            total_goals = matches['home_score'].sum() + matches['away_score'].sum()
            league_avg_goals = total_goals / total_matches
        
        for team, stats in team_stats.items():
            if stats['games'] == 0:
                continue
                
            # Basic metrics
            goals_per_game = stats['goals_for'] / stats['games']
            goals_against_per_game = stats['goals_against'] / stats['games']
            
            # Attack strength (relative to league average)
            if league_avg_goals > 0:
                attack_strength = goals_per_game / league_avg_goals
            else:
                attack_strength = 1.0
            
            # Defense strength (inverse of goals conceded)
            if league_avg_goals > 0:
                defense_strength = goals_against_per_game / league_avg_goals
                defense_rating = 1 / defense_strength if defense_strength > 0 else 1.0
            else:
                defense_rating = 1.0
            
            # Form rating (last 5 games if available)
            form_rating = self._calculate_form_rating(team, matches)
            
            # Home/away advantage
            home_advantage = self._calculate_home_advantage(team, matches)
            
            ratings[team] = {
                'attack_strength': round(attack_strength, 3),
                'defense_strength': round(defense_rating, 3),
                'goals_per_game': round(goals_per_game, 2),
                'goals_against_per_game': round(goals_against_per_game, 2),
                'form_rating': round(form_rating, 3),
                'home_advantage': round(home_advantage, 3),
                'total_games': stats['games'],
                'goal_difference': stats['goals_for'] - stats['goals_against']
            }
        
        self.team_ratings = ratings
        return ratings
    
    def _calculate_form_rating(self, team: str, matches: pd.DataFrame, 
                             n_matches: int = 5) -> float:
        """Calculate team form based on recent matches"""
        team_matches = matches[
            (matches['home_team'] == team) | (matches['away_team'] == team)
        ].sort_values('date', ascending=False).head(n_matches)
        
        if len(team_matches) == 0:
            return 1.0
        
        form_points = 0
        for _, match in team_matches.iterrows():
            if match['home_team'] == team:
                goals_for = match['home_score']
                goals_against = match['away_score']
            else:
                goals_for = match['away_score']
                goals_against = match['home_score']
            
            # Points system: 3 for win, 1 for draw, 0 for loss
            if goals_for > goals_against:
                form_points += 3
            elif goals_for == goals_against:
                form_points += 1
            
            # Bonus for goal difference
            form_points += (goals_for - goals_against) * 0.1
        
        max_points = len(team_matches) * 3
        if max_points > 0:
            form_rating = 0.8 + (form_points / max_points) * 0.4  # Scale to 0.8-1.2
        else:
            form_rating = 1.0
            
        return form_rating
    
    def _calculate_home_advantage(self, team: str, matches: pd.DataFrame) -> float:
        """Calculate team's home advantage factor"""
        home_matches = matches[matches['home_team'] == team]
        away_matches = matches[matches['away_team'] == team]
        
        if len(home_matches) == 0 or len(away_matches) == 0:
            return 1.1  # Default home advantage
        
        # Home performance
        home_points = 0
        for _, match in home_matches.iterrows():
            if match['home_score'] > match['away_score']:
                home_points += 3
            elif match['home_score'] == match['away_score']:
                home_points += 1
        
        # Away performance
        away_points = 0
        for _, match in away_matches.iterrows():
            if match['away_score'] > match['home_score']:
                away_points += 3
            elif match['away_score'] == match['home_score']:
                away_points += 1
        
        home_avg = home_points / len(home_matches) if len(home_matches) > 0 else 0
        away_avg = away_points / len(away_matches) if len(away_matches) > 0 else 0
        
        if away_avg > 0:
            home_advantage = home_avg / away_avg
        else:
            home_advantage = 1.1
        
        # Normalize to reasonable range
        return max(1.0, min(1.5, home_advantage))
    
    def calculate_expected_goals(self, home_team: str, away_team: str) -> Tuple[float, float]:
        """
        Calculate expected goals for a matchup
        
        Returns:
            Tuple of (home_expected_goals, away_expected_goals)
        """
        if home_team not in self.team_ratings or away_team not in self.team_ratings:
            return (1.5, 1.0)  # Default values
        
        home_attack = self.team_ratings[home_team]['attack_strength']
        home_defense = self.team_ratings[home_team]['defense_strength']
        away_attack = self.team_ratings[away_team]['attack_strength']
        away_defense = self.team_ratings[away_team]['defense_strength']
        
        # League average goals (default for EPL)
        league_avg = 2.8 / 2  # Per team average
        
        # Calculate expected goals
        home_xg = home_attack * away_defense * league_avg
        away_xg = away_attack * home_defense * league_avg
        
        # Apply form adjustments
        home_form = self.team_ratings[home_team]['form_rating']
        away_form = self.team_ratings[away_team]['form_rating']
        
        # Apply home advantage
        home_advantage = self.team_ratings[home_team].get('home_advantage', 1.1)
        
        home_xg = home_xg * home_form * home_advantage
        away_xg = away_xg * away_form
        
        return (round(home_xg, 2), round(away_xg, 2))
    
    def predict_match_outcome(self, home_team: str, away_team: str) -> Dict:
        """
        Predict match outcome probabilities
        
        Returns:
            Dictionary with win/draw/lose probabilities
        """
        home_xg, away_xg = self.calculate_expected_goals(home_team, away_team)
        
        # Convert xG to probabilities using Poisson distribution
        home_win_prob = self._poisson_probability(home_xg, away_xg, 'home')
        draw_prob = self._poisson_probability(home_xg, away_xg, 'draw')
        away_win_prob = self._poisson_probability(home_xg, away_xg, 'away')
        
        # Normalize to sum to 1
        total = home_win_prob + draw_prob + away_win_prob
        if total > 0:
            home_win_prob /= total
            draw_prob /= total
            away_win_prob /= total
        
        return {
            'home_team': home_team,
            'away_team': away_team,
            'home_xg': home_xg,
            'away_xg': away_xg,
            'home_win_prob': round(home_win_prob, 3),
            'draw_prob': round(draw_prob, 3),
            'away_win_prob': round(away_win_prob, 3),
            'predicted_winner': home_team if home_win_prob > away_win_prob else away_team
        }
    
    def _poisson_probability(self, home_lambda: float, away_lambda: float, 
                           outcome: str) -> float:
        """Calculate Poisson probability for match outcome"""
        prob = 0.0
        
        # We'll calculate up to 5 goals for computational efficiency
        max_goals = 5
        
        if outcome == 'home':
            for i in range(max_goals + 1):
                for j in range(i):
                    prob += (np.exp(-home_lambda) * home_lambda**i / np.math.factorial(i)) * \
                            (np.exp(-away_lambda) * away_lambda**j / np.math.factorial(j))
        elif outcome == 'away':
            for i in range(max_goals + 1):
                for j in range(i + 1, max_goals + 1):
                    prob += (np.exp(-home_lambda) * home_lambda**i / np.math.factorial(i)) * \
                            (np.exp(-away_lambda) * away_lambda**j / np.math.factorial(j))
        elif outcome == 'draw':
            for i in range(max_goals + 1):
                prob += (np.exp(-home_lambda) * home_lambda**i / np.math.factorial(i)) * \
                        (np.exp(-away_lambda) * away_lambda**i / np.math.factorial(i))
        
        return prob
    
    def get_team_ranking(self) -> pd.DataFrame:
        """Get ranked list of teams by strength"""
        if not self.team_ratings:
            return pd.DataFrame()
        
        ranking_data = []
        for team, ratings in self.team_ratings.items():
            # Calculate overall rating
            overall = (ratings['attack_strength'] * 0.4 + 
                      ratings['defense_strength'] * 0.3 + 
                      ratings['form_rating'] * 0.3)
            
            ranking_data.append({
                'team': team,
                'overall_rating': round(overall, 3),
                'attack_strength': ratings['attack_strength'],
                'defense_strength': ratings['defense_strength'],
                'form_rating': ratings['form_rating'],
                'goals_per_game': ratings['goals_per_game'],
                'goals_against_per_game': ratings['goals_against_per_game'],
                'goal_difference': ratings['goal_difference']
            })
        
        df = pd.DataFrame(ranking_data)
        df = df.sort_values('overall_rating', ascending=False).reset_index(drop=True)
        df['rank'] = df.index + 1
        
        return df
    
    def save_ratings(self, filepath: str):
        """Save team ratings to CSV"""
        if self.team_ratings:
            df = pd.DataFrame.from_dict(self.team_ratings, orient='index')
            df.to_csv(filepath)
            print(f"✅ Team ratings saved to {filepath}")
    
    def load_ratings(self, filepath: str):
        """Load team ratings from CSV"""
        try:
            df = pd.read_csv(filepath, index_col=0)
            self.team_ratings = df.to_dict(orient='index')
            print(f"✅ Team ratings loaded from {filepath}")
        except FileNotFoundError:
            print(f"⚠️  File not found: {filepath}")

# Quick test and example usage
if __name__ == "__main__":
    # Create sample match data
    sample_data = {
        'home_team': ['Man City', 'Liverpool', 'Chelsea', 'Arsenal', 'Man Utd', 
                     'Tottenham', 'Man City', 'Liverpool', 'Chelsea', 'Arsenal'],
        'away_team': ['Liverpool', 'Chelsea', 'Arsenal', 'Man Utd', 'Tottenham',
                     'Man City', 'Arsenal', 'Man Utd', 'Tottenham', 'Liverpool'],
        'home_score': [2, 3, 1, 2, 1, 0, 3, 2, 2, 1],
        'away_score': [1, 2, 1, 0, 2, 2, 1, 1, 0, 2],
        'date': pd.date_range('2023-08-01', periods=10, freq='W')
    }
    
    df = pd.DataFrame(sample_data)
    
    # Initialize analyzer
    analyzer = TeamStrengthAnalyzer(league='EPL', seasons=1)
    
    # Calculate ratings
    ratings = analyzer.calculate_basic_ratings(df)
    
    print("🏆 Team Strength Ratings:")
    for team, stats in ratings.items():
        print(f"\n{team}:")
        print(f"  Attack: {stats['attack_strength']} | Defense: {stats['defense_strength']}")
        print(f"  Form: {stats['form_rating']} | Home Adv: {stats['home_advantage']}")
    
    # Predict a match
    print("\n🎯 Match Prediction:")
    prediction = analyzer.predict_match_outcome('Man City', 'Liverpool')
    for key, value in prediction.items():
        print(f"{key}: {value}")
    
    # Get rankings
    rankings = analyzer.get_team_ranking()
    print("\n📊 Team Rankings:")
    print(rankings[['rank', 'team', 'overall_rating', 'attack_strength', 'defense_strength']].head())
EOF
