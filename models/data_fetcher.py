cat > models/data_fetcher.py << 'EOF'
"""
Data Fetcher for Soccer Betting Model
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import requests
from datetime import datetime
import time

class DataFetcher:
    """Fetch and process soccer data from various sources"""
    
    def __init__(self, cache_duration: int = 300):
        self.cache = {}
        self.cache_duration = cache_duration  # 5 minutes
    
    def fetch_football_data_uk(self, league: str = "E0", season: str = "2324") -> pd.DataFrame:
        """
        Fetch data from football-data.co.uk (free)
        
        League codes:
        - E0: Premier League
        - E1: Championship
        - E2: League 1
        - E3: League 2
        - SP1: La Liga
        - D1: Bundesliga
        - I1: Serie A
        - F1: Ligue 1
        """
        url = f"https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
        
        try:
            print(f"Fetching data from: {url}")
            df = pd.read_csv(url, encoding='ISO-8859-1')
            print(f"Successfully loaded {len(df)} matches")
            
            # Standardize column names
            column_mapping = {
                'HomeTeam': 'home',
                'AwayTeam': 'away',
                'FTHG': 'home_goals',
                'FTAG': 'away_goals',
                'FTR': 'result',
                'Date': 'date',
                'B365H': 'odds_h',
                'B365D': 'odds_d',
                'B365A': 'odds_a',
                'BbAv>2.5': 'odds_over',
                'BbAv<2.5': 'odds_under',
                'BbAvBTTS': 'odds_btts_yes',
                'BbAvNoBTTS': 'odds_btts_no',
                'HS': 'home_shots',
                'AS': 'away_shots',
                'HST': 'home_shots_target',
                'AST': 'away_shots_target'
            }
            
            # Rename columns that exist
            for old_col, new_col in column_mapping.items():
                if old_col in df.columns:
                    df = df.rename(columns={old_col: new_col})
            
            # Convert date
            if 'date' in df.columns:
                try:
                    df['date'] = pd.to_datetime(df['date'], format='%d/%m/%Y', errors='coerce')
                except:
                    try:
                        df['date'] = pd.to_datetime(df['date'], format='%d/%m/%y', errors='coerce')
                    except:
                        df['date'] = pd.to_datetime(df['date'], errors='coerce')
            
            # Calculate additional metrics
            df['total_goals'] = df['home_goals'] + df['away_goals']
            df['goal_difference'] = df['home_goals'] - df['away_goals']
            
            # Add match identifier
            df['match_id'] = df['home'] + '_vs_' + df['away'] + '_' + df['date'].astype(str)
            
            return df
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            # Return empty dataframe with expected columns
            return pd.DataFrame(columns=['home', 'away', 'date', 'home_goals', 'away_goals', 'result'])
    
    def create_sample_data(self, n_matches: int = 100) -> pd.DataFrame:
        """Create realistic sample data for testing"""
        np.random.seed(42)
        
        teams = ['Man City', 'Liverpool', 'Arsenal', 'Chelsea', 'Man Utd', 
                'Tottenham', 'Newcastle', 'Aston Villa', 'Brighton', 'West Ham']
        
        matches = []
        for i in range(n_matches):
            home = np.random.choice(teams)
            away = np.random.choice([t for t in teams if t != home])
            
            # Realistic parameters based on team strength
            if home == 'Man City':
                home_avg = np.random.uniform(2.0, 2.5)
                home_concede = np.random.uniform(0.7, 1.0)
            elif home in ['Liverpool', 'Arsenal']:
                home_avg = np.random.uniform(1.8, 2.2)
                home_concede = np.random.uniform(0.8, 1.2)
            else:
                home_avg = np.random.uniform(1.2, 1.8)
                home_concede = np.random.uniform(1.0, 1.5)
            
            if away == 'Man City':
                away_avg = np.random.uniform(2.0, 2.5)
                away_concede = np.random.uniform(0.7, 1.0)
            elif away in ['Liverpool', 'Arsenal']:
                away_avg = np.random.uniform(1.8, 2.2)
                away_concede = np.random.uniform(0.8, 1.2)
            else:
                away_avg = np.random.uniform(1.2, 1.8)
                away_concede = np.random.uniform(1.0, 1.5)
            
            # Generate realistic odds
            strength_diff = home_avg - away_avg
            if strength_diff > 0.5:
                odds_h = np.random.uniform(1.4, 1.8)
                odds_d = np.random.uniform(4.0, 5.0)
                odds_a = np.random.uniform(5.0, 8.0)
            elif strength_diff < -0.5:
                odds_h = np.random.uniform(5.0, 8.0)
                odds_d = np.random.uniform(4.0, 5.0)
                odds_a = np.random.uniform(1.4, 1.8)
            else:
                odds_h = np.random.uniform(1.8, 2.5)
                odds_d = np.random.uniform(3.2, 3.8)
                odds_a = np.random.uniform(2.5, 4.0)
            
            matches.append({
                'home': home,
                'away': away,
                'date': f'2024-{(i%12)+1:02d}-{(i%28)+1:02d}',
                'home_avg': home_avg,
                'away_avg': away_avg,
                'home_concede': home_concede,
                'away_concede': away_concede,
                'odds_h': round(odds_h, 2),
                'odds_d': round(odds_d, 2),
                'odds_a': round(odds_a, 2),
                'odds_over': round(np.random.uniform(1.5, 2.5), 2),
                'odds_under': round(np.random.uniform(1.5, 2.5), 2),
                'odds_btts_yes': round(np.random.uniform(1.6, 2.2), 2),
                'odds_btts_no': round(np.random.uniform(1.6, 2.2), 2),
                'home_goals': int(np.random.poisson(home_avg)),
                'away_goals': int(np.random.poisson(away_avg)),
                'result': 'H' if np.random.random() > 0.5 else ('D' if np.random.random() > 0.3 else 'A')
            })
        
        df = pd.DataFrame(matches)
        df['total_goals'] = df['home_goals'] + df['away_goals']
        return df
    
    def calculate_team_stats(self, df: pd.DataFrame) -> Dict:
        """Calculate team statistics from match data"""
        if df.empty:
            return {}
        
        team_stats = {}
        
        for _, match in df.iterrows():
            home = match['home']
            away = match['away']
            
            # Initialize team stats if not exists
            if home not in team_stats:
                team_stats[home] = {
                    'games': 0,
                    'goals_scored': 0,
                    'goals_conceded': 0,
                    'wins': 0,
                    'draws': 0,
                    'losses': 0,
                    'home_games': 0,
                    'away_games': 0
                }
            
            if away not in team_stats:
                team_stats[away] = {
                    'games': 0,
                    'goals_scored': 0,
                    'goals_conceded': 0,
                    'wins': 0,
                    'draws': 0,
                    'losses': 0,
                    'home_games': 0,
                    'away_games': 0
                }
            
            # Update home team stats
            team_stats[home]['games'] += 1
            team_stats[home]['home_games'] += 1
            team_stats[home]['goals_scored'] += match['home_goals']
            team_stats[home]['goals_conceded'] += match['away_goals']
            
            # Update away team stats
            team_stats[away]['games'] += 1
            team_stats[away]['away_games'] += 1
            team_stats[away]['goals_scored'] += match['away_goals']
            team_stats[away]['goals_conceded'] += match['home_goals']
            
            # Update results
            result = match.get('result', '')
            if result == 'H':
                team_stats[home]['wins'] += 1
                team_stats[away]['losses'] += 1
            elif result == 'D':
                team_stats[home]['draws'] += 1
                team_stats[away]['draws'] += 1
            elif result == 'A':
                team_stats[home]['losses'] += 1
                team_stats[away]['wins'] += 1
        
        # Calculate averages
        for team, stats in team_stats.items():
            if stats['games'] > 0:
                stats['avg_goals_scored'] = stats['goals_scored'] / stats['games']
                stats['avg_goals_conceded'] = stats['goals_conceded'] / stats['games']
                stats['win_rate'] = stats['wins'] / stats['games']
                stats['loss_rate'] = stats['losses'] / stats['games']
                stats['draw_rate'] = stats['draws'] / stats['games']
            
            if stats['home_games'] > 0:
                stats['home_attack'] = stats.get('avg_goals_scored', 0) * 1.2
                stats['home_defense'] = stats.get('avg_goals_conceded', 0) * 0.8
            
            if stats['away_games'] > 0:
                stats['away_attack'] = stats.get('avg_goals_scored', 0) * 0.8
                stats['away_defense'] = stats.get('avg_goals_conceded', 0) * 1.2
        
        return team_stats
    
    def get_cached_data(self, key: str, max_age: int = None) -> Optional[pd.DataFrame]:
        """Get data from cache"""
        max_age = max_age or self.cache_duration
        
        if key in self.cache:
            timestamp, data = self.cache[key]
            if time.time() - timestamp < max_age:
                return data
        
        return None
    
    def cache_data(self, key: str, data: pd.DataFrame):
        """Cache data"""
        self.cache[key] = (time.time(), data)

# Quick test
if __name__ == "__main__":
    fetcher = DataFetcher()
    
    print("Testing DataFetcher...")
    
    # Create sample data
    sample_df = fetcher.create_sample_data(20)
    print(f"Sample data created: {len(sample_df)} matches")
    print("\nFirst 3 matches:")
    print(sample_df[['home', 'away', 'home_goals', 'away_goals', 'odds_h', 'odds_d', 'odds_a']].head(3))
    
    # Calculate team stats
    team_stats = fetcher.calculate_team_stats(sample_df)
    print(f"\nTeam statistics calculated for {len(team_stats)} teams")
    
    # Show stats for first team
    first_team = list(team_stats.keys())[0]
    print(f"\nStats for {first_team}:")
    for key, value in team_stats[first_team].items():
        if isinstance(value, (int, float)):
            print(f"  {key}: {value:.2f}")
EOF
