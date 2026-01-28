# models/ml_enhancer.py
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import pickle
import warnings
warnings.filterwarnings('ignore')

class MLEnhancedPredictor:
    """Machine learning enhanced soccer predictions"""
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_importance = {}
        
    def create_features(self, match_data: pd.DataFrame) -> pd.DataFrame:
        """
        Create features for ML model
        
        Features include:
        - Team strength metrics
        - Recent form
        - Head-to-head history
        - Market odds
        - Poisson model probabilities
        """
        features = []
        
        for _, match in match_data.iterrows():
            # Basic features
            feature_vector = [
                match['home_avg'], match['away_avg'],
                match['home_concede'], match['away_concede'],
                match['odds_h'], match['odds_d'], match['odds_a'],
                match.get('home_form', 0.5),  # Recent form (0-1)
                match.get('away_form', 0.5),
                match.get('h2h_home', 0.5),  # Head-to-head advantage
                match.get('home_goals_last5', 0),
                match.get('away_goals_last5', 0),
                match.get('home_clean_sheets', 0),
                match.get('away_clean_sheets', 0)
            ]
            
            features.append(feature_vector)
        
        columns = [
            'home_avg', 'away_avg', 'home_concede', 'away_concede',
            'odds_h', 'odds_d', 'odds_a', 'home_form', 'away_form',
            'h2h_home', 'home_goals_last5', 'away_goals_last5',
            'home_clean_sheets', 'away_clean_sheets'
        ]
        
        return pd.DataFrame(features, columns=columns)
    
    def train_models(self, X: pd.DataFrame, y: pd.DataFrame, 
                    outcome_type: str = '1x2') -> Dict:
        """
        Train multiple ML models
        
        Args:
            X: Feature matrix
            y: Target labels
            outcome_type: '1x2', 'over_under', or 'btts'
            
        Returns:
            Dictionary of trained models
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        models = {
            'random_forest': RandomForestClassifier(
                n_estimators=100, max_depth=10, random_state=42
            ),
            'xgboost': xgb.XGBClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42
            ),
            'lightgbm': lgb.LGBMClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42
            ),
            'neural_network': MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=500, random_state=42
            )
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"Training {name}...")
            
            # Train
            model.fit(X_train_scaled, y_train)
            
            # Predict
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)
            
            # Evaluate
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            
            # For binary classification
            if len(np.unique(y)) == 2:
                roc_auc = roc_auc_score(y_test, y_prob[:, 1])
            else:
                roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovo')
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
            
            # Feature importance
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                self.feature_importance[name] = dict(zip(X.columns, importance))
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'roc_auc': roc_auc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
        
        self.models[outcome_type] = results
        return results
    
    def ensemble_predict(self, X: pd.DataFrame, outcome_type: str = '1x2') -> Dict:
        """
        Make ensemble predictions using all trained models
        
        Args:
            X: Feature matrix for prediction
            outcome_type: Which outcome to predict
            
        Returns:
            Dictionary with ensemble predictions and confidence
        """
        if outcome_type not in self.models:
            raise ValueError(f"No models trained for {outcome_type}")
        
        X_scaled = self.scaler.transform(X)
        
        predictions = []
        probabilities = []
        
        for model_name, model_info in self.models[outcome_type].items():
            model = model_info['model']
            
            # Get prediction
            pred = model.predict(X_scaled)
            prob = model.predict_proba(X_scaled)
            
            predictions.append(pred)
            probabilities.append(prob)
        
        # Ensemble by averaging probabilities
        avg_prob = np.mean(probabilities, axis=0)
        
        # For 1X2: return probabilities for each outcome
        if outcome_type == '1x2':
            return {
                'home_prob': avg_prob[:, 0] if avg_prob.shape[1] > 0 else 0,
                'draw_prob': avg_prob[:, 1] if avg_prob.shape[1] > 1 else 0,
                'away_prob': avg_prob[:, 2] if avg_prob.shape[1] > 2 else 0,
                'confidence': np.max(avg_prob, axis=1),
                'ensemble_variance': np.var(probabilities, axis=0).mean(axis=1)
            }
        
        # For binary outcomes (over/under, btts)
        elif outcome_type in ['over_under', 'btts']:
            return {
                'yes_prob': avg_prob[:, 1] if avg_prob.shape[1] > 1 else avg_prob[:, 0],
                'no_prob': 1 - avg_prob[:, 1] if avg_prob.shape[1] > 1 else 1 - avg_prob[:, 0],
                'confidence': np.max(avg_prob, axis=1),
                'ensemble_variance': np.var(probabilities, axis=0).mean(axis=1)
            }
    
    def calibrate_poisson(self, poisson_probs: np.ndarray, 
                         actual_outcomes: np.ndarray) -> Dict:
        """
        Calibrate Poisson model predictions using ML
        
        Args:
            poisson_probs: Probabilities from Poisson model
            actual_outcomes: Actual results (0/1 for binary, 0/1/2 for 1X2)
            
        Returns:
            Calibration model and metrics
        """
        # Create calibration dataset
        X_cal = poisson_probs.reshape(-1, 1)
        y_cal = actual_outcomes
        
        # Train calibration model (logistic regression for simplicity)
        from sklearn.linear_model import LogisticRegression
        
        cal_model = LogisticRegression()
        cal_model.fit(X_cal, y_cal)
        
        # Get calibrated probabilities
        calibrated_probs = cal_model.predict_proba(X_cal)
        
        # Calculate calibration metrics
        from sklearn.calibration import calibration_curve
        
        prob_true, prob_pred = calibration_curve(
            y_cal, calibrated_probs[:, 1] if calibrated_probs.shape[1] > 1 else calibrated_probs[:, 0],
            n_bins=10
        )
        
        calibration_error = np.mean((prob_true - prob_pred) ** 2)
        
        return {
            'calibration_model': cal_model,
            'calibrated_probs': calibrated_probs,
            'calibration_curve': (prob_true, prob_pred),
            'calibration_error': calibration_error,
            'brier_score': self._calculate_brier_score(y_cal, calibrated_probs)
        }
    
    def _calculate_brier_score(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Calculate Brier score for probability predictions"""
        if y_prob.shape[1] == 2:  # Binary
            return np.mean((y_prob[:, 1] - y_true) ** 2)
        else:  # Multi-class
            # One-hot encode true labels
            y_true_onehot = np.zeros_like(y_prob)
            for i, label in enumerate(y_true):
                y_true_onehot[i, label] = 1
            return np.mean((y_prob - y_true_onehot) ** 2)
    
    def save_models(self, filepath: str):
        """Save trained models to disk"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'models': self.models,
                'scaler': self.scaler,
                'feature_importance': self.feature_importance
            }, f)
    
    def load_models(self, filepath: str):
        """Load trained models from disk"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.models = data['models']
            self.scaler = data['scaler']
            self.feature_importance = data['feature_importance']
    
    def feature_importance_analysis(self) -> pd.DataFrame:
        """Analyze and visualize feature importance"""
        importance_data = []
        
        for model_name, importance_dict in self.feature_importance.items():
            for feature, importance in importance_dict.items():
                importance_data.append({
                    'model': model_name,
                    'feature': feature,
                    'importance': importance
                })
        
        df = pd.DataFrame(importance_data)
        
        # Aggregate importance across models
        aggregated = df.groupby('feature')['importance'].agg(['mean', 'std', 'count']).reset_index()
        aggregated = aggregated.sort_values('mean', ascending=False)
        
        return aggregated
