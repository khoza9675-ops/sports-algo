# app.py
from flask import Flask, render_template, request, jsonify
import pandas as pd
from models.poisson_v3 import AdvancedPoissonModelV3
from models.backtesting.backtester import Backtester
from models.monte_carlo.monte_carlo import MonteCarloSimulator
from models.odds_validator.odds_validator import OddsValidator
from models.data_fetcher.data_fetcher import LiveDataFetcher
from models.ml_enhancer.ml_enhancer import MLEnhancedPredictor

app = Flask(__name__)

# Initialize models
poisson_model = AdvancedPoissonModelV3(conservative=True)
backtester = Backtester(initial_bankroll=1000)
monte_carlo = MonteCarloSimulator(n_simulations=500)
odds_validator = OddsValidator()
data_fetcher = LiveDataFetcher()
ml_enhancer = MLEnhancedPredictor()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_match():
    data = request.json
    analysis = poisson_model.analyze_match(data)
    
    # ML enhancement
    try:
        ml_features = ml_enhancer.create_features(pd.DataFrame([data]))
        ml_prediction = ml_enhancer.ensemble_predict(ml_features, '1x2')
        analysis['ml_enhancement'] = ml_prediction
    except:
        analysis['ml_enhancement'] = None
    
    return jsonify(analysis)

@app.route('/backtest', methods=['POST'])
def run_backtest():
    data = request.json
    df = pd.DataFrame(data['matches'])
    results = backtester.run_backtest(
        poisson_model, 
        df, 
        bet_fraction=data.get('bet_fraction', 0.25),
        min_ev=data.get('min_ev', 0.0)
    )
    return jsonify(results)

@app.route('/montecarlo', methods=['POST'])
def run_monte_carlo():
    data = request.json
    df = pd.DataFrame(data['matches'])
    simulation = monte_carlo.simulate_season(
        poisson_model,
        df,
        initial_bankroll=data.get('bankroll', 1000),
        bet_fraction=data.get('bet_fraction', 0.25)
    )
    analysis = monte_carlo.analyze_simulation()
    return jsonify({
        'simulation_results': simulation.to_dict('records'),
        'analysis': analysis
    })

@app.route('/odds/validate', methods=['POST'])
def validate_odds():
    data = request.json
    odds_dict = data['odds']
    
    overrounds = {bookie: odds_validator.calculate_overround(*odds) for bookie, odds in odds_dict.items()}
    arbitrage = odds_validator.find_arbitrage(odds_dict)
    
    return jsonify({
        'overrounds': overrounds,
        'arbitrage_opportunities': arbitrage[:5]
    })

@app.route('/odds/live', methods=['GET'])
def get_live_odds():
    source = request.args.get('source', 'football_data')
    if source == 'football_data':
        df = data_fetcher.fetch_football_data_uk()
    else:
        df = data_fetcher.fetch_odds_api()
    return jsonify(df.to_dict('records'))

@app.route('/train/ml', methods=['POST'])
def train_ml_model():
    data = request.json
    df = pd.DataFrame(data['training_data'])
    X = ml_enhancer.create_features(df)
    y = df['outcome']
    results = ml_enhancer.train_models(X, y, outcome_type=data.get('outcome_type', '1x2'))
    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True, port=5000)

