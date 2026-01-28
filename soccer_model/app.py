from flask import Flask, render_template, request
import pandas as pd
from betting_model import AdvancedPoissonModel, ConservativeBettingModel  # or your model class

app = Flask(__name__)

# Load CSV
try:
    df = pd.read_csv("matches.csv")
except FileNotFoundError:
    raise FileNotFoundError("matches.csv not found. Make sure it's in the same folder as app.py")

# Initialize the model (choose AdvancedPoissonModel or ConservativeBettingModel)
model = AdvancedPoissonModel()

@app.route("/", methods=["GET", "POST"])
def index():
    results = []

    for _, row in df.iterrows():
        match_data = row.to_dict()
        analysis = model.analyze_match(match_data)

        # Determine recommended bets
        recommended = []

        if analysis['ev_home'] > 0 and analysis['kelly_home'] > 0.01:
            recommended.append(f"HOME @{row['odds_h']:.2f}")
        if analysis['ev_draw'] > 0 and analysis['kelly_draw'] > 0.01:
            recommended.append(f"DRAW @{row['odds_d']:.2f}")
        if analysis['ev_away'] > 0 and analysis['kelly_away'] > 0.01:
            recommended.append(f"AWAY @{row['odds_a']:.2f}")
        if analysis['ev_over'] > 0 and analysis['kelly_over'] > 0.01:
            recommended.append(f"OVER 2.5 @{row['odds_over']:.2f}")
        if analysis['ev_under'] > 0 and analysis['kelly_under'] > 0.01:
            recommended.append(f"UNDER 2.5 @{row['odds_under']:.2f}")
        if analysis['ev_btts_yes'] > 0 and analysis['kelly_btts_yes'] > 0.01:
            recommended.append(f"BTTS YES @{row['odds_btts_yes']:.2f}")
        if analysis['ev_btts_no'] > 0 and analysis['kelly_btts_no'] > 0.01:
            recommended.append(f"BTTS NO @{row['odds_btts_no']:.2f}")

        results.append({
            "match": f"{row['home']} vs {row['away']}",
            "expected_goals": f"{analysis['expected_goals'][0]:.2f} - {analysis['expected_goals'][1]:.2f}",
            "home_prob": f"{analysis['home_prob']*100:.1f}%",
            "draw_prob": f"{analysis['draw_prob']*100:.1f}%",
            "away_prob": f"{analysis['away_prob']*100:.1f}%",
            "over_prob": f"{analysis['over_prob']*100:.1f}%",
            "under_prob": f"{analysis['under_prob']*100:.1f}%",
            "btts_yes_prob": f"{analysis['btts_yes_prob']*100:.1f}%",
            "btts_no_prob": f"{analysis['btts_no_prob']*100:.1f}%",
            "recommended": recommended
        })

    return render_template("index.html", results=results)

if __name__ == "__main__":
    app.run(debug=True)

