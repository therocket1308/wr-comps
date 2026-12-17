# wr-comps# Who's He Like? NFL Wide Receiver Comps

A similarity engine and web app that finds the most similar NFL wide receiver seasons (2016-2025) to any receiver you pick and explains why they match.

**[Live app](https://wr-comps-yo59ptjhu5q3o59lwnxappd.streamlit.app)**

<img width="1584" height="1392" alt="Screenshot 2026-12-17 at 12 57 56 PM" src="https://github.com/user-attachments/assets/9333f2f7-c6cf-48dd-9fe1-471c5de296b1" />

## What it does
- Pick a receiver and season, and get the closest comps with a match score
- See which features make each comp similar, plus a feature-by-feature comparison chart
- Switch between "play style" and "style + offense" similarity
- Explore a map of every receiver season and download the comps as a CSV
- Every view has a shareable link

## How it works
- **Data:** nflverse (player stats, Next Gen Stats tracking data, rosters, team stats)
- **Features:** rates and shares in four blocks (production, style, physical, team context)
- **Method:** features are standardized within each season, weighted by block, and compared with Euclidean distance (nearest neighbors)
- **Stack:** Python, pandas, NumPy, scikit-learn, Plotly, Streamlit

## Validation
I tested whether comps can predict a receiver's next-season target share and yards per target, using strict out-of-time comps (only seasons that had already happened) against two baselines. Comps beat a "repeat this season" guess slightly but did not beat a simple regression-to-the-mean line, and blending the two did not help. The tool works best for describing and comparing players, not forecasting them.

## Limitations
- Team context is simple and does not adjust for quarterback quality
- Players traded mid-season appear under their last team
- Small samples make some rates noisy

## Run it locally
pip install -r requirements.txt
streamlit run app.py
