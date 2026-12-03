# Online Shopper Purchase Predictor

A Streamlit dashboard that scores a live website session and shows how likely the visitor is to buy. Built for the Machine Learning for Developers module (CAI2C08) at Temasek Polytechnic.

## Business objective
Only about 15.5% of sessions on an online shop end in a purchase, yet marketing spend is spread across every visitor. This app predicts which sessions are likely to convert, so an online retailer can aim offers at the shoppers who can still be swayed and lift conversion from existing traffic.

## Results
Final model: a tuned **Random Forest** on 12 selected features, evaluated on a held-out test set.

| Metric | Result |
|---|---|
| Recall on buyers | 0.796 (catches about 4 in 5 buyers) |
| F1 on buyers | 0.672 |
| Precision on buyers | 0.581 |
| ROC-AUC | 0.93 |

I optimised for recall, not accuracy. Only 15.5% of sessions buy, so accuracy is misleading, and a missed buyer costs more than a wasted nudge. The decision threshold is a business lever: at 0.50 the model catches about 79% of buyers, and lowering it to 0.35 raises that to about 91% for a modest number of extra low-cost nudges.

## The dashboard
The user enters session signals (value of pages viewed, product pages browsed, time on products, bounce rate, exit rate, month of visit) and gets:
- a purchase probability gauge with an intent band (high 50% and above, medium 35% to 50%, low below 35%)
- a suggested action: a discount or free-shipping prompt, a gentle limited-time nudge, or holding spend and using an exit-intent email offer
- an exit-risk signal

## How I built it
1. **Business understanding:** framed the goal as predicting whether a session ends in a purchase (`Revenue`), and chose recall as the main metric before touching the data.
2. **Data understanding:** explored the UCI Online Shoppers Purchasing Intention dataset (12,330 sessions, 18 columns, no missing values). Found a strongly imbalanced target (15.5% buyers), heavily right-skewed behaviour features, and that `PageValues` is by far the strongest driver of a purchase. New visitors convert at a higher rate than returning visitors.
3. **Data preparation:** dropped 125 exact duplicate sessions before splitting so copies could not leak into the test set. Used a stratified 80/20 split to keep the purchase rate equal in both sets. Engineered three ratio features (total pages, average time per product page, product page share). Wrapped all preprocessing in a `Pipeline` and `ColumnTransformer` fitted on training data only.
4. **Modelling:** compared three different model families (Logistic Regression, Random Forest, HistGradientBoosting). Each had a baseline, then a `RandomizedSearchCV` search, then a baseline vs tuned comparison. Tuning lifted Logistic Regression recall from 0.416 and Random Forest recall from 0.555, and the tuned Random Forest reached recall 0.791.
5. **Model choice:** HistGradientBoosting had the highest F1 (0.671), but the Random Forest caught far more buyers (recall 0.79 against 0.63), so it won on the recall-first goal.
6. **Iteration 2, feature selection:** used feature importance to cut 20 features to 12. The smaller model matched or beat the full one (recall 0.791 to 0.796, F1 0.661 to 0.672).
7. **Deployment:** saved the model as `final_model.pkl`, built the Streamlit dashboard with a mall background, tuned the layout, and deployed it on Streamlit Cloud.

## Limitations
Performance comes from a single held-out test set, with no external or time-based validation. The model leans heavily on `PageValues`, so data quality there matters. Next steps are an A/B test of the nudge to measure real conversion uplift, validating across seasons and other stores, and adding session context such as device and campaign.

## Run it
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Files
| File | What it is |
|---|---|
| `online_shoppers_purchase_prediction.ipynb` | Full analysis: EDA, preparation, three models, evaluation, iteration 2 |
| `streamlit_app.py` | The dashboard |
| `final_model.pkl` | The trained Random Forest pipeline |
| `data/online_shoppers_intention.csv` | The dataset |
| `mall_bg.jpg`, `requirements.txt` | Background image and dependencies |

## Data source
Sakar, C. O. and Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository.

## Tech
Python, pandas, NumPy, scikit-learn, joblib, Streamlit.
