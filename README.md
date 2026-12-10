# Tourism Experience Analytics

Classification, prediction and recommendation system built on tourism visit data (Bali, Malang and Yogyakarta attractions, 2013 to 2022). Built as a Labmentix project.

## What it does

| Task | Target | Best model | Result (held-out 20%) |
|---|---|---|---|
| Regression | Attraction rating (1 to 5) | Random Forest | R² 0.130, RMSE 0.905 |
| Classification | Visit mode (Business, Couples, Family, Friends, Solo) | Random Forest | Accuracy 0.606, Macro F1 0.499 with 300 trees; deployed lighter model (100 trees) gets Accuracy 0.591, Macro F1 0.485 (majority-class baseline accuracy 0.409) |
| Recommendation | Ranked attractions | SVD + content-based hybrid; segment-based for new users | RMSE 0.908 (item-mean baseline 0.909) |

## Streamlit app

- **Predict & Recommend:** enter location, attraction, month and optional past visits to get a predicted visit mode, an expected rating and top attractions for that traveller segment.
- **Existing User:** hybrid recommendations for a User ID from the dataset.
- **Dashboard:** top attractions, ratings by attraction type, source countries, user segments and yearly trend.

## Key findings

- 79% of ratings are 4 or 5, so rating prediction has limited signal (R² about 0.13).
- Business is only about 1% of visits, so its precision stays low even with class weights.
- Adding a user's earlier visit modes lifted classification Macro F1 from about 0.31 to about 0.49.
- Data is very sparse (33,530 users, 30 attractions, about 1.35 ratings per user), so collaborative filtering barely beats the item-mean baseline.
- Visits peak in 2016 and fall to almost zero after 2020.

## Data notes

- `AttractionCityId` in the Item table does not match the City table; it was mapped to Bali, Malang (East Java) and Yogyakarta using attraction names and addresses.
- Rating averages used as features are computed on the training split only, to avoid target leakage.
- The deployed app uses a lighter Random Forest (100 trees) to stay within GitHub's file-size limit.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Files

`app.py`, `requirements.txt`, `clf_model.joblib`, `reg_model.joblib`, `bundle.joblib`, `dashboard_data.csv`
