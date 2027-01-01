
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import requests
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

DATA_DIR = "features"      # Preprocessed CSVs
MODEL_DIR = "predictions"        # Saved XGBoost models
COMPANIES = [f.replace("_features.csv", "") for f in os.listdir(DATA_DIR) if f.endswith("_features.csv")]
NEWS_API_KEY = "c09d9d4fb6394b76a3f64e17255348d9"

st.set_page_config(page_title="Stock Price Predictor", layout="wide")
st.title("📈 Fincast")
st.subheader("Forecasting finance, empowering decisions.")
            
# Sidebar Inputs
company = st.sidebar.selectbox("Select Company", COMPANIES)
show_news = st.sidebar.checkbox("Show General Financial News")

# Load Data & Model
df = pd.read_csv(os.path.join(DATA_DIR, f"{company}_features.csv"), index_col="Date", parse_dates=True)
model = joblib.load(os.path.join(MODEL_DIR, f"{company}_xgb_model.pkl"))

# Feature Engineering 
df["Return"] = df["Close"].pct_change()
df["MA_7"] = df["Close"].rolling(7).mean()
df["MA_21"] = df["Close"].rolling(21).mean()
df["Volatility_7"] = df["Return"].rolling(7).std()
df["Volatility_21"] = df["Return"].rolling(21).std()
df["High_Low_Spread"] = df["High"] - df["Low"]
df["Open_Close_Change"] = df["Open"] - df["Close"]

# Lag features
for i in range(1, 31):
    df[f"Return_lag{i}"] = df["Return"].shift(i)

df.dropna(inplace=True)

# Exact feature order
feature_cols = ['High', 'Low', 'Open', 'Volume', 'MA_7', 'MA_21', 'Volatility_7',
                'Volatility_21', 'High_Low_Spread', 'Open_Close_Change'] + [f"Return_lag{i}" for i in range(1,31)]
X_latest = df[feature_cols].iloc[[-1]]

# Predict Next-Day Price
next_return = model.predict(X_latest)[0]
last_close = df["Close"].iloc[-1]
predicted_close = last_close * (1 + next_return)

st.subheader(f"{company} Next-Day Prediction")
col1, col2 = st.columns(2)
col1.metric(label="Predicted Close Price", value=f"₹ {predicted_close:.2f}")
col2.metric(label="Predicted Return", value=f"{next_return:.4%}")

# Show Today's OHLC
st.subheader(f"{company} Latest OHLC")
latest_ohlc = df[["Open", "High", "Low", "Close", "Volume"]].iloc[-1]
st.table(latest_ohlc.to_frame().T)

# Historical Price Graph 
st.subheader(f"{company} Historical Prices (Last 2 Years)")

last_two_years = df[df.index >= (df.index.max() - pd.DateOffset(years=2))]

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=last_two_years.index, 
    y=last_two_years["Close"], 
    mode="lines", 
    name="Close Price", 
    line=dict(color="blue")
))

fig.update_layout(
    title=f"{company} Close Price History (Last 2 Years)",
    xaxis_title="Date", 
    yaxis_title="Price",
    template="plotly_dark", 
    height=500
)

st.plotly_chart(fig, use_container_width=True)

# Feature Importance Plot
st.subheader("📊 Feature Importance (XGBoost)")
booster = model.get_booster()
importance = booster.get_score(importance_type="weight")
importance_df = pd.DataFrame({
    "Feature": list(importance.keys()),
    "Importance": list(importance.values())
}).sort_values(by="Importance", ascending=False)

fig_imp = px.bar(importance_df, x="Importance", y="Feature", orientation="h",
                 title="Feature Importance", color="Importance", height=600)
st.plotly_chart(fig_imp, use_container_width=True)

# General Financial News
if show_news:
    st.subheader("📰 General Financial News")
    url = f"https://newsapi.org/v2/top-headlines?category=business&language=en&pageSize=8&apiKey={NEWS_API_KEY}"
    #url = f"https://newsapi.org/v2/top-headlines?country=in&category=business&language=en&pageSize=10&apiKey={NEWS_API_KEY}"

    response = requests.get(url)

    if response.status_code == 200:
        news_data = response.json().get("articles", [])
        if news_data:
            for article in news_data:
                with st.container():
                    st.markdown(f"### [{article['title']}]({article['url']})")
                    if article.get("urlToImage"):
                        st.image(article["urlToImage"], use_container_width=True)
                    st.write(article.get("description", ""))
                    st.caption(f"Source: {article['source']['name']} | Published: {datetime.strptime(article['publishedAt'], '%Y-%m-%dT%H:%M:%SZ').strftime('%d %b %Y, %I:%M %p')}")
                    st.markdown("---")
        else:
            st.warning("No financial news available at the moment.")
    else:
        st.error("❌ Failed to fetch news. Check your API key.")

# Footer

st.markdown("""
---
<div style='text-align: center;'>
    <p>🚀 Made with ❤️ by <b>Mantra Gupta</b></p>
    <p>© No Copyright</p>
    <p>📊 Data Sources: Yahoo Finance, NewsAPI</p>
</div>
""", unsafe_allow_html=True)

# redeploy trigger Tue Aug 26 13:11:14 UTC 2025
# redeploy trigger Tue Aug 26 13:20:32 UTC 2025
# redeploy trigger Wed Aug 27 13:08:07 UTC 2025
# redeploy trigger Thu Aug 28 13:08:36 UTC 2025
# redeploy trigger Fri Aug 29 13:06:56 UTC 2025
# redeploy trigger Sat Aug 30 13:02:34 UTC 2025
# redeploy trigger Sun Aug 31 13:03:24 UTC 2025
# redeploy trigger Mon Sep  1 13:09:36 UTC 2025
# redeploy trigger Tue Sep  2 13:09:45 UTC 2025
# redeploy trigger Wed Sep  3 13:07:25 UTC 2025
# redeploy trigger Thu Sep  4 13:05:21 UTC 2025
# redeploy trigger Fri Sep  5 13:06:07 UTC 2025
# redeploy trigger Sat Sep  6 13:00:55 UTC 2025
# redeploy trigger Sun Sep  7 13:01:27 UTC 2025
# redeploy trigger Mon Sep  8 13:09:51 UTC 2025
# redeploy trigger Tue Sep  9 13:11:05 UTC 2025
# redeploy trigger Wed Sep 10 13:06:53 UTC 2025
# redeploy trigger Thu Sep 11 13:05:45 UTC 2025
# redeploy trigger Fri Sep 12 13:04:55 UTC 2025
# redeploy trigger Sat Sep 13 13:00:31 UTC 2025
# redeploy trigger Sun Sep 14 13:07:23 UTC 2025
# redeploy trigger Mon Sep 15 13:08:05 UTC 2025
# redeploy trigger Tue Sep 16 13:08:11 UTC 2025
# redeploy trigger Wed Sep 17 13:08:03 UTC 2025
# redeploy trigger Thu Sep 18 13:07:46 UTC 2025
# redeploy trigger Fri Sep 19 13:06:55 UTC 2025
# redeploy trigger Sat Sep 20 13:02:37 UTC 2025
# redeploy trigger Sun Sep 21 13:02:16 UTC 2025
# redeploy trigger Mon Sep 22 13:09:13 UTC 2025
# redeploy trigger Tue Sep 23 13:07:52 UTC 2025
# redeploy trigger Wed Sep 24 13:08:13 UTC 2025
# redeploy trigger Thu Sep 25 13:09:05 UTC 2025
# redeploy trigger Fri Sep 26 13:07:31 UTC 2025
# redeploy trigger Sat Sep 27 13:01:22 UTC 2025
# redeploy trigger Sun Sep 28 13:02:25 UTC 2025
# redeploy trigger Mon Sep 29 13:09:59 UTC 2025
# redeploy trigger Tue Sep 30 13:09:45 UTC 2025
# redeploy trigger Wed Oct  1 13:09:56 UTC 2025
# redeploy trigger Thu Oct  2 13:06:27 UTC 2025
# redeploy trigger Fri Oct  3 13:05:39 UTC 2025
# redeploy trigger Sat Oct  4 13:01:18 UTC 2025
# redeploy trigger Sun Oct  5 13:02:00 UTC 2025
# redeploy trigger Mon Oct  6 13:08:51 UTC 2025
# redeploy trigger Tue Oct  7 13:08:54 UTC 2025
# redeploy trigger Wed Oct  8 13:09:18 UTC 2025
# redeploy trigger Thu Oct  9 13:09:49 UTC 2025
# redeploy trigger Fri Oct 10 13:11:41 UTC 2025
# redeploy trigger Sat Oct 11 13:01:46 UTC 2025
# redeploy trigger Sun Oct 12 13:02:25 UTC 2025
# redeploy trigger Mon Oct 13 13:10:03 UTC 2025
# redeploy trigger Tue Oct 14 13:11:33 UTC 2025
# redeploy trigger Wed Oct 15 13:10:53 UTC 2025
# redeploy trigger Thu Oct 16 13:10:38 UTC 2025
# redeploy trigger Fri Oct 17 13:08:24 UTC 2025
# redeploy trigger Sat Oct 18 13:03:07 UTC 2025
# redeploy trigger Sun Oct 19 13:03:07 UTC 2025
# redeploy trigger Mon Oct 20 13:09:33 UTC 2025
# redeploy trigger Tue Oct 21 13:20:30 UTC 2025
# redeploy trigger Wed Oct 22 13:19:49 UTC 2025
# redeploy trigger Thu Oct 23 13:11:31 UTC 2025
# redeploy trigger Fri Oct 24 13:10:56 UTC 2025
# redeploy trigger Sat Oct 25 13:03:01 UTC 2025
# redeploy trigger Sun Oct 26 13:04:27 UTC 2025
# redeploy trigger Mon Oct 27 13:11:11 UTC 2025
# redeploy trigger Tue Oct 28 13:10:35 UTC 2025
# redeploy trigger Wed Oct 29 13:19:37 UTC 2025
# redeploy trigger Thu Oct 30 13:11:03 UTC 2025
# redeploy trigger Fri Oct 31 13:09:43 UTC 2025
# redeploy trigger Sat Nov  1 13:03:35 UTC 2025
# redeploy trigger Sun Nov  2 13:03:05 UTC 2025
# redeploy trigger Mon Nov  3 13:10:54 UTC 2025
# redeploy trigger Tue Nov  4 13:21:15 UTC 2025
# redeploy trigger Wed Nov  5 13:11:45 UTC 2025
# redeploy trigger Thu Nov  6 13:11:10 UTC 2025
# redeploy trigger Fri Nov  7 13:09:02 UTC 2025
# redeploy trigger Sat Nov  8 13:03:56 UTC 2025
# redeploy trigger Sun Nov  9 13:03:55 UTC 2025
# redeploy trigger Mon Nov 10 13:11:31 UTC 2025
# redeploy trigger Tue Nov 11 13:11:42 UTC 2025
# redeploy trigger Wed Nov 12 13:19:51 UTC 2025
# redeploy trigger Thu Nov 13 13:19:38 UTC 2025
# redeploy trigger Fri Nov 14 13:09:41 UTC 2025
# redeploy trigger Sat Nov 15 13:04:21 UTC 2025
# redeploy trigger Sun Nov 16 13:04:21 UTC 2025
# redeploy trigger Mon Nov 17 13:12:43 UTC 2025
# redeploy trigger Tue Nov 18 13:11:37 UTC 2025
# redeploy trigger Wed Nov 19 13:11:30 UTC 2025
# redeploy trigger Thu Nov 20 13:10:40 UTC 2025
# redeploy trigger Fri Nov 21 13:09:10 UTC 2025
# redeploy trigger Sat Nov 22 13:03:34 UTC 2025
# redeploy trigger Sun Nov 23 13:03:33 UTC 2025
# redeploy trigger Mon Nov 24 13:20:01 UTC 2025
# redeploy trigger Tue Nov 25 13:19:54 UTC 2025
# redeploy trigger Wed Nov 26 13:21:52 UTC 2025
# redeploy trigger Thu Nov 27 13:12:18 UTC 2025
# redeploy trigger Fri Nov 28 13:10:29 UTC 2025
# redeploy trigger Sat Nov 29 13:06:37 UTC 2025
# redeploy trigger Sun Nov 30 13:06:51 UTC 2025
# redeploy trigger Mon Dec  1 13:22:02 UTC 2025
# redeploy trigger Tue Dec  2 13:22:39 UTC 2025
# redeploy trigger Wed Dec  3 13:22:10 UTC 2025
# redeploy trigger Thu Dec  4 13:22:51 UTC 2025
# redeploy trigger Fri Dec  5 13:20:35 UTC 2025
# redeploy trigger Sat Dec  6 13:06:46 UTC 2025
# redeploy trigger Sun Dec  7 13:05:42 UTC 2025
# redeploy trigger Mon Dec  8 13:21:20 UTC 2025
# redeploy trigger Tue Dec  9 13:22:39 UTC 2025
# redeploy trigger Wed Dec 10 13:23:33 UTC 2025
# redeploy trigger Thu Dec 11 13:24:42 UTC 2025
# redeploy trigger Fri Dec 12 13:20:50 UTC 2025
# redeploy trigger Sat Dec 13 13:08:15 UTC 2025
# redeploy trigger Sun Dec 14 13:08:16 UTC 2025
# redeploy trigger Mon Dec 15 13:26:08 UTC 2025
# redeploy trigger Tue Dec 16 13:24:40 UTC 2025
# redeploy trigger Wed Dec 17 13:21:56 UTC 2025
# redeploy trigger Thu Dec 18 13:24:10 UTC 2025
# redeploy trigger Fri Dec 19 13:20:06 UTC 2025
# redeploy trigger Sat Dec 20 13:07:53 UTC 2025
# redeploy trigger Sun Dec 21 13:08:46 UTC 2025
# redeploy trigger Mon Dec 22 13:20:57 UTC 2025
# redeploy trigger Tue Dec 23 13:22:28 UTC 2025
# redeploy trigger Wed Dec 24 13:18:45 UTC 2025
# redeploy trigger Thu Dec 25 13:19:13 UTC 2025
# redeploy trigger Fri Dec 26 13:19:37 UTC 2025
# redeploy trigger Sat Dec 27 13:09:36 UTC 2025
# redeploy trigger Sun Dec 28 13:10:46 UTC 2025
# redeploy trigger Mon Dec 29 13:23:52 UTC 2025
# redeploy trigger Tue Dec 30 13:23:03 UTC 2025
# redeploy trigger Wed Dec 31 13:19:49 UTC 2025
# redeploy trigger Thu Jan  1 13:20:10 UTC 2026
# redeploy trigger Fri Jan  2 13:19:40 UTC 2026
# redeploy trigger Sat Jan  3 13:10:10 UTC 2026
# redeploy trigger Sun Jan  4 13:10:56 UTC 2026
# redeploy trigger Mon Jan  5 13:26:37 UTC 2026
# redeploy trigger Tue Jan  6 13:23:36 UTC 2026
# redeploy trigger Wed Jan  7 13:24:52 UTC 2026
# redeploy trigger Thu Jan  8 13:25:39 UTC 2026
# redeploy trigger Fri Jan  9 13:23:56 UTC 2026
# redeploy trigger Sat Jan 10 13:10:09 UTC 2026
# redeploy trigger Sun Jan 11 13:11:02 UTC 2026
# redeploy trigger Mon Jan 12 13:27:28 UTC 2026
# redeploy trigger Tue Jan 13 13:26:32 UTC 2026
# redeploy trigger Wed Jan 14 13:26:14 UTC 2026
# redeploy trigger Thu Jan 15 13:25:29 UTC 2026
# redeploy trigger Fri Jan 16 13:24:21 UTC 2026
# redeploy trigger Sat Jan 17 13:09:44 UTC 2026
# redeploy trigger Sun Jan 18 13:09:58 UTC 2026
# redeploy trigger Mon Jan 19 13:30:09 UTC 2026
# redeploy trigger Tue Jan 20 13:31:10 UTC 2026
# redeploy trigger Wed Jan 21 13:30:02 UTC 2026
# redeploy trigger Thu Jan 22 13:31:09 UTC 2026
# redeploy trigger Fri Jan 23 13:28:16 UTC 2026
# redeploy trigger Sat Jan 24 13:11:12 UTC 2026
# redeploy trigger Sun Jan 25 13:18:56 UTC 2026
# redeploy trigger Mon Jan 26 13:29:44 UTC 2026
# redeploy trigger Tue Jan 27 13:32:18 UTC 2026
# redeploy trigger Wed Jan 28 13:32:41 UTC 2026
# redeploy trigger Thu Jan 29 13:42:24 UTC 2026
# redeploy trigger Fri Jan 30 13:39:55 UTC 2026
# redeploy trigger Sat Jan 31 13:27:12 UTC 2026
# redeploy trigger Sun Feb  1 13:28:59 UTC 2026
# redeploy trigger Mon Feb  2 13:46:31 UTC 2026
# redeploy trigger Tue Feb  3 13:47:35 UTC 2026
# redeploy trigger Wed Feb  4 13:47:07 UTC 2026
# redeploy trigger Thu Feb  5 13:49:59 UTC 2026
# redeploy trigger Fri Feb  6 13:45:11 UTC 2026
# redeploy trigger Sat Feb  7 13:29:06 UTC 2026
# redeploy trigger Sun Feb  8 13:30:11 UTC 2026
# redeploy trigger Mon Feb  9 14:10:45 UTC 2026
# redeploy trigger Tue Feb 10 14:04:23 UTC 2026
# redeploy trigger Wed Feb 11 14:00:47 UTC 2026
# redeploy trigger Thu Feb 12 13:54:37 UTC 2026
# redeploy trigger Fri Feb 13 13:46:30 UTC 2026
# redeploy trigger Sat Feb 14 13:29:30 UTC 2026
# redeploy trigger Sun Feb 15 13:31:11 UTC 2026
# redeploy trigger Mon Feb 16 13:50:30 UTC 2026
# redeploy trigger Tue Feb 17 13:50:50 UTC 2026
# redeploy trigger Wed Feb 18 13:51:49 UTC 2026
# redeploy trigger Thu Feb 19 13:52:34 UTC 2026
# redeploy trigger Fri Feb 20 13:46:28 UTC 2026
# redeploy trigger Sat Feb 21 13:27:58 UTC 2026
# redeploy trigger Sun Feb 22 13:29:10 UTC 2026
# redeploy trigger Mon Feb 23 13:52:14 UTC 2026
# redeploy trigger Tue Feb 24 13:54:46 UTC 2026
# redeploy trigger Wed Feb 25 13:53:45 UTC 2026
# redeploy trigger Thu Feb 26 13:54:00 UTC 2026
# redeploy trigger Fri Feb 27 13:42:47 UTC 2026
# redeploy trigger Sat Feb 28 13:23:04 UTC 2026
# redeploy trigger Sun Mar  1 13:25:23 UTC 2026
# redeploy trigger Mon Mar  2 13:43:55 UTC 2026
# redeploy trigger Tue Mar  3 13:43:04 UTC 2026
# redeploy trigger Wed Mar  4 13:41:04 UTC 2026
# redeploy trigger Thu Mar  5 13:46:12 UTC 2026
# redeploy trigger Fri Mar  6 13:38:35 UTC 2026
# redeploy trigger Sat Mar  7 13:24:23 UTC 2026
# redeploy trigger Sun Mar  8 13:25:55 UTC 2026
# redeploy trigger Mon Mar  9 13:49:24 UTC 2026
# redeploy trigger Tue Mar 10 13:46:39 UTC 2026
# redeploy trigger Wed Mar 11 13:49:07 UTC 2026
# redeploy trigger Thu Mar 12 13:46:26 UTC 2026
# redeploy trigger Fri Mar 13 13:44:09 UTC 2026
# redeploy trigger Sat Mar 14 13:31:02 UTC 2026
# redeploy trigger Sun Mar 15 13:32:33 UTC 2026
# redeploy trigger Mon Mar 16 14:02:53 UTC 2026
# redeploy trigger Tue Mar 17 14:02:11 UTC 2026
# redeploy trigger Wed Mar 18 14:03:31 UTC 2026
# redeploy trigger Thu Mar 19 13:52:17 UTC 2026
# redeploy trigger Fri Mar 20 13:44:54 UTC 2026
# redeploy trigger Sat Mar 21 13:28:10 UTC 2026
# redeploy trigger Sun Mar 22 13:30:09 UTC 2026
# redeploy trigger Mon Mar 23 13:58:56 UTC 2026
# redeploy trigger Tue Mar 24 14:00:18 UTC 2026
# redeploy trigger Wed Mar 25 14:00:05 UTC 2026
# redeploy trigger Thu Mar 26 14:08:18 UTC 2026
# redeploy trigger Fri Mar 27 13:54:41 UTC 2026
# redeploy trigger Sat Mar 28 13:35:54 UTC 2026
# redeploy trigger Sun Mar 29 13:37:54 UTC 2026
# redeploy trigger Mon Mar 30 14:09:09 UTC 2026
# redeploy trigger Tue Mar 31 14:12:08 UTC 2026
# redeploy trigger Wed Apr  1 14:13:27 UTC 2026
# redeploy trigger Thu Apr  2 14:06:11 UTC 2026
# redeploy trigger Fri Apr  3 13:47:08 UTC 2026
# redeploy trigger Sat Apr  4 13:38:07 UTC 2026
# redeploy trigger Sun Apr  5 13:39:28 UTC 2026
# redeploy trigger Mon Apr  6 13:54:38 UTC 2026
# redeploy trigger Tue Apr  7 14:11:00 UTC 2026
# redeploy trigger Wed Apr  8 14:12:21 UTC 2026
# redeploy trigger Thu Apr  9 14:23:56 UTC 2026
# redeploy trigger Fri Apr 10 13:58:38 UTC 2026
# redeploy trigger Sat Apr 11 13:40:32 UTC 2026
# redeploy trigger Sun Apr 12 13:44:43 UTC 2026
# redeploy trigger Mon Apr 13 14:17:20 UTC 2026
# redeploy trigger Tue Apr 14 14:21:22 UTC 2026
# redeploy trigger Wed Apr 15 14:16:40 UTC 2026
# redeploy trigger Thu Apr 16 14:23:22 UTC 2026
# redeploy trigger Fri Apr 17 14:06:05 UTC 2026
# redeploy trigger Sat Apr 18 13:45:54 UTC 2026
# redeploy trigger Sun Apr 19 13:44:19 UTC 2026
# redeploy trigger Mon Apr 20 14:22:37 UTC 2026
# redeploy trigger Tue Apr 21 14:19:27 UTC 2026
# redeploy trigger Wed Apr 22 14:18:39 UTC 2026
# redeploy trigger Thu Apr 23 14:22:06 UTC 2026
# redeploy trigger Fri Apr 24 14:16:12 UTC 2026
# redeploy trigger Sat Apr 25 13:48:15 UTC 2026
# redeploy trigger Sun Apr 26 13:50:14 UTC 2026
# redeploy trigger Mon Apr 27 14:36:54 UTC 2026
# redeploy trigger Tue Apr 28 15:08:55 UTC 2026
# redeploy trigger Wed Apr 29 14:41:31 UTC 2026
# redeploy trigger Thu Apr 30 14:37:16 UTC 2026
# redeploy trigger Fri May  1 14:03:55 UTC 2026
# redeploy trigger Sat May  2 13:56:01 UTC 2026
# redeploy trigger Sun May  3 13:56:43 UTC 2026
# redeploy trigger Mon May  4 14:40:57 UTC 2026
# redeploy trigger Tue May  5 16:31:45 UTC 2026
# redeploy trigger Wed May  6 15:14:37 UTC 2026
# redeploy trigger Thu May  7 15:16:57 UTC 2026
# redeploy trigger Fri May  8 14:25:29 UTC 2026
# redeploy trigger Sat May  9 14:02:01 UTC 2026
# redeploy trigger Sun May 10 14:03:20 UTC 2026
# redeploy trigger Mon May 11 15:47:04 UTC 2026
# redeploy trigger Tue May 12 15:27:01 UTC 2026
# redeploy trigger Wed May 13 15:29:26 UTC 2026
# redeploy trigger Thu May 14 15:09:13 UTC 2026
# redeploy trigger Fri May 15 15:03:52 UTC 2026
# redeploy trigger Sat May 16 14:07:43 UTC 2026
# redeploy trigger Sun May 17 14:08:08 UTC 2026
# redeploy trigger Mon May 18 16:05:34 UTC 2026
# redeploy trigger Tue May 19 16:01:25 UTC 2026
# redeploy trigger Wed May 20 16:09:14 UTC 2026
# redeploy trigger Thu May 21 16:00:25 UTC 2026
# redeploy trigger Fri May 22 15:38:34 UTC 2026
# redeploy trigger Sat May 23 14:11:57 UTC 2026
# redeploy trigger Sun May 24 14:10:16 UTC 2026
# redeploy trigger Mon May 25 15:39:44 UTC 2026
# redeploy trigger Tue May 26 16:29:09 UTC 2026
# redeploy trigger Wed May 27 16:26:35 UTC 2026
# redeploy trigger Thu May 28 16:40:47 UTC 2026
# redeploy trigger Fri May 29 16:26:19 UTC 2026
# redeploy trigger Sat May 30 14:17:11 UTC 2026
# redeploy trigger Sun May 31 14:21:24 UTC 2026
# redeploy trigger Mon Jun  1 18:25:30 UTC 2026
# redeploy trigger Tue Jun  2 17:05:59 UTC 2026
# redeploy trigger Wed Jun  3 17:32:28 UTC 2026
# redeploy trigger Thu Jun  4 16:03:15 UTC 2026
# redeploy trigger Fri Jun  5 15:38:14 UTC 2026
# redeploy trigger Sat Jun  6 14:19:01 UTC 2026
# redeploy trigger Sun Jun  7 14:32:00 UTC 2026
# redeploy trigger Mon Jun  8 16:38:18 UTC 2026
# redeploy trigger Tue Jun  9 15:43:12 UTC 2026
# redeploy trigger Wed Jun 10 16:24:33 UTC 2026
# redeploy trigger Thu Jun 11 16:39:31 UTC 2026
# redeploy trigger Fri Jun 12 15:50:36 UTC 2026
# redeploy trigger Sat Jun 13 14:41:01 UTC 2026
# redeploy trigger Sun Jun 14 14:57:25 UTC 2026
# redeploy trigger Mon Jun 15 17:34:35 UTC 2026
# redeploy trigger Tue Jun 16 17:36:15 UTC 2026
# redeploy trigger Wed Jun 17 16:26:08 UTC 2026
# redeploy trigger Thu Jun 18 16:03:26 UTC 2026
# redeploy trigger Fri Jun 19 15:51:55 UTC 2026
# redeploy trigger Sat Jun 20 14:55:39 UTC 2026
# redeploy trigger Sun Jun 21 15:00:14 UTC 2026
# redeploy trigger Mon Jun 22 17:17:25 UTC 2026
# redeploy trigger Tue Jun 23 15:37:51 UTC 2026
# redeploy trigger Wed Jun 24 15:21:35 UTC 2026
# redeploy trigger Thu Jun 25 15:30:18 UTC 2026
# redeploy trigger Fri Jun 26 15:14:43 UTC 2026
# redeploy trigger Sat Jun 27 14:16:01 UTC 2026
# redeploy trigger Sun Jun 28 14:26:06 UTC 2026
# redeploy trigger Mon Jun 29 16:27:03 UTC 2026
# redeploy trigger Tue Jun 30 15:16:48 UTC 2026
# redeploy trigger Wed Jul  1 15:23:01 UTC 2026
# redeploy trigger Thu Jul  2 14:56:06 UTC 2026
# redeploy trigger Fri Jul  3 14:56:29 UTC 2026
# redeploy trigger Sat Jul  4 14:11:39 UTC 2026
# redeploy trigger Sun Jul  5 14:19:28 UTC 2026
# redeploy trigger Mon Jul  6 16:04:06 UTC 2026
# redeploy trigger Tue Jul  7 15:32:37 UTC 2026
# redeploy trigger Wed Jul  8 14:59:05 UTC 2026
# redeploy trigger Thu Jul  9 15:44:35 UTC 2026
# redeploy trigger Fri Jul 10 15:17:27 UTC 2026
# redeploy trigger Sat Jul 11 14:06:04 UTC 2026
# redeploy trigger Sun Jul 12 14:09:52 UTC 2026
# redeploy trigger Mon Jul 13 15:31:11 UTC 2026
# redeploy trigger Tue Jul 14 14:26:48 UTC 2026
# redeploy trigger Wed Jul 15 14:23:56 UTC 2026
# redeploy trigger Thu Jul 16 14:36:18 UTC 2026
# redeploy trigger Fri Jul 17 14:15:04 UTC 2026
# redeploy trigger Sat Jul 18 14:02:41 UTC 2026
# redeploy trigger Sun Jul 19 14:08:10 UTC 2026
# redeploy trigger Mon Jul 20 14:52:18 UTC 2026
# redeploy trigger Tue Jul 21 14:37:41 UTC 2026
# redeploy trigger Wed Jul 22 14:37:40 UTC 2026
# redeploy trigger Thu Jul 23 14:52:28 UTC 2026
# redeploy trigger Fri Jul 24 14:23:05 UTC 2026
# redeploy trigger Sat Jul 25 14:13:59 UTC 2026
# redeploy trigger Sun Jul 26 14:12:21 UTC 2026
# redeploy trigger Mon Jul 27 15:26:37 UTC 2026
# redeploy trigger Tue Jul 28 15:03:23 UTC 2026
# redeploy trigger Wed Jul 29 15:03:11 UTC 2026
# redeploy trigger Thu Jul 30 14:53:21 UTC 2026
# redeploy trigger Fri Jul 31 15:05:17 UTC 2026
# redeploy trigger Sat Aug  1 14:09:22 UTC 2026
# redeploy trigger Sun Aug  2 14:11:37 UTC 2026
# redeploy trigger Mon Aug  3 15:28:06 UTC 2026
# redeploy trigger Tue Aug  4 15:06:26 UTC 2026
# redeploy trigger Wed Aug  5 14:59:36 UTC 2026
# redeploy trigger Thu Aug  6 14:58:10 UTC 2026
# redeploy trigger Fri Aug  7 13:54:43 UTC 2026
# redeploy trigger Sat Aug  8 13:29:57 UTC 2026
# redeploy trigger Sun Aug  9 13:34:10 UTC 2026
# redeploy trigger Mon Aug 10 14:01:24 UTC 2026
# redeploy trigger Tue Aug 11 14:02:25 UTC 2026
# redeploy trigger Wed Aug 12 14:02:53 UTC 2026
# redeploy trigger Thu Aug 13 14:04:02 UTC 2026
# redeploy trigger Fri Aug 14 13:59:01 UTC 2026
# redeploy trigger Sat Aug 15 13:11:23 UTC 2026
# redeploy trigger Sun Aug 16 13:14:28 UTC 2026
# redeploy trigger Mon Aug 17 13:24:24 UTC 2026
# redeploy trigger Tue Aug 18 13:26:52 UTC 2026
# redeploy trigger Wed Aug 19 13:28:10 UTC 2026
# redeploy trigger Thu Aug 20 13:30:49 UTC 2026
# redeploy trigger Fri Aug 21 13:29:08 UTC 2026
# redeploy trigger Sat Aug 22 13:14:25 UTC 2026
# redeploy trigger Sun Aug 23 13:17:03 UTC 2026
# redeploy trigger Mon Aug 24 13:33:24 UTC 2026
# redeploy trigger Tue Aug 25 13:31:28 UTC 2026
# redeploy trigger Wed Aug 26 13:37:20 UTC 2026
# redeploy trigger Thu Aug 27 22:33:51 UTC 2026
# redeploy trigger Fri Aug 28 22:36:17 UTC 2026
# redeploy trigger Sat Aug 29 16:52:23 UTC 2026
# redeploy trigger Sun Aug 30 16:57:16 UTC 2026
# redeploy trigger Mon Aug 31 19:14:37 UTC 2026
# redeploy trigger Tue Sep  1 16:53:52 UTC 2026
# redeploy trigger Wed Sep  2 16:51:11 UTC 2026
# redeploy trigger Thu Sep  3 16:40:04 UTC 2026
# redeploy trigger Fri Sep  4 16:37:42 UTC 2026
# redeploy trigger Sat Sep  5 15:30:56 UTC 2026
# redeploy trigger Sun Sep  6 15:44:10 UTC 2026
# redeploy trigger Mon Sep  7 17:54:03 UTC 2026
# redeploy trigger Tue Sep  8 16:50:15 UTC 2026
# redeploy trigger Wed Sep  9 16:52:59 UTC 2026
# redeploy trigger Thu Sep 10 16:39:48 UTC 2026
# redeploy trigger Fri Sep 11 16:44:42 UTC 2026
# redeploy trigger Sat Sep 12 15:47:52 UTC 2026
# redeploy trigger Sun Sep 13 16:36:32 UTC 2026
# redeploy trigger Mon Sep 14 18:10:41 UTC 2026
# redeploy trigger Tue Sep 15 17:14:57 UTC 2026
# redeploy trigger Wed Sep 16 17:16:07 UTC 2026
# redeploy trigger Thu Sep 17 17:17:02 UTC 2026
# redeploy trigger Fri Sep 18 16:42:13 UTC 2026
# redeploy trigger Sat Sep 19 16:02:43 UTC 2026
# redeploy trigger Sun Sep 20 16:27:42 UTC 2026
# redeploy trigger Mon Sep 21 18:18:54 UTC 2026
# redeploy trigger Tue Sep 22 17:14:45 UTC 2026
# redeploy trigger Wed Sep 23 17:26:57 UTC 2026
# redeploy trigger Thu Sep 24 17:31:30 UTC 2026
# redeploy trigger Fri Sep 25 17:31:15 UTC 2026
# redeploy trigger Sat Sep 26 16:44:13 UTC 2026
# redeploy trigger Sun Sep 27 17:15:19 UTC 2026
# redeploy trigger Mon Sep 28 19:49:46 UTC 2026
# redeploy trigger Tue Sep 29 18:15:33 UTC 2026
# redeploy trigger Wed Sep 30 18:07:23 UTC 2026
# redeploy trigger Thu Oct  1 18:34:05 UTC 2026
# redeploy trigger Fri Oct  2 18:01:15 UTC 2026
# redeploy trigger Sat Oct  3 16:40:35 UTC 2026
# redeploy trigger Sun Oct  4 16:59:15 UTC 2026
# redeploy trigger Mon Oct  5 20:53:00 UTC 2026
# redeploy trigger Tue Oct  6 18:35:40 UTC 2026
# redeploy trigger Wed Oct  7 19:04:28 UTC 2026
# redeploy trigger Thu Oct  8 19:00:18 UTC 2026
# redeploy trigger Fri Oct  9 18:30:14 UTC 2026
# redeploy trigger Sat Oct 10 17:28:06 UTC 2026
# redeploy trigger Sun Oct 11 17:46:52 UTC 2026
# redeploy trigger Mon Oct 12 21:24:03 UTC 2026
# redeploy trigger Wed Oct 14 17:34:08 UTC 2026
# redeploy trigger Thu Oct 15 17:19:10 UTC 2026
# redeploy trigger Fri Oct 16 16:55:07 UTC 2026
# redeploy trigger Sat Oct 17 15:54:58 UTC 2026
# redeploy trigger Sun Oct 18 16:07:15 UTC 2026
# redeploy trigger Mon Oct 19 18:50:16 UTC 2026
# redeploy trigger Tue Oct 20 17:29:30 UTC 2026
# redeploy trigger Wed Oct 21 17:37:21 UTC 2026
# redeploy trigger Fri Oct 23 17:24:45 UTC 2026
# redeploy trigger Sat Oct 24 16:12:57 UTC 2026
# redeploy trigger Sun Oct 25 16:46:50 UTC 2026
# redeploy trigger Mon Oct 26 18:51:14 UTC 2026
# redeploy trigger Tue Oct 27 18:13:39 UTC 2026
# redeploy trigger Wed Oct 28 18:29:00 UTC 2026
# redeploy trigger Thu Oct 29 18:38:28 UTC 2026
# redeploy trigger Fri Oct 30 18:10:38 UTC 2026
# redeploy trigger Sat Oct 31 17:21:25 UTC 2026
# redeploy trigger Sun Nov  1 18:04:40 UTC 2026
# redeploy trigger Mon Nov  2 21:54:43 UTC 2026
# redeploy trigger Tue Nov  3 19:46:45 UTC 2026
# redeploy trigger Wed Nov  4 20:00:10 UTC 2026
# redeploy trigger Thu Nov  5 20:14:58 UTC 2026
# redeploy trigger Fri Nov  6 19:40:12 UTC 2026
# redeploy trigger Sat Nov  7 17:51:14 UTC 2026
# redeploy trigger Sun Nov  8 18:03:43 UTC 2026
# redeploy trigger Mon Nov  9 22:40:44 UTC 2026
# redeploy trigger Tue Nov 10 20:00:49 UTC 2026
# redeploy trigger Wed Nov 11 19:50:48 UTC 2026
# redeploy trigger Thu Nov 12 20:23:20 UTC 2026
# redeploy trigger Fri Nov 13 20:00:03 UTC 2026
# redeploy trigger Sat Nov 14 18:28:10 UTC 2026
# redeploy trigger Sun Nov 15 19:04:35 UTC 2026
# redeploy trigger Mon Nov 16 22:29:08 UTC 2026
# redeploy trigger Tue Nov 17 21:17:45 UTC 2026
# redeploy trigger Wed Nov 18 20:52:36 UTC 2026
# redeploy trigger Thu Nov 19 20:56:56 UTC 2026
# redeploy trigger Fri Nov 20 20:42:04 UTC 2026
# redeploy trigger Sat Nov 21 19:44:39 UTC 2026
# redeploy trigger Sun Nov 22 19:57:22 UTC 2026
# redeploy trigger Tue Nov 24 00:17:56 UTC 2026
# redeploy trigger Tue Nov 24 22:44:17 UTC 2026
# redeploy trigger Wed Nov 25 21:58:03 UTC 2026
# redeploy trigger Thu Nov 26 21:53:38 UTC 2026
# redeploy trigger Fri Nov 27 21:36:30 UTC 2026
# redeploy trigger Sat Nov 28 20:31:45 UTC 2026
# redeploy trigger Sun Nov 29 20:51:39 UTC 2026
# redeploy trigger Tue Dec  1 03:05:02 UTC 2026
# redeploy trigger Wed Dec  2 11:15:34 UTC 2026
# redeploy trigger Thu Dec  3 15:16:35 UTC 2026
# redeploy trigger Fri Dec  4 21:09:24 UTC 2026
# redeploy trigger Sun Dec  6 20:53:45 UTC 2026
# redeploy trigger Tue Dec  8 02:31:28 UTC 2026
# redeploy trigger Tue Dec  8 23:45:42 UTC 2026
# redeploy trigger Thu Dec 10 03:33:27 UTC 2026
# redeploy trigger Fri Dec 11 06:06:42 UTC 2026
# redeploy trigger Sat Dec 12 06:06:22 UTC 2026
# redeploy trigger Sun Dec 13 04:51:14 UTC 2026
# redeploy trigger Mon Dec 14 03:58:39 UTC 2026
# redeploy trigger Tue Dec 15 10:17:36 UTC 2026
# redeploy trigger Wed Dec 16 06:06:04 UTC 2026
# redeploy trigger Wed Dec 16 21:22:12 UTC 2026
# redeploy trigger Thu Dec 17 18:02:07 UTC 2026
# redeploy trigger Fri Dec 18 17:52:09 UTC 2026
# redeploy trigger Sat Dec 19 17:16:31 UTC 2026
# redeploy trigger Sun Dec 20 17:29:37 UTC 2026
# redeploy trigger Mon Dec 21 21:17:01 UTC 2026
# redeploy trigger Tue Dec 22 19:36:34 UTC 2026
# redeploy trigger Wed Dec 23 19:16:50 UTC 2026
# redeploy trigger Thu Dec 24 19:12:40 UTC 2026
# redeploy trigger Fri Dec 25 18:58:19 UTC 2026
# redeploy trigger Sat Dec 26 17:50:08 UTC 2026
# redeploy trigger Sun Dec 27 18:13:46 UTC 2026
# redeploy trigger Mon Dec 28 22:56:31 UTC 2026
# redeploy trigger Tue Dec 29 20:25:12 UTC 2026
# redeploy trigger Wed Dec 30 23:32:19 UTC 2026
# redeploy trigger Thu Dec 31 20:09:44 UTC 2026
# redeploy trigger Fri Jan  1 20:24:57 UTC 2027
