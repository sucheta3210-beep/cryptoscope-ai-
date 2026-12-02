import os, math, sqlite3, time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "data", "cryptoscope.db")
CG_BASE = "https://api.coingecko.com/api/v3"

st.set_page_config(page_title="CryptoScope AI", page_icon="₿", layout="wide")
st.markdown("""
<style>
.main {background:#0b1020}
[data-testid="stMetric"] {background:#121a2d;padding:14px;border-radius:12px;border:1px solid #26324b}
.block-container {padding-top:1.4rem}
.small-muted {color:#9aa8c7}
</style>
""", unsafe_allow_html=True)

def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS market_history (
        coin_id TEXT, symbol TEXT, name TEXT, ts INTEGER, price REAL,
        market_cap REAL, volume REAL, PRIMARY KEY(coin_id, ts))""")
    con.execute("""CREATE TABLE IF NOT EXISTS coin_snapshot (
        coin_id TEXT PRIMARY KEY, symbol TEXT, name TEXT, rank INTEGER,
        price REAL, market_cap REAL, volume REAL, change_24h REAL, fetched_at TEXT)""")
    con.commit()
    return con

def cg_headers():
    key = st.session_state.get("cg_key", "").strip()
    return {"x-cg-demo-api-key": key} if key else {}

def api_get(url, params=None):
    r = requests.get(url, params=params, headers=cg_headers(), timeout=30)
    if r.status_code == 429:
        raise RuntimeError("CoinGecko rate limit reached. Wait a minute or add an API key in Settings.")
    r.raise_for_status()
    return r.json()

def fetch_top100():
    data = api_get(f"{CG_BASE}/coins/markets", {
        "vs_currency":"usd", "order":"market_cap_desc", "per_page":100,
        "page":1, "sparkline":"false", "price_change_percentage":"24h,7d,30d"
    })
    now = datetime.now(timezone.utc).isoformat()
    con = db()
    con.execute("DELETE FROM coin_snapshot")
    for x in data:
        con.execute("""INSERT OR REPLACE INTO coin_snapshot VALUES (?,?,?,?,?,?,?,?,?)""",
            (x["id"], x.get("symbol","").upper(), x.get("name",""), x.get("market_cap_rank"),
             x.get("current_price"), x.get("market_cap"), x.get("total_volume"),
             x.get("price_change_percentage_24h"), now))
    con.commit(); con.close()
    return len(data)

def load_snapshot():
    con=db()
    df=pd.read_sql_query("SELECT * FROM coin_snapshot ORDER BY rank", con)
    con.close()
    return df

def fetch_history(coin_id, days="max"):
    data=api_get(f"{CG_BASE}/coins/{coin_id}/market_chart", {"vs_currency":"usd","days":days,"interval":"daily"})
    prices=pd.DataFrame(data.get("prices",[]),columns=["ts","price"])
    caps=pd.DataFrame(data.get("market_caps",[]),columns=["ts","market_cap"])
    vols=pd.DataFrame(data.get("total_volumes",[]),columns=["ts","volume"])
    if prices.empty: raise RuntimeError("No historical price data returned.")
    df=prices.merge(caps,on="ts",how="left").merge(vols,on="ts",how="left")
    df["ts"]=(df["ts"]/1000).astype(int)
    df["coin_id"]=coin_id
    return df

def save_history(coin_id, symbol, name, df):
    con=db()
    rows=[(coin_id,symbol,name,int(r.ts),float(r.price),
           None if pd.isna(r.market_cap) else float(r.market_cap),
           None if pd.isna(r.volume) else float(r.volume)) for r in df.itertuples()]
    con.executemany("INSERT OR REPLACE INTO market_history VALUES (?,?,?,?,?,?,?)",rows)
    con.commit(); con.close()

def read_history(coin_id):
    con=db()
    df=pd.read_sql_query("SELECT * FROM market_history WHERE coin_id=? ORDER BY ts", con, params=(coin_id,))
    con.close()
    if not df.empty:
        df["date"]=pd.to_datetime(df.ts,unit="s",utc=True).dt.tz_convert(None)
    return df

def features(df):
    x=df.copy()
    x["ret1"]=x.price.pct_change()
    x["ret7"]=x.price.pct_change(7)
    x["ret30"]=x.price.pct_change(30)
    x["vol7"]=x.ret1.rolling(7).std()
    x["vol30"]=x.ret1.rolling(30).std()
    x["ma7"]=x.price/x.price.rolling(7).mean()-1
    x["ma30"]=x.price/x.price.rolling(30).mean()-1
    x["ma90"]=x.price/x.price.rolling(90).mean()-1
    x["volume_change"]=x.volume.pct_change().replace([np.inf,-np.inf],np.nan)
    x["target30"]=x.price.shift(-30)/x.price-1
    return x.replace([np.inf,-np.inf],np.nan)

def mc_forecast(prices, years=10, paths=1200):
    rets=np.log(prices).diff().dropna()
    if len(rets)<60: raise ValueError("At least 60 daily observations are required.")
    # Shrink estimated drift toward zero to reduce unstable long-horizon extrapolation.
    mu=float(rets.mean()*365)
    vol=float(rets.std()*np.sqrt(365))
    mu_shrunk=mu*0.25
    rng=np.random.default_rng(42)
    n=years*365
    sims=np.empty((n+1,paths),dtype=np.float32)
    sims[0,:]=float(prices.iloc[-1])
    shocks=rng.normal((mu_shrunk-0.5*vol**2)/365,vol/np.sqrt(365),(n,paths))
    sims[1:]=sims[0]*np.exp(np.cumsum(shocks,axis=0))
    idx=np.arange(0,n+1,365)
    out=[]
    for y,i in enumerate(idx):
        vals=sims[i]
        out.append({"year":y,"p10":np.percentile(vals,10),"p25":np.percentile(vals,25),
                    "median":np.percentile(vals,50),"p75":np.percentile(vals,75),
                    "p90":np.percentile(vals,90)})
    return pd.DataFrame(out),mu,vol

def ml_30day(df):
    f=features(df).dropna()
    cols=["ret1","ret7","ret30","vol7","vol30","ma7","ma30","ma90","volume_change"]
    if len(f)<180: raise ValueError("Need at least ~210 daily rows for the 30-day ML model.")
    X=f[cols]; y=f["target30"]
    split=int(len(f)*0.8)
    model=RandomForestRegressor(n_estimators=250,max_depth=6,min_samples_leaf=5,
                                random_state=42,n_jobs=-1)
    model.fit(X.iloc[:split],y.iloc[:split])
    pred=model.predict(X.iloc[split:])
    mae=mean_absolute_error(y.iloc[split:],pred)
    model.fit(X,y)
    latest=features(df).dropna().iloc[[-1]]
    forecast=float(model.predict(latest[cols])[0])
    return forecast,mae,model.feature_importances_,cols

def money(v):
    if pd.isna(v): return "—"
    if abs(v)>=1e12: return f"${v/1e12:,.2f}T"
    if abs(v)>=1e9: return f"${v/1e9:,.2f}B"
    if abs(v)>=1e6: return f"${v/1e6:,.2f}M"
    if abs(v)>=1: return f"${v:,.2f}"
    return f"${v:.6f}"

if "cg_key" not in st.session_state: st.session_state.cg_key=""
st.title("₿ CryptoScope AI")
st.caption("Historical crypto intelligence • Top 100 market monitor • Probabilistic forecasting")
with st.sidebar:
    st.header("Control centre")
    st.session_state.cg_key=st.text_input("CoinGecko Demo API key (optional)",value=st.session_state.cg_key,type="password")
    st.caption("A key improves access/rate limits. Data availability depends on your CoinGecko plan.")
    if st.button("Refresh top 100",use_container_width=True):
        try:
            with st.spinner("Fetching current top 100…"):
                n=fetch_top100()
            st.success(f"Updated {n} coins.")
        except Exception as e: st.error(str(e))
    st.divider()
    st.markdown("**Data coverage**")
    st.caption("Market data: CoinGecko API. On-chain, macro and sentiment feeds are not silently fabricated; they are marked as future integrations.")

snap=load_snapshot()
if snap.empty:
    st.info("Start by clicking **Refresh top 100** in the sidebar. An internet connection is required.")
    st.stop()

totalcap=snap.market_cap.sum()
vol=snap.total_volume.sum()
a,b,c,d=st.columns(4)
a.metric("Tracked assets",f"{len(snap)}")
b.metric("Top-100 combined cap",money(totalcap))
c.metric("24h reported volume",money(vol))
d.metric("Positive 24h movers",f"{int((snap.change_24h>0).sum())}/{len(snap)}")

tab1,tab2,tab3,tab4,tab5=st.tabs(["Market overview","Coin explorer","AI forecast lab","Research & data","Settings"])

with tab1:
    st.subheader("Top 100 by market capitalization")
    q=st.text_input("Search coin",placeholder="Bitcoin, ETH, Solana…",key="market_search")
    view=snap.copy()
    if q: view=view[view.name.str.contains(q,case=False,na=False)|view.symbol.str.contains(q,case=False,na=False)]
    st.dataframe(view[["rank","name","symbol","price","market_cap","total_volume","change_24h"]].rename(
        columns={"rank":"Rank","name":"Coin","symbol":"Ticker","price":"Price USD","market_cap":"Market cap","total_volume":"24h volume","change_24h":"24h %"}),
        use_container_width=True,hide_index=True)
    fig=go.Figure(go.Bar(x=snap.head(20).symbol,y=snap.head(20).market_cap,name="Market cap"))
    fig.update_layout(title="Top 20 market caps",template="plotly_dark",height=380,xaxis_title="Ticker",yaxis_title="USD")
    st.plotly_chart(fig,use_container_width=True)

with tab2:
    st.subheader("Historical coin explorer")
    options={f'{r["name"]} ({r["symbol"]})':r["coin_id"] for _,r in snap.iterrows()}
    selected=st.selectbox("Choose cryptocurrency",list(options.keys()))
    coin_id=options[selected]
    row=snap[snap.coin_id==coin_id].iloc[0]
    h1,h2,h3=st.columns(3)
    h1.metric("Current price",money(row.price))
    h2.metric("Market cap",money(row.market_cap))
    h3.metric("24h change",f'{row.change_24h:.2f}%' if pd.notna(row.change_24h) else "—")
    days=st.selectbox("History range",["max","365","180","90"],index=0,format_func=lambda x:"Maximum available" if x=="max" else f"Last {x} days")
    if st.button("Download / update historical data",key="hist"):
        try:
            with st.spinner("Downloading market history…"):
                hist=fetch_history(coin_id,days)
                save_history(coin_id,row.symbol,row["name"],hist)
            st.success(f"Saved {len(hist):,} daily observations.")
        except Exception as e: st.error(str(e))
    hist=read_history(coin_id)
    if hist.empty:
        st.warning("No local history yet. Download it above.")
    else:
        fig=make_subplots(specs=[[{"secondary_y":True}]])
        fig.add_trace(go.Scatter(x=hist.date,y=hist.price,name="Price",line=dict(width=1.5)),secondary_y=False)
        fig.add_trace(go.Bar(x=hist.date,y=hist.volume,name="Volume",opacity=.25),secondary_y=True)
        fig.update_layout(template="plotly_dark",height=480,title=f"{selected} — stored daily market history")
        fig.update_yaxes(title_text="Price USD",secondary_y=False)
        fig.update_yaxes(title_text="Volume USD",secondary_y=True)
        st.plotly_chart(fig,use_container_width=True)
        st.download_button("Export history as CSV",hist.to_csv(index=False).encode(),file_name=f"{coin_id}_history.csv",mime="text/csv")

with tab3:
    st.subheader("AI forecasting laboratory")
    st.warning("Forecasts are uncertain scenarios, not reliable knowledge of future prices. Ten-year intervals can become extremely wide. This model is an experimental baseline, not investment advice.")
    options={f'{r["name"]} ({r["symbol"]})':r["coin_id"] for _,r in snap.iterrows()}
    forecast_coin=st.selectbox("Asset to forecast",list(options.keys()),key="forecast_coin")
    fid=options[forecast_coin]
    fh=read_history(fid)
    if fh.empty:
        st.info("Download this coin's history in the Coin explorer tab first.")
    else:
        st.caption(f"Local history: {len(fh):,} observations • through {fh.date.max().date()}")
        if st.button("Run forecast models"):
            try:
                with st.spinner("Training and simulating…"):
                    proj,mu,volatility=mc_forecast(fh.price,10)
                    ml,mae,imp,cols=ml_30day(fh)
                st.session_state["forecast_result"]=(proj,mu,volatility,ml,mae,imp,cols,float(fh.price.iloc[-1]))
            except Exception as e: st.error(str(e))
        if "forecast_result" in st.session_state:
            proj,mu,volatility,ml,mae,imp,cols,last=st.session_state["forecast_result"]
            x1,x2,x3=st.columns(3)
            x1.metric("Experimental ML 30-day return",f"{ml*100:+.2f}%")
            x2.metric("Historical test MAE",f"{mae*100:.2f}% return")
            x3.metric("Annualized historical volatility",f"{volatility*100:.1f}%")
            st.caption(f"Drift estimate before shrinkage: {mu*100:.1f}% annualized. Forecast engine shrinks this estimate toward zero.")
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=proj.year,y=proj.p90,mode="lines",line=dict(width=0),showlegend=False))
            fig.add_trace(go.Scatter(x=proj.year,y=proj.p10,mode="lines",fill="tonexty",name="10th–90th percentile range"))
            fig.add_trace(go.Scatter(x=proj.year,y=proj.median,mode="lines+markers",name="Median scenario"))
            fig.add_trace(go.Scatter(x=proj.year,y=proj.p25,mode="lines",line=dict(dash="dot"),name="25th percentile"))
            fig.add_trace(go.Scatter(x=proj.year,y=proj.p75,mode="lines",line=dict(dash="dot"),name="75th percentile"))
            fig.update_layout(template="plotly_dark",title="10-year Monte Carlo scenarios (USD)",xaxis_title="Years from now",yaxis_title="Price USD",height=500)
            st.plotly_chart(fig,use_container_width=True)
            st.dataframe(proj.style.format({c:"${:,.6g}" for c in ["p10","p25","median","p75","p90"]}),use_container_width=True,hide_index=True)
            importance=pd.DataFrame({"Feature":cols,"Importance":imp}).sort_values("Importance",ascending=False)
            st.bar_chart(importance.set_index("Feature"))
            st.download_button("Export forecast scenarios CSV",proj.to_csv(index=False).encode(),file_name="10_year_scenarios.csv",mime="text/csv")

with tab4:
    st.subheader("Research data inventory")
    st.markdown("""
    | Dataset | Current implementation | Notes |
    |---|---|---|
    | Top-100 snapshot | Connected | CoinGecko current ranking |
    | Daily price / market cap / volume | Connected | Download per asset; historical depth depends on API plan |
    | Historical rank / delisted assets | Planned | Requires archived daily ranking snapshots |
    | Technical indicators | Derived | Calculated from downloaded market history |
    | On-chain metrics | Not yet connected | Requires chain-specific/provider APIs |
    | Macro indicators | Not yet connected | Rates, inflation, DXY, equity benchmarks |
    | Sentiment / news | Not yet connected | Requires licensed or source-specific feeds |
    | Derivatives | Not yet connected | Funding, open interest, liquidations |
    | DeFi TVL | Planned | DefiLlama integration |
    """)
    st.info("The first release intentionally labels unavailable datasets instead of filling them with invented values.")
    st.subheader("Local database")
    con=db()
    count=con.execute("SELECT COUNT(*) FROM market_history").fetchone()[0]
    assets=con.execute("SELECT COUNT(DISTINCT coin_id) FROM market_history").fetchone()[0]
    con.close()
    z1,z2=st.columns(2); z1.metric("Stored daily rows",f"{count:,}"); z2.metric("Coins with history",assets)

with tab5:
    st.subheader("Settings & methodology")
    st.markdown("""
    **Data provider:** CoinGecko public API. Add a Demo API key in the sidebar if required by current access limits.

    **Storage:** SQLite database in `data/cryptoscope.db`; remains on this computer.

    **10-year engine:** Monte Carlo geometric-Brownian-motion scenario simulation using historical log-return volatility and a heavily shrunk drift estimate. This is a baseline uncertainty model, not a claim that returns are normally distributed or stationary.

    **30-day ML model:** Random Forest trained on lagged return, volatility, moving-average and volume features. A chronological holdout is used for a basic error estimate. This is not yet a full walk-forward backtest.

    **Important limitations:** API coverage varies by asset and plan; top-100 snapshots begin when you collect them; current top 100 is not the same as historical top 100; stablecoin pegs, token migrations, splits, delistings and survivorship bias need additional handling.
    """)
    st.download_button("Export current top-100 snapshot CSV",snap.to_csv(index=False).encode(),file_name="cryptoscope_top100.csv",mime="text/csv")
