# STOCK PERFORMANCE AND RISK ANALYSIS PROJECT

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import datetime as dt
import mplfinance as mpf

stock = input("Enter stock ticker: ").upper()
market = "^NSEI"

start = dt.datetime(2005, 4, 1)
end = dt.datetime(2025, 3, 31)

stock_df = yf.download(stock, start, end)
market_df = yf.download(market, start, end)

stock_df = stock_df.apply(pd.to_numeric)
market_df = market_df.apply(pd.to_numeric)

# 1. DAILY RETURNS
stock_df["Return"] = stock_df["Close"].pct_change()

market_df["Return"] = market_df["Close"].pct_change()

# 2. ANNUAL RETURNS OF STOCK
annual_return = stock_df["Return"].mean() * 252

# 3. VOLATILITY OF STOCK
annual_volatility = stock_df["Return"].std() * np.sqrt(252)

# 4. CAGR (COMPOUNDED ANNUAL GROWTH RATE)

begin_value = stock_df["Close"].iloc[0]
end_value = stock_df["Close"].iloc[-1]

years = 20

cagr = ((end_value / begin_value) ** (1/years)) - 1 

# 5. SHARPE RATIO

risk_free_rate = 6.74 / 100 #(10 YEAR GSEC BOND YIELD)

sharpe_ratio = (annual_return - risk_free_rate) / annual_volatility

# 6. BETA
combined = pd.concat([stock_df["Return"], market_df["Return"]], axis=1)

combined.columns = ["Stock", "Market"]

covariance = combined["Stock"].cov(combined["Market"])
market_variance = np.var(combined["Market"])

beta = covariance / market_variance

# 7. CORRELATION

correlation = combined["Stock"].corr(combined["Market"])

# 8. ROLLING 1 YEAR VOLATILITY

stock_df["Rolling Volatility"] = (stock_df["Return"].rolling(window=252).std()) * np.sqrt(252)

# 9. 100 DAY MOVING AVERAGE
stock_df["100Day_Moving_Average"] = stock_df["Close"].rolling(window=100).mean()

# 10. MAXIMUM DRAWDOWN (20 YEARS)

stock_df["Cumulative"] = (1 + stock_df["Return"]).cumprod()

stock_df["Peak"] = stock_df["Cumulative"].cummax()

stock_df["Drawdown"] = (stock_df["Cumulative"] / stock_df["Peak"]) - 1

max_drawdown = stock_df["Drawdown"].min()

# 11. ALPHA
market_return = market_df["Return"].mean() * 252

expected_return = risk_free_rate + beta * (market_return - risk_free_rate)

alpha = annual_return - expected_return

# 12. VALUE AT RISK

stock_df["Return"] = stock_df["Return"].dropna()

var_95 = np.percentile(stock_df["Return"], 5)
var_90 = np.percentile(stock_df["Return"], 10)
var_85 = np.percentile(stock_df["Return"], 15)

# 13. CALMAR RATIO

calmar_ratio = cagr / abs(max_drawdown)

# CANDLESTICK CHART LAST 3 MONTHS

end = dt.datetime.now()

start = end - dt.timedelta(days=90)

recent_df = yf.download(stock, start, end)

recent_df.columns = recent_df.columns.droplevel(0)
recent_df.dropna()

recent_df.columns = ["Open", "High", "Low", "Close", "Volume"]

mpf.plot(recent_df, type="candlestick", style="yahoo", title="3 MONTH CANDLESTICK CHART", volume=True)

# PRICE CHART 20 YEARS

plt.plot(stock_df["Close"])
plt.grid(False)
plt.title("20 YEAR PRICE TREND")
plt.xlabel("DATES")
plt.ylabel("PRICE")
plt.show()

# ROLLING VOLATILITY
plt.plot(stock_df["Rolling Volatility"])
plt.grid(False)
plt.title("1 YEAR ROLLING VOLATILITY")
plt.xlabel("DATE")
plt.ylabel("1 YEAR ROLLLING VOLATILITY")
plt.show()

# MOVING AVERAGE
plt.plot(stock_df["100Day_Moving_Average"])
plt.title("100 DAY MOVING AVERAGE")
plt.grid(False)
plt.xlabel("DATE")
plt.ylabel("PRICE")
plt.show()

# RETURNS
plt.plot(stock_df["Return"])
plt.grid(False)
plt.title("DAILY RETURN")
plt.xlabel("PRICE")
plt.ylabel("DAILY RETURN")
plt.show()

# DRAWDOWN
plt.plot(stock_df["Drawdown"])
plt.grid(False)
plt.title("DRAWDOWN OVER TIME")
plt.xlabel("DATE")
plt.ylabel("DRAWDOWN")
plt.show()

# SUMMARY
summary = {"Annual Return": f"{round(annual_return * 100, 2)}%", "Annual Volatility": f"{round(annual_volatility * 100, 2)}%", "CAGR": f"{round(cagr * 100, 2)}%", "Sharpe Ratio": round(sharpe_ratio, 2), "Beta": round(beta, 2), "Correlation": round(correlation, 2), "Maximum Drawdown": f"{round(max_drawdown * 100, 2)}%", "Alpha": round(alpha, 2), "VAR 95%": f"{round(var_95 * 100, 2)}%","VAR 90%": f"{round(var_90 * 100, 2)}%", "VAR 85%": f"{round(var_85 * 100, 2)}%", "Calmar Ratio": round(calmar_ratio, 2)}

df_summary = pd.DataFrame(summary)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
df_summary = df_summary.T
print(df_summary)

# SATISITICS FOR RISK ANALYSIS

# AVERAGE RETURN
Mean = stock_df["Return"].mean() * 100

# MEDIAN RETURN
Median = stock_df["Return"].median() * 100

# STANDARD DEVIATION
Standard_Deviation = stock_df["Return"].std() * 100

# MINIMUM RETURN
Min_Return = stock_df["Return"].min() * 100

# MAXIMUM RETURN
Max_Return = stock_df["Return"].max() * 100

# SKEWNESS
Skewness = stock_df["Return"].skew()

# KURTOSIS
Kurtosis = stock_df["Return"].kurt()

# STATISTICAL ANALYSIS

labels1 = ["Average Return", "Median Return"]
values1 = [Mean, Median]

plt.bar(labels1, values1)
plt.title("MEAN & MEDAIN DAILY RETURN")
plt.xlabel("METRICS")
plt.grid(False)
plt.ylabel("RETURN")
plt.show()

labels2 = ["Skewness", "Kurtosis"]
values2 = [Skewness, Kurtosis]

plt.grid(False)
plt.title("SKEWNESS & KURTOSIS")
plt.xlabel("METRICS")
plt.ylabel("RETURN")
plt.bar(labels2, values2)
plt.show()

label3 = ["Maximum Return", "Minimum Return"]
value3 = [Max_Return, Min_Return]

plt.bar(labels1, values1)
plt.title("MAXIMUM & MINIMUM DAILY RETURN")
plt.xlabel("METRICS")
plt.grid(False)
plt.ylabel("RETURN")
plt.show()

# STATISTICAL SUMMARY

statistics = {"Mean": f"{round(Mean, 2)}%", "Median": f"{round(Median, 2)}%", "Standard Deviation": f"{round(Standard_Deviation, 2)}%", "Minimum Return": f"{round(Min_Return, 2)}%", "Maximum Return": f"{round(Max_Return, 2)}%", "Skewness": round(Skewness, 2), "Kurtosis": round(Kurtosis, 2)}

df_statistics = pd.DataFrame.from_dict(statistics, orient="index", columns=[stock])

print(df_statistics)

















