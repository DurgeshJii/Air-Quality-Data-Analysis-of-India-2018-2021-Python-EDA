# =========================
# Air Quality Data Analysis
# =========================

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# Load the Dataset
# -------------------------
df = pd.read_csv("air-quality-data.csv")

# -------------------------
# Convert Timestamp & Create Time Features
# -------------------------
df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M')

df['Year'] = df['Timestamp'].dt.year
df['Month'] = df['Timestamp'].dt.month
df['Month_Name'] = df['Timestamp'].dt.month_name()
df['Hour'] = df['Timestamp'].dt.hour

# -------------------------
# AQI Category Classification (PM2.5 – Indian Standard)
# -------------------------
def aqi_category(pm):
    if pm <= 30:
        return 'Good'
    elif pm <= 60:
        return 'Satisfactory'
    elif pm <= 90:
        return 'Moderate'
    elif pm <= 120:
        return 'Poor'
    elif pm <= 250:
        return 'Very Unhealthy'
    else:
        return 'Severe'

df['AQI_Category'] = df['PM2.5'].apply(aqi_category)

# -------------------------
# Q1: Year-wise average pollution (Line Chart)
# -------------------------
yearly_avg = df.groupby('Year')['PM2.5'].mean()

plt.figure()
yearly_avg.plot(marker='o')
plt.title("Year-wise Average Pollution")
plt.xlabel("Year")
plt.ylabel("Average PM2.5")
plt.grid(True)
plt.show()

# -------------------------
# Q2: Month-wise average pollution (Area Plot)
# -------------------------
monthly_avg = df.groupby('Month_Name')['PM2.5'].mean()

monthly_avg = monthly_avg.reindex([
    'January','February','March','April','May','June',
    'July','August','September','October','November','December'
])

plt.figure()
monthly_avg.plot(kind='area', alpha=0.7)
plt.title("Month-wise Average Pollution")
plt.xlabel("Month")
plt.ylabel("Average PM2.5")
plt.show()

# -------------------------
# Q3: Hour-wise average pollution (Bar Chart)
# -------------------------
hourly_avg = df.groupby('Hour')['PM2.5'].mean()

plt.figure()
hourly_avg.plot(kind='bar')
plt.title("Hour-wise Average Pollution")
plt.xlabel("Hour")
plt.ylabel("Average PM2.5")
plt.show()

# -------------------------
# Q4: Month(s) with Very Unhealthy air
# -------------------------
very_unhealthy_months = (
    df[df['AQI_Category'] == 'Very Unhealthy']
    .groupby('Month_Name')
    .size()
    .sort_values(ascending=False)
)

print("\nVery Unhealthy Months:\n", very_unhealthy_months)

# -------------------------
# Q5: Month(s) when air was Fresh (Good)
# -------------------------
good_months = (
    df[df['AQI_Category'] == 'Good']
    .groupby('Month_Name')
    .size()
    .sort_values(ascending=False)
)

print("\nGood Air Months:\n", good_months)

# -------------------------
# Q6: In 2018, how many times AQI was Moderate
# -------------------------
moderate_2018 = df[
    (df['Year'] == 2018) &
    (df['AQI_Category'] == 'Moderate')
].shape[0]

print("\nModerate AQI Count in 2018:", moderate_2018)

# -------------------------
# Q7: Weather in January and July
# -------------------------
jan_weather = df[df['Month_Name'] == 'January']['AQI_Category'].value_counts()
jul_weather = df[df['Month_Name'] == 'July']['AQI_Category'].value_counts()

print("\nJanuary AQI Distribution:\n", jan_weather)
print("\nJuly AQI Distribution:\n", jul_weather)

# -------------------------
# Q8: Overall AQI Category Distribution
# -------------------------
aqi_distribution = df['AQI_Category'].value_counts()

plt.figure()
aqi_distribution.plot(kind='bar')
plt.title("AQI Category Distribution")
plt.xlabel("AQI Category")
plt.ylabel("Count")
plt.show()

# -------------------------
# Q9: Most Polluted Day
# -------------------------
most_polluted = df.loc[df['PM2.5'].idxmax()]
print("\nMost Polluted Day:\n", most_polluted)

# -------------------------
# Q10: Cleanest Day
# -------------------------
cleanest_day = df.loc[df['PM2.5'].idxmin()]
print("\nCleanest Day:\n", cleanest_day)

# -------------------------
# Q11: Year-wise Maximum & Minimum Pollution
# -------------------------
yearly_extremes = df.groupby('Year')['PM2.5'].agg(['max', 'min'])
print("\nYear-wise Max & Min Pollution:\n", yearly_extremes)

# -------------------------
# Q12: Top 5 Most Polluted Months
# -------------------------
top_polluted_months = (
    df.groupby('Month_Name')['PM2.5']
    .mean()
    .sort_values(ascending=False)
    .head(5)
)

print("\nTop 5 Polluted Months:\n", top_polluted_months)

# -------------------------
# Q13: Weekday vs Weekend Pollution
# -------------------------
df['Day_Name'] = df['Timestamp'].dt.day_name()
df['Day_Type'] = df['Day_Name'].apply(
    lambda x: 'Weekend' if x in ['Saturday', 'Sunday'] else 'Weekday'
)

weekday_weekend_avg = df.groupby('Day_Type')['PM2.5'].mean()

plt.figure()
weekday_weekend_avg.plot(kind='bar')
plt.title("Weekday vs Weekend Pollution")
plt.xlabel("Day Type")
plt.ylabel("Average PM2.5")
plt.show()

# -------------------------
# Q14: Monthly AQI Category Trend
# -------------------------
monthly_aqi = pd.crosstab(df['Month_Name'], df['AQI_Category'])
print("\nMonthly AQI Trend:\n", monthly_aqi)

# -------------------------
# Q15: High Pollution Hours (PM2.5 > 150)
# -------------------------
high_pollution_hours = (
    df[df['PM2.5'] > 150]
    .groupby('Hour')
    .size()
    .sort_values(ascending=False)
)

print("\nHigh Pollution Hours:\n", high_pollution_hours)

# -------------------------
# Q16: Rolling Average Pollution
# -------------------------
df_sorted = df.sort_values('Timestamp')
df_sorted['Rolling_PM2.5'] = df_sorted['PM2.5'].rolling(window=30).mean()

plt.figure()
plt.plot(df_sorted['Timestamp'], df_sorted['Rolling_PM2.5'])
plt.title("Rolling Average Pollution Trend")
plt.xlabel("Date")
plt.ylabel("PM2.5 (Rolling Avg)")
plt.show()

# -------------------------
# Q17: Correlation Between Hour & Pollution
# -------------------------
correlation = df[['Hour', 'PM2.5']].corr()
print("\nCorrelation Matrix:\n", correlation)
