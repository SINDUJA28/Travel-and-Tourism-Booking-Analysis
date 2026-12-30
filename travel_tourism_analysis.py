import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Travel and Tourism Booking Analysis")

# Load dataset
df = pd.read_csv(r"C:\Users\sindh\OneDrive\Desktop\python project\travel_bookings.csv")

# Display first 5 rows
print(df.head())
print(df.tail())

print("Dataset Shape:")
print(df.shape)

print("Column Names:")
print(df.columns)

print("Dataset Information:")
df.info()

print("Data Types:")
print(df.dtypes)

# Check duplicate rows

duplicate_count = df.duplicated().sum()

print("Number of Duplicate Rows:", duplicate_count)


# Remove duplicate rows

df = df.drop_duplicates()

print("Shape After Removing Duplicates:", df.shape)

# Check missing values

print("Missing Values in Each Column:")
print(df.isnull().sum())


total_missing = df.isnull().sum().sum()

print("Total Missing Values:", total_missing)


# Calculate Cost Per Person Per Night

df["Cost_Per_Person_Night"] = (
    df["Total_Cost_INR"] /
    (df["Travellers"] * df["Nights"])
)

# Round the values

df["Cost_Per_Person_Night"] = np.round(
    df["Cost_Per_Person_Night"], 2
)

print(df[["Travellers", "Nights",
          "Total_Cost_INR",
          "Cost_Per_Person_Night"]].head())


# Booking count by destination

destination_bookings = df["Destination"].value_counts()

print("Bookings by Destination:")
print(destination_bookings)


# Total revenue by destination

destination_revenue = df.groupby("Destination")["Total_Cost_INR"].sum()

print("Total Revenue by Destination:")
print(destination_revenue.sort_values(ascending=False))


# Average cost by destination

destination_cost = df.groupby("Destination")["Cost_Per_Person_Night"].mean()

print("Average Cost Per Person Per Night:")
print(destination_cost.sort_values(ascending=False).round(2))



destination_summary = df.groupby("Destination").agg(
    Total_Bookings=("Booking_ID", "count"),
    Total_Revenue=("Total_Cost_INR", "sum"),
    Average_Cost_Per_Person_Night=("Cost_Per_Person_Night", "mean")
)

print(destination_summary.round(2))

# Convert Booking_Date to datetime

df["Booking_Date"] = pd.to_datetime(df["Booking_Date"])

print(df["Booking_Date"].dtype)


# Extract month name

df["Month"] = df["Booking_Date"].dt.month_name()

print(df[["Booking_Date", "Month"]].head())



# Monthly booking count

monthly_bookings = df["Month"].value_counts()

print("Bookings by Month:")
print(monthly_bookings)


monthly_summary = (
    df.groupby(df["Booking_Date"].dt.month)
    .size()
    .reindex(range(1, 13), fill_value=0)
)

monthly_summary.index = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

print("Monthly Booking Summary:")
print(monthly_summary)




# Average cost by trip type

trip_cost = df.groupby("Trip_Type")["Total_Cost_INR"].mean()

print("Average Cost by Trip Type:")
print(trip_cost.sort_values(ascending=False).round(2))



# Average nights by trip type

trip_nights = df.groupby("Trip_Type")["Nights"].mean()

print("Average Nights by Trip Type:")
print(trip_nights.round(2))


# Trip type summary

trip_summary = df.groupby("Trip_Type").agg(
    Total_Bookings=("Booking_ID", "count"),
    Average_Total_Cost=("Total_Cost_INR", "mean"),
    Average_Nights=("Nights", "mean"),
    Average_Travellers=("Travellers", "mean")
)

print("Trip Type Summary:")
print(trip_summary.round(2))


# Average rating by destination

destination_rating = df.groupby("Destination")["Trip_Rating"].mean()

print("Average Rating by Destination:")
print(destination_rating.sort_values(ascending=False).round(2))


# Average rating by transport mode

transport_rating = df.groupby("Transport_Mode")["Trip_Rating"].mean()

print("Average Rating by Transport Mode:")
print(transport_rating.sort_values(ascending=False).round(2))


# Rating summary

rating_summary = df.groupby("Transport_Mode").agg(
    Average_Rating=("Trip_Rating", "mean"),
    Total_Bookings=("Booking_ID", "count")
)

print("Transport Rating Summary:")
print(rating_summary.round(2))



# Bar Chart - Bookings by Destination

destination_bookings = df["Destination"].value_counts()

plt.figure(figsize=(10, 5))

destination_bookings.plot(kind="bar")

plt.title("Bookings by Destination")
plt.xlabel("Destination")
plt.ylabel("Number of Bookings")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Line Chart - Monthly Bookings

plt.figure(figsize=(10, 5))

monthly_summary.plot(kind="line", marker="o")

plt.title("Monthly Travel Bookings in 2025")
plt.xlabel("Month")
plt.ylabel("Number of Bookings")

plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()


# Booking Channel Count

channel_counts = df["Booking_Channel"].value_counts()

print("Bookings by Channel:")
print(channel_counts)



# Pie Chart - Booking Channel

plt.figure(figsize=(7, 7))

plt.pie(
    channel_counts,
    labels=channel_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Booking Channel Distribution")

plt.show()



# Scatter Plot - Travellers vs Total Cost

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Travellers",
    y="Total_Cost_INR"
)

plt.title("Travellers vs Total Booking Cost")
plt.xlabel("Number of Travellers")
plt.ylabel("Total Cost (INR)")

plt.tight_layout()
plt.show()


# Box Plot - Cost by Destination

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="Destination",
    y="Cost_Per_Person_Night"
)

plt.title("Cost Per Person Per Night by Destination")
plt.xlabel("Destination")
plt.ylabel("Cost Per Person Per Night (INR)")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()





# BUSINESS QUESTIONS AND ANSWERS

# Q1. Most booked destination
q1 = df["Destination"].value_counts().idxmax()
print("Q1. Most Booked Destination:", q1)


# Q2. Destination with highest revenue
q2 = df.groupby("Destination")["Total_Cost_INR"].sum().idxmax()
print("Q2. Highest Revenue Destination:", q2)


# Q3. Highest cost per person per night
q3 = df.groupby("Destination")["Cost_Per_Person_Night"].mean().idxmax()
print("Q3. Most Expensive Destination:", q3)


# Q4. Busiest and quietest months
q4_busy = monthly_summary.idxmax()
q4_quiet = monthly_summary.idxmin()

print("Q4. Busiest Month:", q4_busy)
print("Q4. Quietest Month:", q4_quiet)


# Q5. Most used booking channel
q5 = df["Booking_Channel"].value_counts().idxmax()
print("Q5. Most Used Booking Channel:", q5)


# Q6. Trip type with highest average spending
q6 = df.groupby("Trip_Type")["Total_Cost_INR"].mean().idxmax()
print("Q6. Highest Average Spending Trip Type:", q6)



# Business Recommendation

quiet_month = monthly_summary.idxmin()

print("\nBUSINESS RECOMMENDATION")
print("Quiet Month:", quiet_month)

print("Suggested Offer:")
print(
    "Provide special discounts and family travel packages "
    "during", quiet_month,
    "to attract more bookings."
)

















