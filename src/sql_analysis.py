
import pandas as pd
import sqlite3

# Load customer risk data
df = pd.read_csv("data/processed/customer_risk_data.csv")

# Create SQLite database
conn = sqlite3.connect("data/customer_intelligence.db")

# Store data in SQL table
df.to_sql(
    "customers",
    conn,
    if_exists="replace",
    index=False
)

print("\n--- SQL CUSTOMER ANALYTICS ---")

# Query 1: Total Customers
query1 = """
SELECT COUNT(*) AS Total_Customers
FROM customers;
"""

print("\nTotal Customers:")
print(pd.read_sql_query(query1, conn))

# Query 2: Churn by Contract
query2 = """
SELECT Contract, Churn, COUNT(*) AS Total
FROM customers
GROUP BY Contract, Churn;
"""

print("\nChurn by Contract:")
print(pd.read_sql_query(query2, conn))

# Query 3: Risk Segmentation
query3 = """
SELECT Risk_Level, COUNT(*) AS Total_Customers
FROM customers
GROUP BY Risk_Level;
"""

print("\nCustomer Risk Analysis:")
print(pd.read_sql_query(query3, conn))

# Query 4: High Risk Customers
query4 = """
SELECT tenure, MonthlyCharges, Churn_Probability
FROM customers
WHERE Risk_Level = 'High Risk'
ORDER BY Churn_Probability DESC
LIMIT 10;
"""

print("\nTop 10 High Risk Customers:")
print(pd.read_sql_query(query4, conn))

conn.close()

print("\nSQL Analysis Completed!")
