import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

# --- PARAMETERS ---
n_hours = 200
n_restaurants = 5

time = pd.date_range(start="2026-02-20", periods=n_hours, freq="h")

restaurant_names = [f"Pizza Place {i+1}" for i in range(n_restaurants)]

data = []

# --- GENERATE SYNTHETIC DATA ---
for r in restaurant_names:
    
    # Daily pattern: lunch + dinner peaks
    daily_pattern = 20 + 15*np.sin(np.linspace(0, 3*np.pi, n_hours))
    
    # Random noise
    noise = np.random.normal(0, 5, n_hours)
    
    # Base traffic
    traffic = daily_pattern + noise
    
    # Add random variability per restaurant
    traffic += np.random.uniform(-5, 5)
    
    data.append(traffic)

df = pd.DataFrame(np.array(data).T, columns=restaurant_names)
df["time"] = time

# --- INJECT GEOPOLITICAL EVENT ---
event_index = 140

for r in restaurant_names:
    df.loc[event_index:event_index+2, r] += np.random.uniform(30, 50)

# --- AGGREGATE INDEX (Pizza Index style) ---
df["mean_activity"] = df[restaurant_names].mean(axis=1)

# --- NOISE REDUCTION ---
df["smoothed"] = df["mean_activity"].rolling(window=5).mean()

# --- ANOMALY DETECTION ---
mean = df["smoothed"].mean()
std = df["smoothed"].std()

df["z_score"] = (df["smoothed"] - mean) / std
df["anomaly"] = df["z_score"].abs() > 2

# --- PLOT ---
plt.figure(figsize=(14,6))

plt.plot(df["time"], df["mean_activity"], label="Raw Activity", alpha=0.4)
plt.plot(df["time"], df["smoothed"], label="Smoothed Activity", linewidth=2)

# anomalies
anomalies = df[df["anomaly"] == True]
plt.scatter(anomalies["time"], anomalies["smoothed"], label="Detected Anomalies")

# event marker
plt.plot(df["time"], df["mean_activity"], label="Raw Activity", alpha=0.3, color="orange")
plt.plot(df["time"], df["smoothed"], label="Smoothed Activity", linewidth=2, color="blue")
plt.scatter(anomalies["time"], anomalies["smoothed"], label="Detected Anomalies", color="red", s=60, zorder=5)
plt.axvline(df["time"][event_index], linestyle="--", label="Simulated Event", color="green")
for r in restaurant_names:
    plt.plot(df["time"], df[r], alpha=0.2)

plt.legend()
plt.title("Synthetic Pentagon Pizza Index (Signal vs Noise)")
plt.xlabel("Time")
plt.ylabel("Activity Level")

plt.show()
