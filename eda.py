import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
df = pd.read_csv(f"{path}/creditcard.csv")

# ----- Printed stats -----
print("=== df.info() ===")
df.info()

print("\n=== Missing values per column ===")
print(df.isnull().sum())

print("\n=== df.describe() ===")
print(df.describe())

print("\n=== Class balance ===")
counts = df["Class"].value_counts()
percentages = df["Class"].value_counts(normalize=True) * 100
balance = pd.DataFrame({"count": counts, "percent": percentages.round(3)})
print(balance)

print("\n=== Amount stats by Class ===")
print(df.groupby("Class")["Amount"].describe())

print("\n=== Time stats by Class ===")
print(df.groupby("Class")["Time"].describe())

# ----- Plots -----
sns.set_theme(style="whitegrid")

# Class distribution: linear vs log scale
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.countplot(x="Class", data=df, ax=axes[0])
axes[0].set_title("Class Distribution (linear scale)")
sns.countplot(x="Class", data=df, ax=axes[1])
axes[1].set_yscale("log")
axes[1].set_title("Class Distribution (log scale)")
fig.tight_layout()

# Amount distribution by class
fig, ax = plt.subplots(figsize=(8, 4))
sns.kdeplot(data=df, x="Amount", hue="Class", common_norm=False, ax=ax)
ax.set_xlim(0, df["Amount"].quantile(0.99))
ax.set_title("Amount Distribution by Class")
fig.tight_layout()

# Time distribution by class
fig, ax = plt.subplots(figsize=(8, 4))
sns.kdeplot(data=df, x="Time", hue="Class", common_norm=False, ax=ax)
ax.set_title("Time Distribution by Class")
fig.tight_layout()

# Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 10))
corr = df.corr()
sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation Heatmap")
fig.tight_layout()

# Correlation with Class, sorted (clearer than the full heatmap for spotting signal)
class_corr = corr["Class"].drop("Class").sort_values(key=abs, ascending=False)
fig, ax = plt.subplots(figsize=(8, 8))
colors = ["#d62728" if v < 0 else "#1f77b4" for v in class_corr.values]
ax.barh(class_corr.index, class_corr.values, color=colors)
ax.invert_yaxis()
ax.set_title("Correlation of Each Feature with Class")
ax.set_xlabel("Correlation coefficient")
fig.tight_layout()

# Boxplots of the top discriminating features, split by class
top_features = class_corr.abs().sort_values(ascending=False).head(8).index.tolist()
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for feature, ax in zip(top_features, axes.flatten()):
    sns.boxplot(x="Class", y=feature, data=df, ax=ax, showfliers=False)
    ax.set_title(feature)
fig.suptitle("Top Correlated Features by Class (outliers hidden)")
fig.tight_layout()

# Fraud rate by hour of day (Time is seconds elapsed, spanning ~2 days)
df["Hour"] = (df["Time"] // 3600) % 24
fraud_rate_by_hour = df.groupby("Hour")["Class"].mean() * 100
fig, ax = plt.subplots(figsize=(8, 4))
fraud_rate_by_hour.plot(kind="bar", ax=ax, color="#d62728")
ax.set_ylabel("Fraud rate (%)")
ax.set_title("Fraud Rate by Hour of Day")
fig.tight_layout()

# Amount by class, log scale (better suited to the heavy right skew than a KDE)
fig, ax = plt.subplots(figsize=(6, 5))
sns.boxplot(x="Class", y="Amount", data=df, ax=ax)
ax.set_yscale("log")
ax.set_title("Amount by Class (log scale)")
fig.tight_layout()

# Scatter of the two strongest features, colored by class
fig, ax = plt.subplots(figsize=(7, 6))
sns.scatterplot(x="V17", y="V14", hue="Class", data=df, alpha=0.4, s=15, ax=ax)
ax.set_title("V17 vs V14 by Class")
fig.tight_layout()

plt.show()
