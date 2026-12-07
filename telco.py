import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("telco_customer_churn.csv", low_memory=False)
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
print(df.shape)
print(df["Churn_Flag"].sum(), round(df["Churn_Flag"].mean() * 100, 2))
print(df["TotalCharges"].dtype)

cohort_order = ["0-12 months", "13-24 months", "25-48 months", "49-72 months"]
df["Tenure_Cohort"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72], labels=cohort_order)
by_cohort = (df.groupby("Tenure_Cohort")["Churn_Flag"]. mean() * 100).round(2)
print(by_cohort.reindex(cohort_order))
by_contract = (df.groupby("Contract")["Churn_Flag"].mean() * 100).round(2)
print(by_contract)

Churn_matrix = df.pivot_table(
    index="Tenure_Cohort", columns="Contract",
    values="Churn_Flag", aggfunc="mean", observed=True
) * 100

retention_matrix = (100 - Churn_matrix).round(1)
print(retention_matrix)
print(pd.crosstab(df["Tenure_Cohort"], df["Contract"]))

def churn_pct(g):
    return round(g["Churn_Flag"].mean() * 100, 2)

print(df.groupby("InternetService").apply(churn_pct))
print(df.groupby("PaymentMethod").apply(churn_pct))
print(df.groupby("Charge_Band").apply(churn_pct))

fiber = df[df["InternetService"] == "Fiber optic"]
print(fiber.groupby("TechSupport").apply(churn_pct))

high_risk = fiber[fiber["TechSupport"] == "No"]
print(len(high_risk), high_risk["Churn_Flag"].sum(), churn_pct(high_risk))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(Churn_matrix.reindex(cohort_order), annot=True, fmt=".1f", cmap="Reds", ax=axes[0])
axes[0].set_title("Churn % by tenure cohort and contract")

tier = df[df["InternetService"] != "No"].pivot_table(index="InternetService", columns="TechSupport", values="Churn_Flag", aggfunc="mean") * 100
sns.heatmap(tier, annot=True, fmt=".1f", cmap="Reds", ax=axes[1])
axes[1].set_title("Churn % by service tier and tech support")

plt.tight_layout()
plt.savefig("Churn_heatmaps.png", dpi=150)
plt.show()