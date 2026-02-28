"""
Symptoms Tracker EDA Analysis
==============================
Exploratory data analysis of personal health tracking data.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ── Colour palette ─────────────────────────────────────────────────────────────
PALETTE = sns.color_palette("muted")
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({"figure.dpi": 130, "font.size": 11})

# ── Load & clean ───────────────────────────────────────────────────────────────
df = pd.read_excel("Symptom tracker (Responses).xlsx")

col_map = {
    "How are your sinuses today? (1 is absent, 10 is the worst ever)": "sinuses",
    "How is your back pain today? (1 is absent, 10 is the worst ever)": "back_pain",
    "How is your skin today? (1 is absent, 10 is the worst ever)": "skin",
    "How are your ears today? (1 is absent, 10 is the worst/itchy)": "ears",
    "Did you exercise today?": "exercise",
    "Did you eat any of the following today?": "food",
    "How many hours has it been since you last ate?": "hours_since_eating",
    "When was your last remicade appointment?": "remicade",
    "When was the first day of your last period?": "period_start",
    "Did you take any medication or do any medical activities today?": "medication",
    "Anything else to note?": "notes",
    "how is your neck pain today?": "neck_pain",
    "how are your tonsils today?": "tonsils",
    "did you floss today?": "floss",
    "what is the date?": "date_col",
    "How is your mood today? (1 is depressed, 10 is ecstatic)": "mood",
}
df = df.rename(columns=col_map)

# Parse timestamp as primary date
df["date"] = pd.to_datetime(df["Timestamp"]).dt.normalize()
df = df.sort_values("date").reset_index(drop=True)

# ── Derived features ───────────────────────────────────────────────────────────

# Exercise: any activity at all vs none
def categorise_exercise(val):
    if pd.isna(val):
        return np.nan
    v = str(val).strip().lower()
    if v in ("none", "lab work", ""):
        return "none/minimal"
    return "active"

df["exercise_cat"] = df["exercise"].apply(categorise_exercise)

# Food triggers: binary flags for the four tracked items
tracked_foods = ["cheese", "chocolate", "tomatoes", "ice cream"]
for food in tracked_foods:
    df[f"ate_{food.replace(' ', '_')}"] = (
        df["food"].fillna("").str.lower().str.contains(food)
    ).astype(int)

df["trigger_count"] = df[[f"ate_{f.replace(' ', '_')}" for f in tracked_foods]].sum(axis=1)

# Tonsil health: binary
tonsil_map = lambda v: (
    np.nan if pd.isna(v)
    else 1 if "stone" in str(v).lower()
    else (0 if "clear" in str(v).lower() else np.nan)
)
df["tonsil_stone"] = df["tonsils"].apply(tonsil_map)

# Days since Remicade
df["days_since_remicade"] = (df["date"] - df["remicade"]).dt.days

# Floss binary
df["flossed"] = df["floss"].map({"Yes": 1, "No": 0})

# Month / week-of-year for temporal context
df["month"] = df["date"].dt.to_period("M")
df["week"] = df["date"].dt.isocalendar().week

# Core numeric symptoms (available across most rows)
SYMPTOMS = ["sinuses", "back_pain", "skin", "ears"]
SYMPTOMS_ALL = ["sinuses", "back_pain", "skin", "ears", "neck_pain", "mood"]

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Symptom distributions (violin)
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))
data_long = df[SYMPTOMS_ALL].melt(var_name="Symptom", value_name="Score").dropna()
order = (data_long.groupby("Symptom")["Score"].mean().sort_values(ascending=False).index.tolist())
sns.violinplot(data=data_long, x="Symptom", y="Score", order=order,
               palette="muted", inner="quartile", ax=ax)
ax.set_title("Distribution of Symptom Severity Scores\n(1 = absent/depressed, 10 = worst/ecstatic)", pad=12)
ax.set_xlabel("")
ax.set_ylabel("Score")
ax.set_ylim(0, 11)
plt.tight_layout()
plt.savefig("fig1_symptom_distributions.png")
plt.close()
print("Saved fig1_symptom_distributions.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Symptom correlation heatmap
# ══════════════════════════════════════════════════════════════════════════════
corr = df[SYMPTOMS_ALL].corr(method="spearman")
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # show lower triangle
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="RdYlGn_r",
    center=0, vmin=-1, vmax=1,
    linewidths=0.5, ax=ax,
    xticklabels=SYMPTOMS_ALL, yticklabels=SYMPTOMS_ALL,
)
ax.set_title("Spearman Correlations Between Symptoms\n(+ = worsen together, − = inversely related)", pad=12)
plt.tight_layout()
plt.savefig("fig2_symptom_correlations.png")
plt.close()
print("Saved fig2_symptom_correlations.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Exercise vs symptom severity
# ══════════════════════════════════════════════════════════════════════════════
exercise_df = df[df["exercise_cat"].notna()].copy()
fig, axes = plt.subplots(1, len(SYMPTOMS), figsize=(14, 5), sharey=True)
for ax, sym in zip(axes, SYMPTOMS):
    sub = exercise_df[[sym, "exercise_cat"]].dropna()
    sns.boxplot(data=sub, x="exercise_cat", y=sym, palette=["#f28e2b", "#4e79a7"],
                order=["none/minimal", "active"], width=0.5, ax=ax)
    # Mann-Whitney U
    g1 = sub.loc[sub["exercise_cat"] == "none/minimal", sym]
    g2 = sub.loc[sub["exercise_cat"] == "active", sym]
    if len(g1) > 1 and len(g2) > 1:
        _, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
        ax.set_title(f"{sym}\np={p:.3f}", fontsize=10)
    else:
        ax.set_title(sym, fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("Score" if ax == axes[0] else "")
fig.suptitle("Symptom Scores on Active vs Non-Exercise Days", y=1.02, fontsize=13)
plt.tight_layout()
plt.savefig("fig3_exercise_vs_symptoms.png")
plt.close()
print("Saved fig3_exercise_vs_symptoms.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Food triggers vs symptom scores
# ══════════════════════════════════════════════════════════════════════════════
food_flags = [f"ate_{f.replace(' ', '_')}" for f in tracked_foods]
food_rows = df[df["food"].notna()].copy()

fig, axes = plt.subplots(len(SYMPTOMS), len(tracked_foods), figsize=(14, 14), sharey="row")
for row_i, sym in enumerate(SYMPTOMS):
    for col_i, (food, flag) in enumerate(zip(tracked_foods, food_flags)):
        ax = axes[row_i][col_i]
        sub = food_rows[[sym, flag]].dropna()
        sns.boxplot(data=sub, x=flag, y=sym,
                    palette=["#76b7b2", "#e15759"], width=0.5, ax=ax)
        ax.set_xticklabels(["No", "Yes"])
        ax.set_xlabel(food if row_i == len(SYMPTOMS) - 1 else "")
        ax.set_ylabel(sym if col_i == 0 else "")
        g0 = sub.loc[sub[flag] == 0, sym]
        g1 = sub.loc[sub[flag] == 1, sym]
        if len(g0) > 1 and len(g1) > 1:
            _, p = stats.mannwhitneyu(g0, g1, alternative="two-sided")
            star = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            ax.set_title(f"p={p:.3f}{star}", fontsize=9)
fig.suptitle("Symptom Scores: Did Eating Trigger Food Matter?\n(* p<0.05, ** p<0.01)", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("fig4_food_triggers.png")
plt.close()
print("Saved fig4_food_triggers.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Trigger food count vs composite symptom score
# ══════════════════════════════════════════════════════════════════════════════
food_rows2 = df[df["food"].notna()].copy()
food_rows2["composite"] = food_rows2[SYMPTOMS].mean(axis=1)
food_rows2 = food_rows2.dropna(subset=["composite"])

fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(data=food_rows2, x="trigger_count", y="composite",
            palette="YlOrRd", ax=ax)
r, p = stats.spearmanr(food_rows2["trigger_count"], food_rows2["composite"])
ax.set_title(f"Number of Trigger Foods Eaten vs Average Symptom Score\nSpearman r={r:.2f}, p={p:.3f}", pad=12)
ax.set_xlabel("Number of tracked trigger foods consumed")
ax.set_ylabel("Mean symptom score (sinuses, back, skin, ears)")
plt.tight_layout()
plt.savefig("fig5_trigger_count_vs_composite.png")
plt.close()
print("Saved fig5_trigger_count_vs_composite.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Days since Remicade vs symptom composite
# ══════════════════════════════════════════════════════════════════════════════
rem_df = df.dropna(subset=["days_since_remicade"]).copy()
rem_df["composite"] = rem_df[SYMPTOMS].mean(axis=1)
rem_df = rem_df.dropna(subset=["composite", "days_since_remicade"])
# Filter to plausible range (0–90 days)
rem_df = rem_df[(rem_df["days_since_remicade"] >= 0) & (rem_df["days_since_remicade"] <= 90)]

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(rem_df["days_since_remicade"], rem_df["composite"],
           alpha=0.55, s=40, color="#4e79a7")
if len(rem_df) > 5:
    m, b, r, p, _ = stats.linregress(rem_df["days_since_remicade"], rem_df["composite"])
    x_line = np.linspace(rem_df["days_since_remicade"].min(), rem_df["days_since_remicade"].max(), 100)
    ax.plot(x_line, m * x_line + b, color="#e15759", lw=2,
            label=f"Trend  r={r:.2f}, p={p:.3f}")
    ax.legend()
ax.set_title("Days Since Last Remicade Infusion vs Symptom Severity\n(do symptoms worsen as infusion wears off?)", pad=12)
ax.set_xlabel("Days since last Remicade appointment")
ax.set_ylabel("Mean symptom score")
plt.tight_layout()
plt.savefig("fig6_remicade_days_vs_symptoms.png")
plt.close()
print("Saved fig6_remicade_days_vs_symptoms.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 7 — Symptom time-series with rolling average
# ══════════════════════════════════════════════════════════════════════════════
ts = df.set_index("date")[SYMPTOMS].resample("D").mean()
rolling = ts.rolling(7, min_periods=2).mean()

fig, ax = plt.subplots(figsize=(14, 5))
colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]
for sym, col in zip(SYMPTOMS, colors):
    ax.plot(ts.index, ts[sym], alpha=0.2, color=col, lw=1)
    ax.plot(rolling.index, rolling[sym], label=sym, color=col, lw=2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.xaxis.set_major_locator(mdates.MonthLocator())
plt.xticks(rotation=30)
ax.set_title("Symptom Trends Over Time (7-day rolling average)", pad=12)
ax.set_ylabel("Score (daily mean)")
ax.set_ylim(0, 10)
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("fig7_symptom_time_series.png")
plt.close()
print("Saved fig7_symptom_time_series.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 8 — Flossing vs tonsil stone frequency
# ══════════════════════════════════════════════════════════════════════════════
floss_tonsil = df.dropna(subset=["flossed", "tonsil_stone"])
if len(floss_tonsil) > 5:
    ct = pd.crosstab(floss_tonsil["flossed"], floss_tonsil["tonsil_stone"],
                     rownames=["Flossed"], colnames=["Tonsil Stone"])
    ct.index = ["No", "Yes"]
    ct.columns = ["No Stone", "Stone"]
    pct = ct.div(ct.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(6, 4))
    pct.plot(kind="bar", ax=ax, color=["#76b7b2", "#e15759"], edgecolor="white", width=0.5)
    ax.set_title("Tonsil Stone Rate by Flossing Habit", pad=12)
    ax.set_xlabel("Flossed today?")
    ax.set_ylabel("% of observations")
    ax.set_xticklabels(["No", "Yes"], rotation=0)
    ax.legend(title="")
    # Chi-square
    chi2, p, _, _ = stats.chi2_contingency(ct)
    ax.text(0.98, 0.95, f"χ²={chi2:.2f}, p={p:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9)
    plt.tight_layout()
    plt.savefig("fig8_flossing_tonsil_stones.png")
    plt.close()
    print("Saved fig8_flossing_tonsil_stones.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 9 — Mood vs physical symptoms
# ══════════════════════════════════════════════════════════════════════════════
mood_df = df.dropna(subset=["mood"]).copy()
mood_df["composite"] = mood_df[SYMPTOMS].mean(axis=1)
mood_df = mood_df.dropna(subset=["composite"])

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(mood_df["mood"], mood_df["composite"], alpha=0.55, s=40, color="#59a14f")
if len(mood_df) > 5:
    m, b, r, p, _ = stats.linregress(mood_df["mood"], mood_df["composite"])
    x_line = np.linspace(mood_df["mood"].min(), mood_df["mood"].max(), 100)
    ax.plot(x_line, m * x_line + b, color="#e15759", lw=2,
            label=f"r={r:.2f}, p={p:.3f}")
    ax.legend()
ax.set_title("Mood vs Physical Symptom Severity\n(1=depressed/absent, 10=ecstatic/worst)", pad=12)
ax.set_xlabel("Mood score")
ax.set_ylabel("Mean physical symptom score")
plt.tight_layout()
plt.savefig("fig9_mood_vs_symptoms.png")
plt.close()
print("Saved fig9_mood_vs_symptoms.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 10 — Monthly average symptom heatmap (calendar view)
# ══════════════════════════════════════════════════════════════════════════════
df["month_str"] = df["date"].dt.strftime("%Y-%m")
monthly = df.groupby("month_str")[SYMPTOMS].mean()
monthly = monthly.sort_index()

fig, ax = plt.subplots(figsize=(9, 4))
sns.heatmap(monthly.T, cmap="YlOrRd", annot=True, fmt=".1f",
            linewidths=0.5, ax=ax, cbar_kws={"label": "Mean Score"})
ax.set_title("Monthly Average Symptom Severity", pad=12)
ax.set_xlabel("Month")
ax.set_ylabel("")
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.savefig("fig10_monthly_heatmap.png")
plt.close()
print("Saved fig10_monthly_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# PRINT SUMMARY INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("KEY INSIGHTS SUMMARY")
print("="*60)

# 1. Strongest symptom correlations
print("\n── Strongest Symptom Correlations (Spearman) ──")
corr_pairs = []
for i, s1 in enumerate(SYMPTOMS_ALL):
    for j, s2 in enumerate(SYMPTOMS_ALL):
        if j > i:
            r = corr.loc[s1, s2]
            corr_pairs.append((abs(r), r, s1, s2))
corr_pairs.sort(reverse=True)
for _, r, s1, s2 in corr_pairs[:6]:
    print(f"  {s1} ↔ {s2}: r={r:.2f}")

# 2. Exercise effect
print("\n── Exercise Effect ──")
for sym in SYMPTOMS:
    active = exercise_df.loc[exercise_df["exercise_cat"] == "active", sym].dropna()
    inactive = exercise_df.loc[exercise_df["exercise_cat"] == "none/minimal", sym].dropna()
    if len(active) > 1 and len(inactive) > 1:
        _, p = stats.mannwhitneyu(inactive, active, alternative="two-sided")
        print(f"  {sym}: active mean={active.mean():.1f}, inactive mean={inactive.mean():.1f}, p={p:.3f}")

# 3. Food triggers
print("\n── Food Trigger Effects on Composite Score ──")
food_rows2_clean = food_rows2.copy()
for food, flag in zip(tracked_foods, food_flags):
    g0 = food_rows2_clean.loc[food_rows2_clean[flag] == 0, "composite"].dropna()
    g1 = food_rows2_clean.loc[food_rows2_clean[flag] == 1, "composite"].dropna()
    if len(g0) > 1 and len(g1) > 1:
        _, p = stats.mannwhitneyu(g0, g1, alternative="two-sided")
        print(f"  {food}: no={g0.mean():.1f}, yes={g1.mean():.1f}, p={p:.3f}")

# 4. Remicade
print("\n── Remicade Wear-Off Effect ──")
if len(rem_df) > 5:
    r2, p2 = stats.spearmanr(rem_df["days_since_remicade"], rem_df["composite"])
    print(f"  Spearman r={r2:.2f}, p={p2:.3f} (+ means symptoms worsen further from infusion)")

# 5. Mood
print("\n── Mood vs Physical Symptoms ──")
if len(mood_df) > 5:
    r3, p3 = stats.spearmanr(mood_df["mood"], mood_df["composite"])
    print(f"  Spearman r={r3:.2f}, p={p3:.3f} (- means better mood = lower symptoms)")

print("\n── Symptom Means ──")
for sym in SYMPTOMS_ALL:
    if sym in df.columns:
        col = pd.to_numeric(df[sym], errors="coerce")
        print(f"  {sym}: mean={col.mean():.2f}, median={col.median():.1f}, n={col.notna().sum()}")

print("\nAll figures saved to current directory.\n")
