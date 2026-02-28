"""
Supplemental Analysis:
  A. Food triggers → next-day symptom lag
  B. Menstrual cycle day correlations
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 130, "font.size": 11})

# ── Load & standardise ─────────────────────────────────────────────────────────
df = pd.read_excel("Symptom tracker (Responses).xlsx")

col_map = {
    "How are your sinuses today? (1 is absent, 10 is the worst ever)": "sinuses",
    "How is your back pain today? (1 is absent, 10 is the worst ever)": "back_pain",
    "How is your skin today? (1 is absent, 10 is the worst ever)": "skin",
    "How are your ears today? (1 is absent, 10 is the worst/itchy)": "ears",
    "Did you eat any of the following today?": "food",
    "When was the first day of your last period?": "period_start",
    "How is your mood today? (1 is depressed, 10 is ecstatic)": "mood",
    "how is your neck pain today?": "neck_pain",
}
df = df.rename(columns=col_map)
df["date"] = pd.to_datetime(df["Timestamp"]).dt.normalize()
df = df.sort_values("date").reset_index(drop=True)

SYMPTOMS = ["sinuses", "back_pain", "skin", "ears"]
SYMPTOMS_ALL = ["sinuses", "back_pain", "skin", "ears", "neck_pain", "mood"]
TRACKED_FOODS = ["cheese", "chocolate", "tomatoes", "ice cream"]

for food in TRACKED_FOODS:
    flag = f"ate_{food.replace(' ', '_')}"
    df[flag] = df["food"].fillna("").str.lower().str.contains(food).astype(int)

df["trigger_count"] = df[[f"ate_{f.replace(' ', '_')}" for f in TRACKED_FOODS]].sum(axis=1)
df["composite"] = df[SYMPTOMS].mean(axis=1)

# ══════════════════════════════════════════════════════════════════════════════
# A. NEXT-DAY LAG ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
# Aggregate to one row per calendar day (multiple entries on same day → mean)
food_flags = [f"ate_{f.replace(' ', '_')}" for f in TRACKED_FOODS]

day_symp = (
    df.groupby("date")[SYMPTOMS + ["composite"]].mean()
)
day_food = (
    df.groupby("date")[food_flags + ["trigger_count"]].max()  # ate any entry that day
)
daily = day_symp.join(day_food)

# Shift food flags forward 1 day: food eaten on day D → symptoms on day D+1
daily_lag = daily[food_flags + ["trigger_count"]].copy()
daily_lag.index = daily_lag.index + pd.Timedelta(days=1)
daily_lag.columns = [c + "_lag1" for c in daily_lag.columns]

lag_df = daily.join(daily_lag, how="inner").dropna(subset=["composite"])

# ── Fig 11: Boxplots – same-day vs next-day comparison ────────────────────────
fig, axes = plt.subplots(2, len(TRACKED_FOODS), figsize=(14, 9), sharey="row")
for col_i, (food, flag) in enumerate(zip(TRACKED_FOODS, food_flags)):
    for row_i, (suffix, label) in enumerate([("", "Same day"), ("_lag1", "Next day")]):
        ax = axes[row_i][col_i]
        col = flag + suffix
        sub = lag_df[[col, "composite"]].dropna()
        sub = sub[sub[col].isin([0, 1])]
        sns.boxplot(data=sub, x=col, y="composite",
                    palette=["#76b7b2", "#e15759"], width=0.5, ax=ax)
        ax.set_xticklabels(["No", "Yes"])
        ax.set_xlabel(food if row_i == 1 else "")
        ax.set_ylabel(f"Mean symptom score\n({label})" if col_i == 0 else "")
        g0 = sub.loc[sub[col] == 0, "composite"]
        g1 = sub.loc[sub[col] == 1, "composite"]
        if len(g0) > 1 and len(g1) > 1:
            _, p = stats.mannwhitneyu(g0, g1, alternative="two-sided")
            star = "**" if p < 0.01 else ("*" if p < 0.05 else f"p={p:.2f}")
            ax.set_title(f"{label}\n{star}", fontsize=9)

fig.suptitle("Food Triggers vs Symptom Score — Same Day vs Next Day\n(* p<0.05  ** p<0.01)", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("fig11_lag_food_symptoms.png")
plt.close()
print("Saved fig11_lag_food_symptoms.png")

# ── Fig 12: Trigger count lag – dose response ─────────────────────────────────
lag_clean = lag_df[["trigger_count_lag1", "composite"]].dropna()
lag_clean = lag_clean[lag_clean["trigger_count_lag1"].notna()]

fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(data=lag_clean, x="trigger_count_lag1", y="composite",
            palette="YlOrRd", ax=ax)
r, p = stats.spearmanr(lag_clean["trigger_count_lag1"], lag_clean["composite"])
ax.set_title(f"# Trigger Foods Eaten → Symptoms the Next Day\nSpearman r={r:.2f}, p={p:.3f}", pad=12)
ax.set_xlabel("Number of tracked trigger foods eaten (previous day)")
ax.set_ylabel("Next-day mean symptom score")
plt.tight_layout()
plt.savefig("fig12_lag_trigger_count.png")
plt.close()
print("Saved fig12_lag_trigger_count.png")

# Print lag summary
print("\n── Next-day food lag effects ──")
for food, flag in zip(TRACKED_FOODS, food_flags):
    col = flag + "_lag1"
    sub = lag_df[[col, "composite"]].dropna()
    sub = sub[sub[col].isin([0, 1])]
    g0 = sub.loc[sub[col] == 0, "composite"]
    g1 = sub.loc[sub[col] == 1, "composite"]
    if len(g0) > 1 and len(g1) > 1:
        _, p = stats.mannwhitneyu(g0, g1, alternative="two-sided")
        print(f"  {food}: no={g0.mean():.2f}, yes={g1.mean():.2f}, p={p:.3f}  n_yes={len(g1)}")

# ══════════════════════════════════════════════════════════════════════════════
# B. MENSTRUAL CYCLE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def parse_period_date(val):
    if pd.isna(val):
        return pd.NaT
    s = str(val).strip()
    # fix obvious typo like '8/25/0025'
    if "0025" in s:
        s = s.replace("0025", "2025")
    try:
        return pd.to_datetime(s)
    except Exception:
        return pd.NaT

df["period_start_clean"] = df["period_start"].apply(parse_period_date)

# Keep only rows that have a valid period_start and are on/after it
cycle_df = df[df["period_start_clean"].notna()].copy()
cycle_df["cycle_day"] = (cycle_df["date"] - cycle_df["period_start_clean"]).dt.days + 1

# Sanity: drop negative or extremely long cycle days (>60)
cycle_df = cycle_df[(cycle_df["cycle_day"] >= 1) & (cycle_df["cycle_day"] <= 60)]

print(f"\nCycle analysis rows: {len(cycle_df)}")
print(f"Cycle day range: {cycle_df['cycle_day'].min()} – {cycle_df['cycle_day'].max()}")
print(cycle_df["cycle_day"].value_counts().sort_index().to_string())

# ── Cycle phases (using conservative 33-day average observed) ─────────────────
# Cycles observed: 33, 37, 41, 34, 39 days → median ~37, use standard phases
# Menstrual: 1-5, Follicular: 6-13, Ovulatory: 14-16, Luteal: 17+
def phase(day):
    if day <= 5:   return "1-Menstrual\n(days 1–5)"
    if day <= 13:  return "2-Follicular\n(days 6–13)"
    if day <= 16:  return "3-Ovulatory\n(days 14–16)"
    return          "4-Luteal\n(days 17+)"

cycle_df["phase"] = cycle_df["cycle_day"].apply(phase)
PHASE_ORDER = ["1-Menstrual\n(days 1–5)", "2-Follicular\n(days 6–13)",
               "3-Ovulatory\n(days 14–16)", "4-Luteal\n(days 17+)"]

# ── Fig 13: Symptom scores by cycle phase ────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
axes = axes.flatten()
syms_to_plot = ["sinuses", "back_pain", "skin", "ears", "neck_pain", "composite"]
cycle_df["composite"] = cycle_df[SYMPTOMS].mean(axis=1)

for ax, sym in zip(axes, syms_to_plot):
    sub = cycle_df[["phase", sym]].dropna()
    sns.boxplot(data=sub, x="phase", y=sym, order=PHASE_ORDER,
                palette=["#e15759", "#4e79a7", "#59a14f", "#f28e2b"],
                width=0.55, ax=ax)
    # Kruskal-Wallis across phases
    groups = [sub.loc[sub["phase"] == p, sym].dropna() for p in PHASE_ORDER]
    groups = [g for g in groups if len(g) > 1]
    if len(groups) >= 2:
        stat, p = stats.kruskal(*groups)
        ax.set_title(f"{sym}  (KW p={p:.3f})", fontsize=10)
    else:
        ax.set_title(sym, fontsize=10)
    ax.set_xlabel("")
    ax.set_xticklabels([l.split("\n")[0] for l in PHASE_ORDER], fontsize=8)
    ax.set_ylabel("Score")

fig.suptitle("Symptom Severity by Menstrual Cycle Phase\n(Kruskal-Wallis p across phases)", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("fig13_cycle_phase_symptoms.png")
plt.close()
print("Saved fig13_cycle_phase_symptoms.png")

# ── Fig 14: Continuous cycle day vs composite (scatter + loess-style smooth) ──
cycle_clean = cycle_df[["cycle_day", "composite"]].dropna()

fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(cycle_clean["cycle_day"], cycle_clean["composite"],
           alpha=0.4, s=30, color="#4e79a7", zorder=2)

# Rolling mean by cycle day (bin every 3 days)
cycle_clean["day_bin"] = ((cycle_clean["cycle_day"] - 1) // 3) * 3 + 2
rolling = cycle_clean.groupby("day_bin")["composite"].mean()
ax.plot(rolling.index, rolling.values, color="#e15759", lw=2.5,
        marker="o", markersize=5, label="3-day rolling mean", zorder=3)

# Shade phases
ax.axvspan(1, 5, alpha=0.08, color="#e15759", label="Menstrual")
ax.axvspan(6, 13, alpha=0.08, color="#4e79a7", label="Follicular")
ax.axvspan(14, 16, alpha=0.08, color="#59a14f", label="Ovulatory")
ax.axvspan(17, cycle_clean["cycle_day"].max(), alpha=0.06, color="#f28e2b", label="Luteal")

r, p = stats.spearmanr(cycle_clean["cycle_day"], cycle_clean["composite"])
ax.set_title(f"Composite Symptom Score Across Cycle Days\nSpearman r={r:.2f}, p={p:.3f}", pad=12)
ax.set_xlabel("Cycle day (day 1 = first day of period)")
ax.set_ylabel("Mean symptom score")
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.savefig("fig14_cycle_day_continuous.png")
plt.close()
print("Saved fig14_cycle_day_continuous.png")

# ── Fig 15: Heatmap – symptom mean per cycle phase ───────────────────────────
phase_means = (
    cycle_df.groupby("phase")[["sinuses", "back_pain", "skin", "ears", "neck_pain"]]
    .mean()
    .reindex(PHASE_ORDER)
)
phase_means.index = ["Menstrual\n1–5", "Follicular\n6–13", "Ovulatory\n14–16", "Luteal\n17+"]

fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(phase_means.T, annot=True, fmt=".2f", cmap="YlOrRd",
            linewidths=0.5, ax=ax, cbar_kws={"label": "Mean Score"})
ax.set_title("Mean Symptom Score by Cycle Phase", pad=12)
ax.set_xlabel("")
ax.set_ylabel("")
plt.tight_layout()
plt.savefig("fig15_cycle_phase_heatmap.png")
plt.close()
print("Saved fig15_cycle_phase_heatmap.png")

# ── Print cycle summary ───────────────────────────────────────────────────────
print("\n── Cycle phase symptom means ──")
print(phase_means.to_string())

print("\n── Cycle phase observation counts ──")
print(cycle_df["phase"].value_counts().sort_index())

print("\n── Cycle correlation (day vs each symptom) ──")
for sym in ["sinuses", "back_pain", "skin", "ears", "composite"]:
    sub = cycle_df[["cycle_day", sym]].dropna()
    if len(sub) > 5:
        r, p = stats.spearmanr(sub["cycle_day"], sub[sym])
        print(f"  {sym}: r={r:.2f}, p={p:.3f}")
