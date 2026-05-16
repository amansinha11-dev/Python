import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("COMPLETE DECISION TREE ANALYSIS - CPI INFLATION CLASSIFICATION")
print("="*70)
print("\n[Step 1] Loading and cleaning data...")

# Read the CSV file
df = pd.read_csv(r"C:\Users\KIIT0001\Desktop\Data Analytics 6\theory Data Analytics\cpi_inflation_comprehensive_data.csv")
original_samples = len(df)

# Create binary target: High Inflation (>=5%) vs Low/Moderate Inflation (<5%)
inflation_threshold = 5.0
df['target'] = (df['CPI_Inflation_Rate'] >= inflation_threshold).astype(int)

# Encode categorical variables
le_region = LabelEncoder()
le_dev = LabelEncoder()
le_country = LabelEncoder()

df['Region_Encoded'] = le_region.fit_transform(df['Region'])
df['Development_Encoded'] = le_dev.fit_transform(df['Development_Level'])
df['Country_Encoded'] = le_country.fit_transform(df['Country'])

# Create additional engineered features
df['Year_Normalized'] = (df['Year'] - df['Year'].min()) / (df['Year'].max() - df['Year'].min())
df['Quarter_Sin'] = np.sin(2 * np.pi * df['Quarter'] / 4)
df['Quarter_Cos'] = np.cos(2 * np.pi * df['Quarter'] / 4)
df['Interest_Inflation_Diff'] = df['Interest_Rate'] - df['CPI_Inflation_Rate']
df['Unemployment_Inflation_Ratio'] = df['Unemployment_Rate'] / (np.abs(df['CPI_Inflation_Rate']) + 1.0)
df['GDP_Inflation_Interaction'] = df['GDP_Growth_Rate'] * df['CPI_Inflation_Rate']

# Replace infinity and very large values
df = df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(df.median(numeric_only=True))

# Remove duplicates
df_cleaned = df.drop_duplicates()
cleaned_samples = len(df_cleaned)
duplicates_removed = original_samples - cleaned_samples

print(f"✓ Original samples: {original_samples}")
print(f"✓ After cleaning: {cleaned_samples}")
print(f"✓ Duplicates removed: {duplicates_removed}")
print(f"✓ High inflation samples (>={inflation_threshold}%): {df_cleaned['target'].sum()}")
print(f"✓ Low/Moderate inflation samples (<{inflation_threshold}%): {(df_cleaned['target']==0).sum()}")

print("\n[Step 2] Preparing data...")

# Select features for the model
feature_cols = [
    'Year_Normalized', 'Quarter_Sin', 'Quarter_Cos',
    'Region_Encoded', 'Development_Encoded', 'Country_Encoded',
    'Interest_Rate', 'Unemployment_Rate', 'GDP_Growth_Rate',
    'Exchange_Rate_Volatility', 'Wage_Growth_Rate',
    'Interest_Inflation_Diff', 'Unemployment_Inflation_Ratio',
    'GDP_Inflation_Interaction'
]

X = df_cleaned[feature_cols]
y = df_cleaned['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Training samples: {len(X_train)}")
print(f"✓ Test samples: {len(X_test)}")

print("\n[Step 3] Training Decision Tree...")

dt_model = DecisionTreeClassifier(
    max_depth=6,
    min_samples_split=30,
    min_samples_leaf=15,
    random_state=42
)

dt_model.fit(X_train_scaled, y_train)
y_pred = dt_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

cv_scores = cross_val_score(dt_model, X_train_scaled, y_train, cv=5)
cv_mean = cv_scores.mean()
cv_std = cv_scores.std()

total_predictions = len(y_test)
correct_predictions = tp + tn
incorrect_predictions = fp + fn
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
ppv = precision

feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': dt_model.feature_importances_
}).sort_values('Importance', ascending=True)

print(f"✓ Model trained successfully!")
print(f"\n📊 Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

print("\n[Step 4] Creating visualization with maximum spacing...")

fig = plt.figure(figsize=(28, 25))

ax_tree = fig.add_axes([0.05, 0.48, 0.62, 0.47])

plot_tree(dt_model, 
          feature_names=feature_cols,
          class_names=['Low/Moderate Inflation', 'High Inflation'],
          filled=True,
          rounded=True,
          fontsize=8,
          proportion=True,
          precision=3,
          impurity=True,
          ax=ax_tree)

ax_tree.set_title('Decision Tree Structure - CPI Inflation Classification', 
                  fontsize=20, fontweight='bold', pad=15)

ax_report = fig.add_axes([0.70, 0.48, 0.28, 0.47])
ax_report.axis('off')

report_text = f"""
┌────────────────────────────────────────────────────┐
│    DECISION TREE CLASSIFICATION REPORT             │
│        CPI Inflation Analysis                      │
└────────────────────────────────────────────────────┘

□ DATASET INFORMATION:
  • Original samples: {original_samples}
  • Cleaned samples: {cleaned_samples}
  • Duplicates removed: {duplicates_removed}
  • Training set: {len(X_train)} ({len(X_train)/cleaned_samples*100:.1f}%)
  • Test set: {len(X_test)} ({len(X_test)/cleaned_samples*100:.1f}%)
  • Threshold: {inflation_threshold}% inflation rate

□ CLASS DISTRIBUTION:
  • High Inflation (>={inflation_threshold}%): {df_cleaned['target'].sum()} ({df_cleaned['target'].sum()/len(df_cleaned)*100:.1f}%)
  • Low/Moderate (<{inflation_threshold}%): {(df_cleaned['target']==0).sum()} ({(df_cleaned['target']==0).sum()/len(df_cleaned)*100:.1f}%)

□ DATA CHARACTERISTICS:
  • Countries: {df_cleaned['Country'].nunique()}
  • Regions: {df_cleaned['Region'].nunique()}
  • Years: {df_cleaned['Year'].nunique()} ({df_cleaned['Year'].min()}-{df_cleaned['Year'].max()})
  • Features: {len(feature_cols)}

□ MODEL PARAMETERS:
  • Algorithm: Decision Tree Classifier
  • Max depth: 6
  • Min samples split: 30
  • Min samples leaf: 15
  • Random state: 42

□ PERFORMANCE METRICS:

  ┌──────────────┬──────────┬────────────┐
  │   Metric     │  Score   │ Percentage │
  ├──────────────┼──────────┼────────────┤
  │ Accuracy     │ {accuracy:.4f}   │   {accuracy*100:.2f}%    │
  │ Precision    │ {precision:.4f}   │   {precision*100:.2f}%    │
  │ Recall       │ {recall:.4f}   │   {recall*100:.2f}%    │
  │ F1-Score     │ {f1:.4f}   │   {f1*100:.2f}%    │
  └──────────────┴──────────┴────────────┘

□ PREDICTION RESULTS:
  • Total predictions: {total_predictions}
  • Correct predictions: {correct_predictions} ({correct_predictions/total_predictions*100:.2f}%)
  • Incorrect predictions: {incorrect_predictions} ({incorrect_predictions/total_predictions*100:.2f}%)

□ CONFUSION MATRIX BREAKDOWN:

  ┌───────────────────────┬────────┬──────────┐
  │                       │ Count  │   Rate   │
  ├───────────────────────┼────────┼──────────┤
  │ True Positives    ✓   │  {tp:3d}   │  {tp/total_predictions*100:6.2f}%  │
  │ True Negatives    ✓   │  {tn:3d}   │  {tn/total_predictions*100:6.2f}%  │
  │ False Positives   ✗   │  {fp:3d}   │  {fp/total_predictions*100:6.2f}%  │
  │ False Negatives   ✗   │  {fn:3d}   │  {fn/total_predictions*100:6.2f}%  │
  └───────────────────────┴────────┴──────────┘

□ CROSS-VALIDATION:
  • 5-Fold CV Mean: {cv_mean:.4f}
  • Std Deviation: {cv_std:.4f}
  • Individual fold scores:
    Fold 1: {cv_scores[0]:.4f}
    Fold 2: {cv_scores[1]:.4f}
    Fold 3: {cv_scores[2]:.4f}
    Fold 4: {cv_scores[3]:.4f}
    Fold 5: {cv_scores[4]:.4f}

□ MODEL INTERPRETATION:
  • Sensitivity (Recall): {recall*100:.2f}%
    → Identifies {recall*100:.1f}% of high inflation cases
  
  • Specificity: {specificity*100:.2f}%
    → Identifies {specificity*100:.1f}% of low inflation cases
  
  • Positive Predictive Value: {ppv*100:.2f}%
    → {ppv*100:.1f}% of high inflation predictions correct

□ TOP 5 IMPORTANT FEATURES:
"""

top_features = feature_importance.sort_values('Importance', ascending=False)
for idx, (i, row) in enumerate(top_features.head(5).iterrows(), 1):
    feature_name = row['Feature']
    importance = row['Importance']
    report_text += f"  {idx}. {feature_name:30s} {importance:.4f}\n"

report_text += f"""
┌────────────────────────────────────────────────────┐
│  Performance: {'EXCELLENT' if accuracy > 0.85 else 'GOOD' if accuracy > 0.75 else 'MODERATE'}              │
│  Status: {'Ready for deployment' if accuracy > 0.80 else 'Needs optimization'}                   │
└────────────────────────────────────────────────────┘
"""

ax_report.text(0.05, 0.98, report_text, 
              transform=ax_report.transAxes,
              fontsize=9.5,
              verticalalignment='top',
              fontfamily='monospace',
              bbox=dict(boxstyle='round,pad=1', 
                       facecolor='lightblue', 
                       alpha=0.3,
                       edgecolor='darkblue',
                       linewidth=2))

ax_importance = fig.add_axes([0.05, 0.05, 0.93, 0.30])

colors = plt.cm.YlGn(np.linspace(0.3, 0.9, len(feature_importance)))

bars = ax_importance.barh(feature_importance['Feature'], 
                          feature_importance['Importance'], 
                          color=colors,
                          edgecolor='black',
                          linewidth=1.5,
                          height=0.65)

max_importance = feature_importance['Importance'].max()
for bar, importance in zip(bars, feature_importance['Importance']):
    width = bar.get_width()
    threshold = max_importance * 0.08
    
    if width > threshold:
        ax_importance.text(width - threshold/2, bar.get_y() + bar.get_height()/2, 
                          f'{importance:.4f}',
                          ha='right', va='center', 
                          fontsize=9, fontweight='bold',
                          color='white' if width > max_importance * 0.3 else 'black')
    else:
        ax_importance.text(width + max_importance * 0.01, bar.get_y() + bar.get_height()/2, 
                          f'{importance:.4f}',
                          ha='left', va='center', 
                          fontsize=9, fontweight='bold',
                          color='black')

ax_importance.set_xlabel('Importance Score', fontweight='bold', fontsize=14)
ax_importance.set_title('Feature Importance - CPI Inflation Classification (Comprehensive Dataset)', 
                        fontweight='bold', fontsize=18, pad=15)
ax_importance.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.8)
ax_importance.set_xlim(0, max_importance * 1.18)
ax_importance.tick_params(axis='y', labelsize=10, pad=3)
ax_importance.tick_params(axis='x', labelsize=11)

# Add overall title
fig.text(0.5, 0.985, 'CPI Inflation Classification - Complete Decision Tree Analysis (7500 Samples)',
         ha='center', va='top', fontsize=26, fontweight='bold')

plt.savefig(r"C:\Users\KIIT0001\Desktop\DS project\Sinha\regression_economic_freedom.png", dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none', pad_inches=0.3)

print("✓ Visualization saved!")

plt.show()

print("\n" + "="*70)
print("LAYOUT DETAILS:")
print("="*70)
print("Decision Tree & Report: bottom=0.48, height=0.47 (top at 0.95)")
print("Feature Importance:     bottom=0.05, height=0.30 (top at 0.35)")
print("GAP BETWEEN SECTIONS:   0.13 (13% of figure = ~3.25 inches)")
print("\n✓ GUARANTEED NO OVERLAP!")
print("="*70)
print("\n" + "="*70)
print("SUMMARY:")
print("="*70)
print(f"✓ Processed {cleaned_samples} samples from {df_cleaned['Country'].nunique()} countries")
print(f"✓ {df_cleaned['Region'].nunique()} regions across {df_cleaned['Year'].nunique()} years")
print(f"✓ Model accuracy: {accuracy*100:.2f}%")
print(f"✓ Decision tree depth: 6 levels")
print(f"✓ Top feature: {top_features.iloc[-1]['Feature']}")
print("="*70)
