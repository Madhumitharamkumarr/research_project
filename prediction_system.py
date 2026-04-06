import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import os

# Create directory for visualizations
os.makedirs('plots', exist_ok=True)

# ==========================================
# Step 1: Load Real Datasets
# ==========================================
print("--- Step 1: Loading Datasets ---")

# 1. Form Dataset (Survey Data)
df_form = pd.read_csv('skin_dataset_1000 - Copy.csv')

# 2. Climate Dataset
df_climate = pd.read_csv('FAOSTAT_data_en_11-1-2024.csv', low_memory=False)

# 3. Nutrients Dataset (Mocking this as it wasn't provided)
data_nutrients = {
    'food_name': ['Salmon', 'Spinach', 'Orange', 'Milk', 'Almonds', 'Broccoli', 'Eggs', 'Lentils', 'Yogurt'],
    'high_in': ['Vitamin D', 'Iron', 'Vitamin C', 'Calcium', 'Vitamin E', 'Vitamin C', 'Vitamin D', 'Iron', 'Calcium'],
    'protein': [20, 3, 1, 3, 21, 3, 13, 9, 10],
    'fat': [13, 0, 0, 1, 49, 0, 11, 0, 1]
}
df_nutrients = pd.DataFrame(data_nutrients)

print(f"Loaded {len(df_form)} rows of survey data.")
print(f"Loaded {len(df_climate)} rows of climate data.")

# Rename complex columns for ease of use
form_column_mapping = {
    'Enter your age': 'Age',
    'Gender ': 'Gender',
    'Your Skin Type': 'Skin Type',
    'Do you experience dry or cracked lips?': 'Dry lips',
    'Do you experience dry or flaky skin?': 'Dry skin',
    'Do you experience acne or breakouts?': 'Acne',
    'Skin irritation or redness during seasonal change?': 'Skin irritation',
    'In which season you have skin issues ?': 'Season with skin issues',
    'Average daily sun exposure (minutes)': 'Sun exposure',
    ' Daily water intake (liters) ': 'Water intake',
    'How often do you consume fruits and vegetables?': 'Fruit & vegetable intake',
    '  How often do you consume dairy products?  ': 'Dairy intake',
    '  How often do you consume nuts, seeds, or whole grains?  ': 'Nuts intake',
    '  Do you take vitamin supplements?  ': 'Vitamin supplements',
    'Have you ever been diagnosed with a vitamin or mineral deficiency?': 'Diagnosed deficiency',
    'How fast does your skin heal from cuts or acne marks?': 'Healing speed',
    'Do you spend time outdoors regularly (not just travel)?': 'Outdoor activity'
}

df_form.rename(columns=form_column_mapping, inplace=True)

# --- NEW: Automated Nutrient Discovery ---
def discover_and_extract_nutrients(df):
    # Split, clean, and find all unique nutrients in the population
    exploded = df['Diagnosed deficiency'].astype(str).str.split(',').explode()
    cleaned = exploded.str.strip().str.title()
    # Filter out noise
    noise = ['No / Not Tested', 'Nil', '', 'No', 'None', 'Normal', 'Tested']
    unique_nutrients = [n for n in cleaned.unique() if n not in noise and len(n) > 2]
    
    # We'll focus on the Top 10 for the analytical suite
    top_nutrients = cleaned[cleaned.isin(unique_nutrients)].value_counts().head(10).index.tolist()
    
    for nutrient in top_nutrients:
        df[nutrient] = df['Diagnosed deficiency'].astype(str).str.contains(nutrient, case=False, regex=False).astype(int)
    
    return df, top_nutrients

df_form, nutrient_targets = discover_and_extract_nutrients(df_form)
print(f"Discovered and extracted {len(nutrient_targets)} nutrients: {', '.join(nutrient_targets)}")

# ==========================================
# Step 2: Clean the Datasets
# ==========================================
print("\n--- Step 2: Cleaning Datasets ---")

# a. Remove unnecessary columns
columns_to_drop = ['Timestamp', 'Email Address', 'Any other skin or health issues you want to mention? ', 'Do your skin issues worsen during specific seasons?', 'Do you experience burning, redness, or cracks at the corners of the lips?']
df_form.drop(columns=[col for col in columns_to_drop if col in df_form.columns], inplace=True, errors='ignore')

# b. Remove duplicates
initial_len = len(df_form)
df_form.drop_duplicates(inplace=True)
print(f"Removed duplicates: {initial_len - len(df_form)}")

# c. Handle missing values (Fill with mode for categorical/numerical columns)
for col in df_form.columns:
    if df_form[col].isnull().any():
        mode_val = df_form[col].mode()[0]
        df_form[col] = df_form[col].fillna(mode_val)

# Handle potential string ages like "20.0" -> convert to float
df_form['Age'] = pd.to_numeric(df_form['Age'], errors='coerce')
df_form['Age'] = df_form['Age'].fillna(df_form['Age'].median())

print(f"Handled missing values.")

# ==========================================
# Step 4: Feature Engineering
# ==========================================
print("\n--- Step 4: Feature Engineering ---")

# a. Create age groups
bins = [0, 18, 30, 45, 60, 100]
labels = ['<18', '19-30', '31-45', '46-60', '>60']
df_form['Age Group'] = pd.cut(df_form['Age'], bins=bins, labels=labels)

# b. Convert months to seasons in climate dataset
season_mapping = {
    'December': 'Winter', 'January': 'Winter', 'February': 'Winter',
    'March': 'Spring', 'April': 'Spring', 'May': 'Spring',
    'June': 'Summer', 'July': 'Summer', 'August': 'Summer',
    'September': 'Rainy', 'October': 'Rainy', 'November': 'Rainy'
}

# Filter out non-month rows (e.g. Dec-Jan-Feb)
df_climate = df_climate[df_climate['Months'].isin(season_mapping.keys())].copy()
df_climate['Season'] = df_climate['Months'].map(season_mapping)

# c. Calculate seasonal average temperature
# First convert Value to numeric
df_climate['Value'] = pd.to_numeric(df_climate['Value'], errors='coerce')
seasonal_temp = df_climate.groupby('Season')['Value'].mean().reset_index()
seasonal_temp.rename(columns={'Value': 'Seasonal_Avg_Temp'}, inplace=True)

# Merge seasonal temp back to form based on 'Season with skin issues'
# Since some users put multiple seasons like "Summer, Winter", we simplify by picking the first word.
df_form['Season with skin issues'] = df_form['Season with skin issues'].astype(str).apply(lambda x: x.split(',')[0].strip())
df_form = df_form.merge(seasonal_temp, left_on='Season with skin issues', right_on='Season', how='left')

# Fill missing temps with overall mean temp
overall_mean_temp = seasonal_temp['Seasonal_Avg_Temp'].mean()
df_form['Seasonal_Avg_Temp'] = df_form['Seasonal_Avg_Temp'].fillna(overall_mean_temp)

df_form.drop(columns=['Season'], inplace=True, errors='ignore')
print("Engineered Age Groups, Seasons, and merged Seasonal Average Temp.")


# ==========================================
# Step 5: Create target variable (Deficiency_Risk)
# ==========================================
print("\n--- Step 5: Creating Target Variable ---")

# Clean up encoding issues in critical columns (non-standard dashes)
cols_to_fix = ['Sun exposure', 'Water intake']
for col in cols_to_fix:
    # Replace non-standard characters sometimes found in CSV exports with standard ones
    df_form[col] = df_form[col].astype(str).str.replace('', '-', regex=False).str.replace('–', '-', regex=False)

def calculate_risk(row):
    risk_score = 0
    
    # Deficiency check
    diag = str(row['Diagnosed deficiency']).lower()
    if any(x in diag for x in ['vitamin', 'iron', 'calcium', 'zinc', 'haemoglobin', 'both']) and not all(y in diag for y in ['no / not tested', 'nil', 'no']):
        risk_score += 2
        
    # Sun exposure
    sun = str(row['Sun exposure'])
    if 'Less than 10' in sun:
        risk_score += 1
    elif '10' in sun: # 10-30
        risk_score += 0.5
        
    # Fruit & Veg
    fv = str(row['Fruit & vegetable intake'])
    if 'Rarely' in fv:
        risk_score += 1
    elif 'Sometimes' in fv:
        risk_score += 0.5
        
    # Water
    water = str(row['Water intake'])
    if 'Less than 1' in water:
        risk_score += 1
    elif '1' in water: # 1-2
        risk_score += 0.5
        
    # Symptoms
    if str(row['Dry skin']) == 'Often': risk_score += 1
    elif str(row['Dry skin']) == 'Sometimes': risk_score += 0.5
    
    if str(row['Dry lips']) == 'Often': risk_score += 1
    elif str(row['Dry lips']) == 'Sometimes': risk_score += 0.5

    # Healing speed
    if str(row['Healing speed']) == 'Slow': risk_score += 1
    elif str(row['Healing speed']) == 'Normal': risk_score += 0.5
        
    if risk_score >= 4:
        return 'High'
    elif risk_score >= 2:
        return 'Medium'
    else:
        return 'Low'

df_form['Deficiency_Risk'] = df_form.apply(calculate_risk, axis=1)
print(f"Target variable 'Deficiency_Risk' distribution: \n{df_form['Deficiency_Risk'].value_counts()}")

# Save a copy before encoding to use for visualizations
df_vis = df_form.copy()

# ==========================================
# Step 3: Encode Categorical text columns
# ==========================================
print("\n--- Step 3: Encoding Categorical Data ---")
target_col = 'Deficiency_Risk'
nutrient_targets = ['Vitamin D', 'Iron', 'Calcium', 'Vitamin B12']

categorical_cols = df_form.select_dtypes(include=['object', 'category']).columns.tolist()
# Exclude the numeric nutrient columns we just created from label encoding
categorical_cols = [c for c in categorical_cols if c not in nutrient_targets]
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df_form[col] = le.fit_transform(df_form[col].astype(str))
    encoders[col] = le

print("Applied LabelEncoder to all categorical columns.")


# ==========================================
# Step 6: Split dataset into Train & Test
# ==========================================
print("\n--- Step 6: Splitting Dataset ---")
# Drop all target columns from X
X = df_form.drop(columns=[target_col] + nutrient_targets)
y_all = df_form[[target_col] + nutrient_targets]

X_train, X_test, y_train_all, y_test_all = train_test_split(X, y_all, test_size=0.2, random_state=42)

# Separate y for training
y_train = y_train_all[target_col]
y_test = y_test_all[target_col]

print(f"Training size: {X_train.shape[0]} samples, Testing size: {X_test.shape[0]} samples.")


# ==========================================
# Step 7 & 8: Train & Evaluate Models (Extended)
# ==========================================
print("\n--- Step 7 & 8: Training & Evaluating Models ---")

# Train Overall Risk Models
models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42)
}

trained_models = {}
metrics_results = []
best_acc = 0
best_model_name = ""
best_model = None

for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    metrics_results.append({'Model': name, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1 Score': f1})
    print(f"{name:20s} -> Accuracy: {acc:.4f} | F1: {f1:.4f}")
    if acc > best_acc:
        best_acc = acc
        best_model_name = name
        best_model = model

print(f"\n=> Best Model Selected: {best_model_name} (Acc: {best_acc:.2%})")

# NEW: Train models for each specific nutrient
nutrient_models = {}
print("\nTraining specific nutrient deficiency predictors...")
for nutrient in nutrient_targets:
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train_all[nutrient])
    nutrient_models[nutrient] = clf
    score = clf.score(X_test, y_test_all[nutrient])
    print(f"  - Model for {nutrient:10s} -> Accuracy: {score:.4f}")

# Evaluate Confusion Matrix for the best risk model
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)


# ==========================================
# Step 9: Create Professional Visualizations
# ==========================================
print("\n--- Step 9: Creating Visualizations ---")
sns.set_theme(style="whitegrid")

# 1. Age Group vs Deficiency Risk
plt.figure(figsize=(10, 6))
sns.countplot(data=df_vis, x='Age Group', hue='Deficiency_Risk', palette='viridis', order=['<18', '19-30', '31-45', '46-60', '>60'])
plt.title('Age Group vs Deficiency Risk', fontsize=16)
plt.tight_layout()
plt.savefig('plots/1_age_group_vs_risk.png', dpi=300)
plt.close()

# 2. Season vs Skin Issues (Using Skin Type as requested flavor)
plt.figure(figsize=(10, 6))
sns.countplot(data=df_vis, x='Season with skin issues', hue='Skin Type', palette='Set2')
plt.title('Season vs Skin Issues', fontsize=16)
plt.tight_layout()
plt.savefig('plots/2_season_vs_skin_issues.png', dpi=300)
plt.close()

# 3. Sun Exposure vs Deficiency Risk
plt.figure(figsize=(10, 6))
sns.countplot(data=df_vis, x='Sun exposure', hue='Deficiency_Risk', palette='magma')
plt.title('Sun Exposure vs Deficiency Risk', fontsize=16)
plt.tight_layout()
plt.savefig('plots/3_sun_exposure_vs_risk.png', dpi=300)
plt.close()

# 4. Nutrient Deficiency Distribution (Exploded view)
plt.figure(figsize=(12, 8))

def clean_deficiencies(df):
    # Split strings by comma and explode into individual rows
    exploded = df['Diagnosed deficiency'].astype(str).str.split(',').explode()
    # Strip whitespace and filter out "No / Not tested", "Nil", and empty strings
    cleaned = exploded.str.strip()
    filtered = cleaned[~cleaned.str.lower().isin(['no / not tested', 'nil', '', 'no', 'none'])]
    return filtered

deficiency_data_full = clean_deficiencies(df_vis)
if not deficiency_data_full.empty:
    order = deficiency_data_full.value_counts().index
    sns.countplot(y=deficiency_data_full, palette='rocket', order=order, hue=deficiency_data_full, legend=False)
    sns.countplot(y=deficiency_data_full, palette='rocket', order=order, legend=False)
    plt.title('Distribution of Specific Nutrient Deficiencies', fontsize=16)
    plt.xlabel('Count')
    plt.ylabel('Nutrient / Mineral')
plt.tight_layout()
plt.savefig('plots/4_deficiency_distribution.png', dpi=300)
plt.close()
# NEW: Seasonal Deficiency Patterns (Professional Breakdown)
def save_detailed_seasonal_plot(season_name, filename):
    plt.figure(figsize=(12, 7))
    season_df = df_vis[df_vis['Season with skin issues'] == season_name]
    
    # Calculate counts for the Top 10 discovered nutrients
    counts = []
    for nut in nutrient_targets:
        count = season_df['Diagnosed deficiency'].astype(str).str.contains(nut, case=False, regex=False).sum()
        counts.append(count)
    
    sns.barplot(x=nutrient_targets, y=counts, palette='viridis', hue=nutrient_targets, legend=False)
    plt.title(f'Nutrient Deficiency Distribution: {season_name}', fontsize=16, fontweight='bold')
    plt.xlabel('Nutrient Type')
    plt.ylabel('Number of Cases')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'plots/seasonal_{filename}_dist.png', dpi=300)
    plt.close()

# Generate separate charts for each season
save_detailed_seasonal_plot('Summer', 'summer')
save_detailed_seasonal_plot('Winter', 'winter')
save_detailed_seasonal_plot('Monsoon', 'rainy')

# NEW: Combined Seasonal Comparison Chart (Grouped)
plt.figure(figsize=(14, 8))
seasonal_trends = []
for season in ['Summer', 'Winter', 'Monsoon']:
    s_df = df_vis[df_vis['Season with skin issues'] == season]
    for nut in nutrient_targets:
        c = s_df['Diagnosed deficiency'].astype(str).str.contains(nut, case=False, regex=False).sum()
        seasonal_trends.append({'Season': season, 'Nutrient': nut, 'Count': c})

df_trends = pd.DataFrame(seasonal_trends)
sns.barplot(data=df_trends, x='Nutrient', y='Count', hue='Season', palette='Set1')
plt.title('Comparison of Nutrient Deficiencies Across Seasons', fontsize=18, fontweight='bold')
plt.xticks(rotation=45)
plt.ylabel('Case Frequency')
plt.legend(title='Season', loc='upper right')
plt.tight_layout()
plt.savefig('plots/seasonal_combined_comparison.png', dpi=300)
plt.close()

# NEW: Multi-Variable Advanced Visualization
# Analysis of Age Group, Season, and Risk Level for the Top Deficiency
top_nut = nutrient_targets[0]
plt.figure(figsize=(15, 8))
# Create a faceted visualization
g = sns.catplot(
    data=df_vis, kind="count",
    x="Age Group", hue="Deficiency_Risk", col="Season with skin issues",
    palette="coolwarm", height=5, aspect=0.8,
    col_order=['Summer', 'Winter', 'Monsoon']
)
g.fig.suptitle(f'Multivariate Analysis: Age, Season & Risk Level Trends', y=1.05, fontsize=18, fontweight='bold')
plt.savefig('plots/multi_factor_advanced_analysis.png', dpi=300)
plt.close()

# NEW: Multivariate Visualization (Age Group, Season, Sun Exposure, Risk)
plt.figure(figsize=(14, 8))
sns.boxplot(data=df_vis, x='Age Group', y='Seasonal_Avg_Temp', hue='Deficiency_Risk', palette='coolwarm')
plt.title('Multivariate Analysis: Age Group vs Temp vs Risk', fontsize=16)
plt.tight_layout()
plt.savefig('plots/multi_variable_analysis.png', dpi=300)
plt.close()

# 5. Correlation Heatmap
plt.figure(figsize=(12, 10))
corr = df_form.corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap (Encoded Variables)', fontsize=16)
plt.tight_layout()
plt.savefig('plots/5_correlation_heatmap.png', dpi=300)
plt.close()

# 6. Feature Importance Chart (Best Model)
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x=importances[indices], y=X.columns[indices], palette='mako', hue=X.columns[indices], legend=False)
    plt.title(f'Feature Importance ({best_model_name})', fontsize=16)
    plt.tight_layout()
    plt.savefig('plots/6_feature_importance.png', dpi=300)
    plt.close()

# 7. Model Performance Comparison
metrics_df = pd.DataFrame(metrics_results)
metrics_melted = metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Score')
plt.figure(figsize=(10, 6))
sns.barplot(data=metrics_melted, x='Model', y='Score', hue='Metric', palette='pastel')
plt.title('Model Performance Comparison', fontsize=16)
plt.ylim(0, 1.1)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('plots/7_model_performance.png', dpi=300)
plt.close()

# 8. Confusion Matrix Output
plt.figure(figsize=(6, 5))
classes = encoders[target_col].classes_
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title(f'Confusion Matrix ({best_model_name})', fontsize=16)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('plots/8_confusion_matrix.png', dpi=300)
plt.close()

# NEW: Advanced Multivariate - Stacked Bar (Age Group vs Risk stacked by Season)
plt.figure(figsize=(12, 7))
df_stack = df_vis.groupby(['Age Group', 'Season with skin issues', 'Deficiency_Risk'], observed=False).size().unstack(fill_value=0)
df_stack.plot(kind='bar', stacked=True, figsize=(12, 7), colormap='coolwarm')
plt.title('Stacked Risk Analysis: Age Group & Season vs Risk Level', fontsize=16, fontweight='bold')
plt.ylabel('Frequency')
plt.legend(title='Risk Level', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('plots/multi_stacked_analysis.png', dpi=300)
plt.close()

# NEW: Advanced Multivariate - Pairplot for interactions
plt.figure(figsize=(14, 10))
cols_for_pairplot = ['Age', 'Seasonal_Avg_Temp', 'Deficiency_Risk']
# We'll use a copy with risk label for color hue
df_pair = df_vis[cols_for_pairplot].copy()
sns.pairplot(df_pair, hue='Deficiency_Risk', palette='husl', diag_kind='kde')
plt.suptitle('Variable Interaction Analysis (Pairplot)', y=1.02, fontsize=16, fontweight='bold')
plt.savefig('plots/multi_pairplot_analysis.png', dpi=300)
plt.close()

# NEW: Statistical Dataset Insights
highest_deficiency_season = df_vis[df_vis['Deficiency_Risk'] == 'High']['Season with skin issues'].mode()[0]
most_common_deficiency = deficiency_data_full.mode()[0] if not deficiency_data_full.empty else "N/A"

print("\n--- Step 9.1: Dataset Analytical Insights ---")
print(f"Top Most Common Deficiency     : {most_common_deficiency}")
print(f"Highest Risk Season            : {highest_deficiency_season}")
if hasattr(best_model, 'feature_importances_'):
    top_feature = X.columns[np.argsort(best_model.feature_importances_)[-1]]
    print(f"Top Influencing Lifestyle Factor: {top_feature}")

print("-> Advanced analytics and multivariate plots saved in 'plots/' directory.")


# ==========================================
# Step 10: Recommendation System
# ==========================================
print("\n--- Step 10: Diet Recommendation System ---")
def get_recommendation(def_risk, diag_def):
    if def_risk == 'High' and diag_def != 'None':
        # Retrieve highly nutritious foods matching the missing nutrient
        foods = df_nutrients[df_nutrients['high_in'] == diag_def]['food_name'].tolist()
        if foods:
            return f"{diag_def} deficit suspected. Recommended foods: {', '.join(foods)}."
        return f"{diag_def} deficit suspected. Consider increasing supplements."
    elif def_risk == 'High':
        return "High risk generalized. Maintain general vitamin-rich diet."
    elif def_risk == 'Medium':
        return "Medium risk detected. Focus on a balanced diet rich in varied nutrients."
    else:
        return "Low risk. Your nutrient intake seems satisfactory."

# ==========================================
# Final Output & Example Prediction
# ==========================================
print("\n--- Example Prediction & Output ---")
sample_idx = 0  # Taking standard sample from test
example_x = X_test.iloc[sample_idx:sample_idx+1]
true_y = y_test.iloc[sample_idx]

# Perform Prediction
pred_y = best_model.predict(example_x)[0]

# Decode target
true_label = encoders[target_col].inverse_transform([true_y])[0]
pred_label = encoders[target_col].inverse_transform([pred_y])[0]

# Extract diagnosed deficiency for recommendation text
diag_def_cat = example_x['Diagnosed deficiency'].values[0]
diag_def_label = encoders['Diagnosed deficiency'].inverse_transform([diag_def_cat])[0]

print("Profile Breakdown (Numeric -> Label):")
for col in example_x.columns:
    val = example_x[col].values[0]
    if col in encoders:
        lbl = encoders[col].inverse_transform([val])[0]
        print(f"  - {col}: {lbl} (Code: {val})")
    else:
        print(f"  - {col}: {val}")
        
print(f"\n[Result] True Risk Level : {true_label}")
print(f"[Result] Predicted Risk  : {pred_label}")
print(f"[Action] Recommendation  : {get_recommendation(pred_label, diag_def_label)}")


# ==========================================
# Step 11: Interactive User Prediction & Comparison
# ==========================================
def interactive_prediction():
    print("\n" + "="*50)
    print("      NEW FEATURE: INTERACTIVE USER PREDICTION")
    print("="*50)
    print("Enter your details to predict your nutrient deficiency risk.\n")

    try:
        # 1. User Inputs
        age = float(input("Enter your Age (e.g., 25): "))
        
        print("\nSeasons available: Winter, Summer, Rainy, Spring")
        season = input("Enter current Season with skin issues: ").strip().capitalize()
        
        print("\nSun exposure levels: More than 30, 10-30, Less than 10")
        sun = input("Enter daily Sun exposure (minutes): ").strip()
        # Clean up dash if user typed minus
        sun = sun.replace('-', '-') # Ensure standard minus
        
        print("\nWater intake levels: Less than 1, 1-2, More than 2")
        water = input("Enter daily Water intake (liters): ").strip()
        water = water.replace('-', '-')
        
        print("\nSkin issues (Dry skin): Often, Sometimes, Never")
        dry_skin = input("Do you experience dry or flaky skin?: ").strip().capitalize()

        # 2. Prepare Data for Prediction
        # We need to fill a full row with same columns as X
        user_data = {}
        for col in X.columns:
            user_data[col] = df_form[col].mode()[0] # Default to mode for unspecified columns

        # Override with user inputs
        user_data['Age'] = age
        user_data['Season with skin issues'] = season
        user_data['Sun exposure'] = sun
        user_data['Water intake'] = water
        user_data['Dry skin'] = dry_skin
        
        # Recalculate Age Group
        user_data['Age Group'] = pd.cut([age], bins=bins, labels=labels)[0]
        
        # Calculate Seasonal_Avg_Temp based on season
        temp_row = seasonal_temp[seasonal_temp['Season'] == season]
        if not temp_row.empty:
            user_data['Seasonal_Avg_Temp'] = temp_row['Seasonal_Avg_Temp'].values[0]
        else:
            user_data['Seasonal_Avg_Temp'] = overall_mean_temp

        # Create DataFrame
        df_user = pd.DataFrame([user_data])

        # 3. Encode User Data
        for col in df_user.columns:
            if col in encoders:
                le = encoders[col]
                val = str(df_user[col].values[0])
                # Check if value exists in encoder, if not find closest or default
                if val in le.classes_:
                    df_user[col] = le.transform([val])
                else:
                    # Default to first class if unknown string provided by user
                    print(f"Warning: '{val}' not recognized for {col}. Using default.")
                    df_user[col] = 0

        # 4. Predict Overall Risk
        user_pred_numeric = best_model.predict(df_user)[0]
        user_risk_label = encoders[target_col].inverse_transform([user_pred_numeric])[0]

        # NEW: Predict Specific Nutrients
        predicted_nutrients = []
        for nutrient, model_clf in nutrient_models.items():
            if model_clf.predict(df_user)[0] == 1:
                predicted_nutrients.append(nutrient)

        print(f"\n>>> OVERALL PREDICTED RISK LEVEL: {user_risk_label} <<<")
        if predicted_nutrients:
            print(f">>> LIKELY DEFICIENCIES: {', '.join(predicted_nutrients)} <<<")
        else:
            print(">>> LIKELY DEFICIENCIES: None detected (Balanced) <<<")
            
        print(f">>> RECOMMENDATION: {get_recommendation(user_risk_label, predicted_nutrients[0] if predicted_nutrients else 'None')} <<<")

        # 5. Generate Comparison Visualization (Risk Distribution)
        print("\nGenerating risk comparison chart...")
        plt.figure(figsize=(10, 6))
        risk_counts = df_vis[target_col].value_counts().sort_index()
        risk_levels = risk_counts.index.tolist()
        counts = risk_counts.values.tolist()
        colors = ['#2ecc71' if r == 'Low' else '#f1c40f' if r == 'Medium' else '#e74c3c' for r in risk_levels]
        bars = plt.bar(risk_levels, counts, color=colors, alpha=0.6, edgecolor='black')
        
        # We only highlight in this specific user result, but keep population charts clean
        if user_risk_label in risk_levels:
            user_idx = risk_levels.index(user_risk_label)
            bars[user_idx].set_alpha(1.0)
            bars[user_idx].set_linewidth(3)
            bars[user_idx].set_edgecolor('blue')
            plt.text(user_idx, counts[user_idx] + 5, 'YOU ARE HERE', ha='center', fontweight='bold', color='blue')

        plt.title('Your Risk Level vs Dataset Population', fontsize=16)
        plt.tight_layout()
        plt.savefig('plots/9_user_comparison.png', dpi=300)
        plt.close()
        
        # [REFINED] Dataset Seasonal charts will no longer have "Your Position" to remain professional.
        # User results are only shown in 9_user_comparison.png above.

        # 6. Save Health Analysis Report
        with open('health_analysis_report.txt', 'w') as f:
            f.write("==================================================\n")
            f.write("    ADVANCED SEASONAL HEALTH ANALYTICS REPORT\n")
            f.write("==================================================\n")
            f.write(f"USER PROFILE SUMMARY:\n")
            f.write(f"  - Profile: Age {age}, {season} season exposure\n")
            f.write(f"  - Key Symptoms: {dry_skin} dry skin issues\n\n")
            f.write(f"PREDICTIONS & DIAGNOSIS:\n")
            f.write(f"  - Overall Deficiency Risk: {user_risk_label} RISK\n")
            f.write(f"  - Suspected Deficiencies : {', '.join(predicted_nutrients) if predicted_nutrients else 'None Detected'}\n\n")
            f.write(f"ANALYTICAL INSIGHTS (Population Trends):\n")
            f.write(f"  - Dataset Trend: {most_common_deficiency} is the #1 deficiency in our records.\n")
            f.write(f"  - Season Alert : {highest_deficiency_season} carries the highest deficiency risk.\n")
            f.write(f"  - Feature Alert: {top_feature} is the most critical factor for your risk.\n\n")
            f.write(f"PERSONALIZED ACTION PLAN:\n")
            f.write(f"  - {get_recommendation(user_risk_label, predicted_nutrients[0] if predicted_nutrients else 'None')}\n")
            f.write("==================================================\n")
        
        print("\nFull health report saved as 'health_analysis_report.txt'.")
        print("Visualization charts updated in 'plots/' directory.")

    except Exception as e:
        print(f"\nAn error occurred during interactive prediction: {e}")
        print("Please ensure you enter values exactly as displayed in the options.")

# Execute interactive prediction if not running in a non-interactive environment
if __name__ == "__main__":
    choice = input("\nWould you like to perform a new interactive prediction? (y/n): ").lower()
    if choice == 'y':
        interactive_prediction()
    else:
        print("\nSkipping interactive prediction. Thank you!")
