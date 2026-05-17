import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score,
                              roc_auc_score, classification_report,
                              ConfusionMatrixDisplay, RocCurveDisplay)

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
columns = ['age','sex','cp','trestbps','chol','fbs','restecg',
           'thalach','exang','oldpeak','slope','ca','thal','target']
df = pd.read_csv(url, names=columns, na_values='?')
df.dropna(inplace=True)
df['target'] = (df['target'] > 0).astype(int)
print("Dataset loaded! Shape:", df.shape)
print(df['target'].value_counts())

df.hist(figsize=(14,10), bins=20, color='steelblue', edgecolor='white')
plt.suptitle('Feature Distributions', fontsize=14)
plt.tight_layout()
plt.savefig('distributions.png')
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='Blues')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('heatmap.png')
plt.show()

X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(eval_metric='logloss', random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = {
        'Accuracy':  round(accuracy_score(y_test, y_pred)*100, 2),
        'Precision': round(precision_score(y_test, y_pred)*100, 2),
        'Recall':    round(recall_score(y_test, y_pred)*100, 2),
        'F1-Score':  round(f1_score(y_test, y_pred)*100, 2),
        'ROC-AUC':   round(roc_auc_score(y_test, y_pred)*100, 2),
    }
    print(f"\n{name}:")
    print(classification_report(y_test, y_pred))

results_df = pd.DataFrame(results).T
print("\nModel Comparison:")
print(results_df)
results_df.to_csv('model_results.csv')

best_model = models['Random Forest']
y_pred_best = best_model.predict(X_test)
fig, axes = plt.subplots(1, 3, figsize=(18,5))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_best, ax=axes[0], colorbar=False)
axes[0].set_title('Confusion Matrix')
RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=axes[1])
axes[1].set_title('ROC Curve')
feat_imp = pd.Series(best_model.feature_importances_, index=df.drop('target',axis=1).columns).sort_values(ascending=True)
feat_imp.plot(kind='barh', ax=axes[2], color='steelblue')
axes[2].set_title('Feature Importance')
plt.tight_layout()
plt.savefig('model_performance.png', dpi=150)
plt.show()

print("\nDone! All files saved.")