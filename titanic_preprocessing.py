import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# =========================
# 1. Load dataset
# =========================
df = pd.read_csv("titanic_survival.csv")

# preview
print(df.head())

# =========================
# 2. Missing values
# =========================

print(df.shape)
print(df.info())
print(df.isnull().sum())

# Age missing values
age = df['age']
missing_values = age[age.isnull()]
missing_values_count = len(missing_values)
print("Missing Age values:", missing_values_count)

# Cabin missing
print("Missing Cabin:", df['cabin'].isnull().sum())

# =========================
# 3. Handle missing values
# =========================

# drop embarked missing rows
df = df.dropna(subset=['embarked'])

# drop cabin column
df = df.drop(columns=['cabin'])

# impute age (mean)
df['age'] = df['age'].fillna(df['age'].mean())

# impute embarked (mode)
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

# =========================
# 4. Encode categorical variables
# =========================

# sex encoding
df['sex'] = df['sex'].map({'male': 0, 'female': 1})

# embarked one-hot encoding
df = pd.get_dummies(df, columns=['embarked'], drop_first=True)

# =========================
# 5. Feature selection
# =========================

df = df[['pclass', 'sex', 'age', 'fare', 'survived']]

# =========================
# 6. Train / Test split
# =========================

X = df.drop('survived', axis=1)
y = df['survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# =========================
# 7. Feature Scaling
# =========================

# StandardScaler
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

# MinMaxScaler
scaler2 = MinMaxScaler()
X_train_minmax = scaler2.fit_transform(X_train)
X_test_minmax = scaler2.transform(X_test)

print("StandardScaler sample:\n", X_train_std[:5])
print("MinMaxScaler sample:\n", X_train_minmax[:5])