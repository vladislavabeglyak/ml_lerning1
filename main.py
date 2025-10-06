import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("Iris.csv")
print(df.head())

print(df.isnull().sum())

df_clean = df.copy()
df_clean['Id'] = df_clean['Id'].fillna(df_clean['Id'].mode()[0])
df_clean['SepalLengthCm'] = df_clean['SepalLengthCm'].fillna(df_clean['SepalLengthCm'].median())
df_clean['SepalWidthCm'] = df_clean['SepalWidthCm'].fillna(df_clean['SepalWidthCm'].mean())
df_clean['Id'] = df_clean['Id'].astype(int)

print(df_clean.isnull().sum())

numeric_cols = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']


minmax_scaler = MinMaxScaler()
df_minmax = df_clean.copy()
df_minmax[numeric_cols] = minmax_scaler.fit_transform(df_minmax[numeric_cols])

standard_scaler = StandardScaler()
df_standard = df_clean.copy()
df_standard[numeric_cols] = standard_scaler.fit_transform(df_standard[numeric_cols])


df_encoded = pd.get_dummies(df_clean, columns=['Species'], drop_first=False)
print(df_encoded.head())

X = df_encoded.drop(['Id'] + [col for col in df_encoded.columns if 'Species' in col], axis=1)
y = df_encoded['Species_Iris-setosa']  # пример выбора целевой переменной

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"\n6. Разделение: train {X_train.shape}, test {X_test.shape}")

df_clean.to_csv("iris_cleaned.csv", index=False)
df_encoded.to_csv("iris_encoded.csv", index=False)

