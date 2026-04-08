from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def train_model(df):
    # Select features
    X = df[['Age']]

    # Target
    y = df['treatment']

    # 🔥 FINAL SAFETY FIX (VERY IMPORTANT)
    X = X.dropna()
    y = y.loc[X.index]

    y = y.dropna()
    X = X.loc[y.index]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Model
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Accuracy
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    return model, acc