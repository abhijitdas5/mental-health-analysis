import matplotlib.pyplot as plt
import seaborn as sns

def plot_treatment(df):
    sns.countplot(x='treatment', data=df)
    plt.title("Treatment Distribution")
    plt.show()

def plot_gender(df):
    sns.countplot(x='Gender', data=df)
    plt.title("Gender Distribution")
    plt.show()