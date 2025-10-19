import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("train.csv")

df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df['Cabin'].fillna('Unknown', inplace=True)

# Calculate survival rate by gender
gender_survival = df.groupby('Sex')['Survived'].mean().reset_index()

sns.set_style("whitegrid")
plt.figure(figsize=(8,6))
sns.barplot(x='Sex', y='Survived', data=gender_survival, palette='coolwarm')

# Add labels and title
plt.title('Survival Rate by Gender', fontsize=16)
plt.ylabel('Survival Rate', fontsize=14)
plt.ylim(0,1)

# Add exact percentage on top of bars
for index, row in gender_survival.iterrows():
    plt.text(index, row.Survived + 0.02, f"{row.Survived*100:.1f}%", ha='center', fontsize=12)

plt.show()
