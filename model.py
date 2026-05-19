import os
import pandas as pd
import kagglehub
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

path = kagglehub.dataset_download("irkaal/foodcom-recipes-and-reviews")
recipe_path = os.path.join(path, "recipes.csv")

df = pd.read_csv(recipe_path)
df = df.fillna("")

df = df[df["RecipeCategory"] != ""]
df = df[df["RecipeCategory"].map(df["RecipeCategory"].value_counts()) > 50]

df = df.sample(20000, random_state=42)

df["text"] = (
    df["Name"].astype(str) + " " +
    df["RecipeIngredientParts"].astype(str)
).str.lower()

X = df["text"]
y = df["RecipeCategory"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

print("\nTraining model...")
model.fit(X_train, y_train)
print("Training completed!")

pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, pred))
print("\nReport:\n", classification_report(y_test, pred))

joblib.dump(model, "recipe_model.pkl")
print("\nModel saved!")

recipe_steps = (
    df.groupby("RecipeCategory")["RecipeInstructions"]
    .apply(lambda x: x.iloc[0])
    .to_dict()
)

joblib.dump(recipe_steps, "recipe_steps.pkl")

print("Steps saved!")