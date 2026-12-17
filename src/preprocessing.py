from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def nettoyer_donnees(df):
    cols_a_supprimer = ['alive', 'class', 'deck', 'embark_town']
    return df.drop(columns=[c for c in cols_a_supprimer if c in df.columns])

def creer_preprocesseur():
    num_cols = ['pclass', 'age', 'sibsp', 'parch', 'fare']
    cat_cols = ['sex', 'embarked', 'who', 'adult_male', 'alone']

    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    return ColumnTransformer(transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])
