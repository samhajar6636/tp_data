# =====================================================
# TP : Nettoyage du dataset Ames Housing
# =====================================================

# Importation des bibliothèques
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# Chargement du dataset
# =====================================================

df = pd.read_csv("AmesHousing.csv")

# =====================================================
# Affichage des valeurs manquantes
# =====================================================

VM = pd.DataFrame({
    'Colonne': df.columns.values,
    'nbr de VM': df.isna().sum().values,
    '% de VM': 100 * df.isna().sum().values / len(df)
})

VM = VM[VM['nbr de VM'] > 0]

print("\nValeurs manquantes :")
print(VM.sort_values(by='nbr de VM',
                     ascending=False).reset_index(drop=True))

# =====================================================
# Suppression des colonnes avec plus de 50% de VM
# =====================================================

seuil = 50

colonnes_supprimees = VM[VM['% de VM'] > seuil]['Colonne']

df.drop(columns=colonnes_supprimees,
        inplace=True)

print("\nColonnes supprimées :")
print(list(colonnes_supprimees))

# =====================================================
# Colonnes contenant encore des VM
# =====================================================

colonnes_avec_VM = df.columns[df.isna().sum() > 0]

print("\nColonnes contenant des VM :")
for col in colonnes_avec_VM:
    print(col)

# =====================================================
# Remplacement des VM numériques par la moyenne
# =====================================================

num_VM = [
    'Lot Frontage',
    'Mas Vnr Area',
    'BsmtFin SF 1',
    'BsmtFin SF 2',
    'Bsmt Unf SF',
    'Total Bsmt SF',
    'Bsmt Full Bath',
    'Bsmt Half Bath',
    'Garage Yr Blt',
    'Garage Cars',
    'Garage Area'
]

for col in num_VM:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mean())

# =====================================================
# Remplacement des VM catégorielles par le mode
# =====================================================

colonnes_avec_VM = df.columns[df.isna().sum() > 0]

nom_VM = [x for x in colonnes_avec_VM if x not in num_VM]

for col in nom_VM:
    df[col] = df[col].fillna(df[col].mode()[0])

# =====================================================
# Types des colonnes
# =====================================================

types = pd.DataFrame({
    'Colonne': df.columns,
    'Type': df.dtypes
})

print("\nTypes des colonnes :")
print(types)

# =====================================================
# Transformation de MS SubClass en variable catégorielle
# =====================================================

if 'MS SubClass' in df.columns:
    df['MS SubClass'] = df['MS SubClass'].astype(str)

# =====================================================
# Encodage des variables catégorielles
# =====================================================

df = pd.get_dummies(df,
                    drop_first=True)

# =====================================================
# Séparation Train / Test
# =====================================================

train = df.sample(frac=0.8,
                  random_state=9)

test = df.drop(train.index)

# =====================================================
# Variable cible
# =====================================================

train_cible = train.pop('SalePrice')
test_cible = test.pop('SalePrice')

# =====================================================
# Standardisation
# =====================================================

variables_pred = train.columns

for col in variables_pred:

    moyenne = train[col].mean()
    ecart_type = train[col].std()

    if ecart_type == 0:
        ecart_type = 1e-20

    train[col] = (train[col] - moyenne) / ecart_type
    test[col] = (test[col] - moyenne) / ecart_type

# =====================================================
# Vérification finale
# =====================================================

print("\nDimensions Train :", train.shape)
print("Dimensions Test :", test.shape)
print("Dimensions y_train :", train_cible.shape)
print("Dimensions y_test :", test_cible.shape)

print("\nPrétraitement terminé avec succès.")