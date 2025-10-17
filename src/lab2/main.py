import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.impute import SimpleImputer



dataset_folder = "./data/home-data-for-ml-course"


def reading_datasets():
    X_full = pd.read_csv(f'{dataset_folder}/train.csv', index_col='Id')
    X_test_full = pd.read_csv(f'{dataset_folder}/test.csv', index_col='Id')

    X_full.dropna(axis=0, subset=['SalePrice'], inplace=True)
    y = X_full.SalePrice
    X_full.drop(['SalePrice'], axis=1, inplace=True)

    X = X_full.select_dtypes(exclude=['object'])
    X_test = X_test_full.select_dtypes(exclude=['object'])

    X_train, X_valid, y_train, y_valid = train_test_split(X, y, train_size=0.8, test_size=0.2,
                                                        random_state=0)

    return X_train, X_valid, y_train, y_valid, X_test


def print_train_valid_info(X_train):
    print(X_train.shape)

    missing_val_count_by_column = (X_train.isnull().sum())
    print(missing_val_count_by_column[missing_val_count_by_column > 0])


def check(X_train):
    num_rows = X_train.shape[0]

    num_cols_with_missing = (X_train.isnull().sum() > 0).sum()

    tot_missing = X_train.isnull().sum().sum()

    print("Rows:", num_rows)
    print("Columns with missing:", num_cols_with_missing)
    print("Total missing:", tot_missing)



def score_dataset(X_train, X_valid, y_train, y_valid):
    model = RandomForestRegressor(n_estimators=100, random_state=0)
    model.fit(X_train, y_train)
    preds = model.predict(X_valid)
    return mean_absolute_error(y_valid, preds)


def imputation(X_train, X_valid):
    imputer = SimpleImputer(strategy="median")
    imputed_X_train = pd.DataFrame(imputer.fit_transform(X_train))
    imputed_X_valid = pd.DataFrame(imputer.transform(X_valid))

    imputed_X_train.columns = X_train.columns
    imputed_X_valid.columns = X_valid.columns

    return imputed_X_train, imputed_X_valid


def drop_columns(X_train, X_valid):
    cols_with_missing = [col for col in X_train.columns if X_train[col].isnull().any()]
    reduced_X_train = X_train.drop(cols_with_missing, axis=1)
    reduced_X_valid = X_valid.drop(cols_with_missing, axis=1)
    return reduced_X_train, reduced_X_valid