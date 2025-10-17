import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt


dataset_folder = "./data/home-data-for-ml-course"


def reading_datasets():
    X_full = pd.read_csv(f'{dataset_folder}/train.csv', index_col='Id')
    X_test_full = pd.read_csv(f'{dataset_folder}/test.csv', index_col='Id')

    y = X_full.SalePrice
    features = ['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF',
                'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']
    X = X_full[features].copy()
    X_test = X_test_full[features].copy()

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, train_size=0.8, test_size=0.2, random_state=0
    )

    return X_train, X_valid, y_train, y_valid, X_test


def exec_random_forest():
    model_1 = RandomForestRegressor(n_estimators=50, random_state=0)
    model_2 = RandomForestRegressor(n_estimators=100, random_state=0)
    model_3 = RandomForestRegressor(n_estimators=100, criterion='absolute_error', random_state=0)
    model_4 = RandomForestRegressor(n_estimators=200, min_samples_split=20, random_state=0)
    model_5 = RandomForestRegressor(n_estimators=100, max_depth=7, random_state=0)
    return [model_1, model_2, model_3, model_4, model_5]


def score_model(model, X_t, X_v, y_t, y_v):
    model.fit(X_t, y_t)
    preds = model.predict(X_v)
    return mean_absolute_error(y_v, preds)


def calculate_mae(models, X_train, X_valid, y_train, y_valid):
    for i, model in enumerate(models, start=1):
        mae = score_model(model, X_train, X_valid, y_train, y_valid)
        print(f"Model {i} MAE: {mae:.2f}")


def plot_results(model, X_valid, y_valid, num_samples=50):
    preds = model.predict(X_valid)

    # 1. Scatter: реальные vs предсказанные
    plt.figure(figsize=(7, 7))
    plt.scatter(y_valid, preds, alpha=0.5)
    plt.plot([y_valid.min(), y_valid.max()], [y_valid.min(), y_valid.max()], 'r--')
    plt.xlabel("Реальная цена")
    plt.ylabel("Предсказанная цена")
    plt.title("Сравнение: реальные vs предсказанные")
    plt.show()

    # 2. Bar plot: ошибки на первых N объектах
    errors = preds - y_valid
    sample_idx = y_valid.index[:num_samples]

    plt.figure(figsize=(12, 5))
    plt.bar(range(num_samples), errors[:num_samples])
    plt.axhline(0, color='red', linestyle='--')
    plt.xlabel("Дом (первые N)")
    plt.ylabel("Ошибка (предсказание - реальность)")
    plt.title(f"Ошибки модели на первых {num_samples} домах")
    plt.show()

def plot_all_models(models, X_valid, y_valid):
    plt.figure(figsize=(20, 12))

    for i, model in enumerate(models, start=1):
        preds = model.predict(X_valid)

        plt.subplot(2, 3, i)
        plt.scatter(y_valid, preds, alpha=0.5)
        plt.plot([y_valid.min(), y_valid.max()],
                 [y_valid.min(), y_valid.max()],
                 'r--', lw=2)
        plt.xlabel("Реальная цена")
        plt.ylabel("Предсказанная цена")
        plt.title(f"Модель {i}")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("Setup Complete")
    X_train, X_valid, y_train, y_valid, X_test = reading_datasets()
    models = exec_random_forest()
    calculate_mae(models, X_train, X_valid, y_train, y_valid)

    for m in models:
        m.fit(X_train, y_train)

    plot_all_models(models, X_valid, y_valid)

    print("End of the program")