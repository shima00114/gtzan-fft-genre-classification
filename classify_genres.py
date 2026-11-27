import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import fft
from scipy.io import wavfile

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_fft_features(data_dir="./data/genres", genres=None, n_components=20000):
    """
    WAVファイルを読み込み、FFT振幅スペクトルの低周波成分（先頭 n_components 個）を抽出する
    """
    if genres is None:
        genres = ["classical", "jazz", "pop", "rock"]

    X, Y = [], []

    for label, genre in enumerate(genres):
        genre_dir = os.path.join(data_dir, genre)
        wav_files = sorted([f for f in os.listdir(genre_dir) if f.endswith(".wav")])

        for filename in wav_files:
            filepath = os.path.join(genre_dir, filename)
            _, audio = wavfile.read(filepath)

            # ステレオ音声の場合はモノラル化
            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            # 高速フーリエ変換（FFT）により振幅スペクトルを抽出
            fft_spectrum = np.abs(fft.fft(audio))
            X.append(fft_spectrum[:n_components])
            Y.append(label)

    return np.array(X, dtype=np.float64), np.array(Y)


def run_experiment():
    genres = ["classical", "jazz", "pop", "rock"]

    # 1. データ読み込みと特徴量抽出 (shape: (40, 20000))
    X, Y = load_fft_features(data_dir="./data/genres", genres=genres, n_components=20000)
    print(f"Dataset shape: X={X.shape}, Y={Y.shape}")

    # 2. 層化抽出による学習・テスト分割 (Train: 28, Test: 12)
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.3, stratify=Y, random_state=1
    )

    # 3. 3分割層化交差検証によるハイパーパラメータ探索設定
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=1)

    models_and_params = {
        "Naive Bayes": (
            Pipeline([("clf", GaussianNB())]),
            {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]},
        ),
        "Logistic Regression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=1)),
            ]),
            {"clf__C": [0.001, 0.01, 0.1, 1.0]},
        ),
        "k-NN": (
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {
                "scaler": ["passthrough", StandardScaler()],
                "clf__n_neighbors": [1, 3, 5],
                "clf__weights": ["uniform", "distance"],
            },
        ),
        "SVM (RBF)": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", random_state=1))]),
            {
                "scaler": ["passthrough", StandardScaler()],
                "clf__C": [1, 10, 100],
                "clf__gamma": [1e-6, 1e-5, "scale"],
            },
        ),
        "Random Forest": (
            Pipeline([("clf", RandomForestClassifier(random_state=1))]),
            {
                "clf__n_estimators": [100, 300],
                "clf__max_features": ["sqrt", "log2"],
            },
        ),
    }

    # 4. グリッドサーチおよび最適モデルでの再学習・評価
    results = []

    for name, (pipeline, param_grid) in models_and_params.items():
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
        )
        grid.fit(X_train, Y_train)
        best_model = grid.best_estimator_

        # 最適パラメータでの学習時間計測と予測
        start_time = time.perf_counter()
        best_model.fit(X_train, Y_train)
        fit_time = time.perf_counter() - start_time

        train_acc = accuracy_score(Y_train, best_model.predict(X_train))
        y_pred = best_model.predict(X_test)
        test_acc = accuracy_score(Y_test, y_pred)

        results.append({
            "Model": name,
            "CV Accuracy": round(grid.best_score_, 4),
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Gap (Train - Test)": round(train_acc - test_acc, 4),
            "Fit Time [s]": round(fit_time, 4),
            "Best Params": grid.best_params_,
        })

        print(f"\n=== {name} ===")
        print(f"Best Params: {grid.best_params_}")
        print(classification_report(Y_test, y_pred, target_names=genres, zero_division=0))

    # 5. モデル比較サマリー表の出力
    summary_df = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False)
    print("\n=== Model Comparison Summary ===")
    print(summary_df.drop(columns=["Best Params"]).to_string(index=False))


if __name__ == "__main__":
    run_experiment()
