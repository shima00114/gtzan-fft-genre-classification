---

# 英語版 README (`README.md`)

```markdown
# Music Genre Classification Using FFT Frequency Components (GTZAN Dataset)

[日本語版 README はこちら (README_ja.md)](./README_ja.md)

This repository contains a machine learning project that classifies music genres from raw audio files (WAV format) in the GTZAN Genre Collection. By extracting low-frequency amplitude spectra via Fast Fourier Transform (FFT), five different classification algorithms are tuned, evaluated, and compared.

## Overview
* **Objective**: Evaluate and compare multiple classifiers using only low-frequency FFT amplitude spectra (0 Hz – ~667 Hz) as features, analyze overfitting behavior in high-dimensional/small-sample settings, and verify the impact of hyperparameter tuning.
* **Target Genres (4 Classes)**: `classical`, `jazz`, `pop`, `rock` (10 tracks per genre, 40 tracks in total, ~30 seconds each).
* **Environment**: Google Colaboratory / Python 3

## Dataset & Preprocessing
1. **Audio Loading**: Read WAV files (sampling rate: 22,050 Hz) using `scipy.io.wavfile.read` and convert stereo tracks to mono.
2. **Feature Extraction (FFT)**: Compute the Fast Fourier Transform (`scipy.fft.fft`) and extract the first **20,000 amplitude spectrum components** (covering ~0 Hz to 667 Hz) as feature vectors, resulting in a feature matrix of shape `(40, 20000)`.
3. **Train-Test Split**: Split the 40 samples into 28 training samples and 12 test samples using stratified sampling (`stratify=Y`, `test_size=0.3`, `random_state=1`) to preserve class balance.

## Models & Hyperparameter Tuning
Hyperparameters were tuned exclusively on the training set (28 samples) using 3-fold stratified cross-validation (`StratifiedKFold(n_splits=3)`) with `GridSearchCV`. For distance- and kernel-based classifiers, the inclusion of `StandardScaler` was also evaluated as part of the grid search.

| Algorithm | Search Space | Best Parameters |
| :--- | :--- | :--- |
| **Naive Bayes** (`GaussianNB`) | `var_smoothing`: `[1e-9, 1e-6, 1e-3, 1e-1]` | `var_smoothing=0.001` |
| **Logistic Regression** | `C`: `[0.001, 0.01, 0.1, 1.0]` (with `StandardScaler`) | `C=0.001` |
| **k-NN** | `StandardScaler` on/off, `n_neighbors`: `[1, 3, 5]`, `weights`: `['uniform', 'distance']` | `StandardScaler()`, `n_neighbors=1`, `weights='uniform'` |
| **SVM (RBF)** | `StandardScaler` on/off, `C`: `[1, 10, 100]`, `gamma`: `[1e-6, 1e-5, 'scale']` | `StandardScaler()`, `C=100`, `gamma=1e-6` |
| **Random Forest** | `n_estimators`: `[100, 300]`, `max_features`: `['sqrt', 'log2']` | `n_estimators=300`, `max_features='sqrt'` |

## Experimental Results

The performance of each model retrained on the full training set with its optimal hyperparameters is summarized below:

| Model | CV Accuracy (3-fold) | Train Accuracy | Test Accuracy | Generalization Gap (Train - Test) | Fit Time [s] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Bayes** | 0.7519 | 1.0000 | **0.7500** | 0.2500 | 0.0066 |
| **Logistic Regression** | 0.7185 | 1.0000 | 0.6667 | 0.3333 | 11.7195 |
| **k-NN** | 0.6815 | 1.0000 | 0.5833 | 0.4167 | 0.0270 |
| **SVM (RBF)** | 0.7481 | 1.0000 | 0.5833 | 0.4167 | 0.1746 |
| **Random Forest** | **0.7852** | 1.0000 | 0.5000 | 0.5000 | 0.6932 |

### Key Findings
* **Overfitting in High-Dimensional, Small-Sample Data ($p \gg n$)**: Because the feature dimensionality (20,000) vastly exceeds the training sample size (28), every classifier achieved `1.0000` training accuracy, exhibiting a notable generalization gap on the test set.
* **Advantage of Simpler Models**: `Naive Bayes`, which has strong independence assumptions and low model complexity, achieved the highest test accuracy (**75.0%**), whereas `Random Forest` overfitted the training data and dropped to 50.0% on the test set.
* **Genre-Specific Confusion**: `classical` music was consistently identified with high recall across all models due to its distinct spectral profile, while `pop` was frequently misclassified as `rock` or `jazz`.

## Repository Structure
```text
.
├── README.md                   # English README
├── README_ja.md                # Japanese README
├── audio_classification.ipynb  # Jupyter Notebook containing code and analysis
└── data/
    └── genres/                 # GTZAN audio files (not included in repo)
        ├── classical/
        ├── jazz/
        ├── pop/
        └── rock/

# FFT周波数成分を用いた音楽ジャンル分類 (GTZAN Dataset)

GTZAN Genre Collection の音声データ（WAV形式）から高速フーリエ変換（FFT）により周波数成分（振幅スペクトル）を抽出し、複数の機械学習アルゴリズムを用いて音楽ジャンル（4クラス）の分類および比較・考察を行ったプロジェクトです。

## 概要
* **目的**: 音声の低周波領域（0 Hz 〜 約667 Hz）の振幅スペクトルのみを特徴量として用いた場合の各分類器の性能評価、過学習の傾向分析、およびハイパーパラメータチューニングの効果検証。
* **対象ジャンル (4クラス)**: `classical`, `jazz`, `pop`, `rock` （各ジャンル10曲、計40曲、各約30秒）
* **使用環境**: Google Colaboratory / Python 3

## データセットと前処理
1. **データ読み込み**: `scipy.io.wavfile.read` を用いてWAVファイル（サンプリング周波数 22,050 Hz）を読み込み、ステレオ音声の場合はモノラル化。
2. **特徴量抽出 (FFT)**: 高速フーリエ変換（`scipy.fft.fft`）を適用し、振幅スペクトルの先頭 **20,000成分**（約0 Hz 〜 667 Hzの低周波成分）を特徴量ベクトルとして抽出（形状: `(40, 20000)`）。
3. **データ分割**: データ数が40件と少ないため、クラス比率を保持した層化抽出（`stratify=Y`, `test_size=0.3`, `random_state=1`）により学習データ28件・テストデータ12件に分割。

## 使用モデルとハイパーパラメータ探索
教師データ（28件）に対して3分割層化交差検証（`StratifiedKFold(n_splits=3)`）を用いたグリッドサーチ（`GridSearchCV`）を実行し、最適パラメータを決定しました。距離やカーネルに基づくモデルでは、標準化（`StandardScaler`）の有無も探索対象に含めています。

| アルゴリズム | 探索したパラメータ | 決定された最適パラメータ |
| :--- | :--- | :--- |
| **Naive Bayes** (`GaussianNB`) | `var_smoothing`: `[1e-9, 1e-6, 1e-3, 1e-1]` | `var_smoothing=0.001` |
| **Logistic Regression** | `C`: `[0.001, 0.01, 0.1, 1.0]` (`StandardScaler`併用) | `C=0.001` |
| **k-NN** | `StandardScaler`有無, `n_neighbors`: `[1, 3, 5]`, `weights`: `['uniform', 'distance']` | `StandardScaler()`, `n_neighbors=1`, `weights='uniform'` |
| **SVM (RBF)** | `StandardScaler`有無, `C`: `[1, 10, 100]`, `gamma`: `[1e-6, 1e-5, 'scale']` | `StandardScaler()`, `C=100`, `gamma=1e-6` |
| **Random Forest** | `n_estimators`: `[100, 300]`, `max_features`: `['sqrt', 'log2']` | `n_estimators=300`, `max_features='sqrt'` |

## 実験結果

最適パラメータを用いて教師データ全体で再学習した結果は以下の通りです。

| モデル | CV正確度 (3-fold) | 教師データ正確度 | テストデータ正確度 | 汎化ギャップ (Train - Test) | 学習時間 [秒] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Bayes** | 0.7519 | 1.0000 | **0.7500** | 0.2500 | 0.0066 |
| **Logistic Regression** | 0.7185 | 1.0000 | 0.6667 | 0.3333 | 11.7195 |
| **k-NN** | 0.6815 | 1.0000 | 0.5833 | 0.4167 | 0.0270 |
| **SVM (RBF)** | 0.7481 | 1.0000 | 0.5833 | 0.4167 | 0.1746 |
| **Random Forest** | **0.7852** | 1.0000 | 0.5000 | 0.5000 | 0.6932 |

### 主な考察ポイント
* **高次元・少標本データにおける過学習**: サンプル数（28件）に対して特徴量次元（20,000次元）が極めて大きいため、すべてのモデルで教師データ正確度が `1.0000` に達し、テストデータとの間に大きなギャップ（過学習）が生じました。
* **単純なモデルの優位性**: パラメータ数の少ない `Naive Bayes` がテストデータで最高精度（75.0%）を記録した一方、表現力の高い `Random Forest` は過学習が顕著となりテスト精度が50.0%に留まりました。
* **ジャンルごとの識別傾向**: 周波数帯域の特性が明確な `classical` は全モデルで高い再現率を示したのに対し、`pop` は他のジャンル（特に `rock` や `jazz`）と誤分類されやすい傾向が見られました。

## ディレクトリ構成（想定）
```text
.
├── README.md               # 英語版README
├── README_ja.md            # 日本語版README
├── audio_classification.ipynb  # 分析・実験用Jupyter Notebook
└── data/
    └── genres/             # GTZANデータセット配置ディレクトリ（リポジトリ外）
        ├── classical/
        ├── jazz/
        ├── pop/
        └── rock/
