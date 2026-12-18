import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

X, digit = load_digits(return_X_y=True)
X = X / 16

Xs, Xr, ds, dr = train_test_split(
    X, digit, test_size=0.4, stratify=digit, random_state=42)
Xa, Xt, da, dt = train_test_split(
    Xr, dr, test_size=0.5, stratify=dr, random_state=42)

ya, yt = da % 2, dt % 2

print('Размеры (source/adapt/test):', len(Xs), len(Xa), len(Xt))

custom = pd.DataFrame(Xa, columns=[f'p{i}' for i in range(64)])
custom['parity'] = ya
custom.to_csv('custom_parity.csv', index=False)
print('Сохранено: custom_parity.csv (столбцов:', custom.shape[1], ')')

base = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                     random_state=42, early_stopping=True)
base.fit(Xs, ds)

W = base.coefs_[0].copy()
b = base.intercepts_[0].copy()
print('Форма слоя: W', W.shape, 'b', b.shape)

def features(data):
    """Замороженные признаки: ReLU(data @ W + b)."""
    return np.maximum(0, data @ W + b)


print('Новые признаки (adapt):', features(Xa).shape)
np.savez('frozen_weights.npz', W=W, b=b)
print('Сохранено: frozen_weights.npz')

baseline = LogisticRegression(max_iter=1000, random_state=42)
head = LogisticRegression(max_iter=1000, random_state=42)

baseline.fit(Xa, ya)
head.fit(features(Xa), ya)

acc_baseline = accuracy_score(yt, baseline.predict(Xt))
acc_transfer = accuracy_score(yt, head.predict(features(Xt)))

print('Без переноса (baseline):', round(acc_baseline, 3))
print('С переносом (transfer): ', round(acc_transfer, 3))

joblib.dump(head, 'parity_head.joblib')
loaded = np.load('frozen_weights.npz')
assert np.array_equal(W, loaded['W']), 'Веса не совпали!'
print('Веса сохранены и проверены (assert прошёл)')

Xa100, ya100 = Xa[:100], ya[:100]

uniq, counts = np.unique(ya100, return_counts=True)
print('Классы в ya[:100]:', dict(zip(uniq.tolist(), counts.tolist())))

baseline100 = LogisticRegression(max_iter=1000, random_state=42)
head100 = LogisticRegression(max_iter=1000, random_state=42)

baseline100.fit(Xa100, ya100)
head100.fit(features(Xa100), ya100)

acc_b100 = accuracy_score(yt, baseline100.predict(Xt))
acc_h100 = accuracy_score(yt, head100.predict(features(Xt)))

print('Без переноса (100 строк):', round(acc_b100, 3))
print('С переносом  (100 строк):', round(acc_h100, 3))
print('Для сравнения — полные данные:',
      round(acc_baseline, 3), 'vs', round(acc_transfer, 3))

mlp_zero = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                         random_state=42, early_stopping=True)
mlp_zero.fit(Xa, ya)
acc_zero = accuracy_score(yt, mlp_zero.predict(Xt))
print('MLP с нуля:', round(acc_zero, 3))
print('Итоговое сравнение (на одном test):')
print(f'  baseline (логрег на пикселях): {acc_baseline:.3f}')
print(f'  transfer (логрег на признаках): {acc_transfer:.3f}')
print(f'  MLP с нуля:                     {acc_zero:.3f}')

data = np.load('frozen_weights.npz')
W2, b2 = data['W'], data['b']
head2 = joblib.load('parity_head.joblib')

assert np.array_equal(W, W2), 'W не совпал!'
assert np.array_equal(b, b2), 'b не совпал!'

feats_xt3 = np.maximum(0, Xt[:3] @ W2 + b2)
pred_new = head2.predict(feats_xt3)
pred_old = head.predict(features(Xt[:3]))

print('Предсказания (новая загрузка):', pred_new.tolist())
print('Предсказания (прежний head): ', pred_old.tolist())
assert np.array_equal(pred_new, pred_old), 'Предсказания не совпали!'
print('Все три предсказания совпали, assert прошёл')

pred_b = baseline.predict(Xt)
pred_h = head.predict(features(Xt))

diff_idx = np.flatnonzero(pred_b != pred_h)
print('Примеров, где baseline и transfer расходятся:', len(diff_idx))

if len(diff_idx):
    k = diff_idx[0]
    print('Первый расходящийся пример: индекс', k)
    print('  истинная чётность:', int(yt[k]))
    print('  baseline ->', int(pred_b[k]))
    print('  transfer ->', int(pred_h[k]))
    print('  цифра-источник (для справки):', int(dt[k]))