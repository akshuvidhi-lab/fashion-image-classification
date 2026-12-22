from sklearn.datasets import fetch_openml
from sklearn.neural_network import MLPClassifier
import joblib

print("Data load ho raha hai...")
X, y = fetch_openml('Fashion-MNIST', version=1, return_X_y=True, as_frame=False)
X = X / 255.0

# Sirf 10000 photo se train karenge taaki jaldi ho jaye
X_train, y_train = X[:10000], y[:10000]

print("Model train ho raha hai...")
model = MLPClassifier(hidden_layer_sizes=(128,), max_iter=20)
model.fit(X_train, y_train)

joblib.dump(model, 'fashion_model.pkl')
print("Model train ho gaya aur save ho gaya!")