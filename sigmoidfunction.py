import numpy as np

# Sigmoid function

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# Logistic Regression Training (Gradient Descent)

def train_logistic_regression(X, y, lr=0.1, epochs=1000):
    m, n = X.shape
    # Initialize weights and bias
    w = np.zeros(n)
    b = 0
    
    for _ in range(epochs):
        # Linear combination
        z = np.dot(X, w) + b
        # Apply sigmoid
        preds = sigmoid(z)
        
        # Compute gradients
        dw = (1/m) * np.dot(X.T, (preds - y))
        db = (1/m) * np.sum(preds - y)
        
        # Update weights
        w -= lr * dw
        b -= lr * db
    
    return w, b


# Prediction function

def predict(X, w, b):
    probs = sigmoid(np.dot(X, w) + b)
    return (probs >= 0.5).astype(int), probs


# Create Sample Dataset
# Features:
# [time_on_site (minutes), pages_viewed, added_to_cart (0/1), discount_offer (0/1)]
# Target: purchase (1=yes, 0=no)

X = np.array([
    [1.0,  2, 0, 0],  # Short visit, no cart → likely no
    [5.0,  5, 1, 0],  # Longer visit, added to cart → likely yes
    [10.0, 8, 1, 1],  # Very engaged, discount → yes
    [0.5,  1, 0, 0],  # Very short, no interest → no
    [3.0,  3, 1, 0],  # Added to cart but moderate time → maybe yes
    [7.0,  6, 0, 1],  # Discount helped, long visit → likely yes
    [2.0,  2, 0, 0],  # Short, no cart → no
    [6.0,  4, 1, 0],  # Cart added, decent time → yes
])

y = np.array([0, 1, 1, 0, 1, 1, 0, 1])  # Labels


# Train Model

w, b = train_logistic_regression(X, y, lr=0.1, epochs=2000)

print("Learned weights:", w)
print("Learned bias:", b)


# Test on new customers

new_customers = np.array([
    [1.0, 1, 0, 0],  # low engagement
    [4.0, 5, 1, 0],  # added to cart
    [8.0, 7, 1, 1],  # highly engaged + discount
])

pred_classes, pred_probs = predict(new_customers, w, b)

for i, (features, prob, pred) in enumerate(zip(new_customers, pred_probs, pred_classes), start=1):
    print(f"Customer {i}: features={features}, probability={prob:.3f}, purchase={pred}")