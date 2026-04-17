# STEP 1: import libraries
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# STEP 2: load dataset (.npy file)
X_val = np.load("X_val.npy")
print("Data shape:", X_val.shape)

# STEP 3: load model (.keras file)
model = load_model("fall_detection_model.keras")
print("Model loaded successfully")

# =========================
# ERROR FUNCTION
# =========================

def reconstruction_error(x):
    reconstructed = model.predict(x[np.newaxis, ...], verbose=0)
    return np.mean((x - reconstructed[0])**2)


#NORMAL ERRORS

normal_errors = [reconstruction_error(x) for x in X_val]

print("Normal errors calculated")




#generating fall data

def generate_fall_window(window_size=50, features=X_val.shape[2]):
    normal = np.random.normal(0, 0.5, (15, features))
    free_fall = np.random.normal(0, 0.1, (10, features))
    impact = np.random.normal(3, 1, (5, features))
    still = np.random.normal(0, 0.2, (20, features))
    return np.vstack([normal, free_fall, impact, still])

fall_data = np.array([generate_fall_window() for _ in range(200)])



#Fall Errors

fall_errors = [reconstruction_error(x) for x in fall_data]

print("Fall errors calculated")


#plotting graph

plt.hist(normal_errors, bins=50, alpha=0.5, label="Normal")
plt.hist(fall_errors, bins=50, alpha=0.5, label="Fall")
plt.legend()
plt.title("Error Distribution")
plt.show()


#THRESHOLD

threshold = 0.7799
print("Threshold:", threshold)

#EVALUATION CODE

TP = sum(e > threshold for e in fall_errors)
FN = sum(e <= threshold for e in fall_errors)

FP = sum(e > threshold for e in normal_errors)
TN = sum(e <= threshold for e in normal_errors)

accuracy = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP)
recall = TP / (TP + FN)

print("\n--- Evaluation ---")
print("TP:", TP, "FP:", FP, "TN:", TN, "FN:", FN)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)