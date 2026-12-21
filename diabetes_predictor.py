
# ==========================================
# DIABETES PROGRESSION PREDICTOR
# Regresi Linear Sederhana
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error


# 1. MENGAMBIL DATASET
data = load_diabetes(as_frame=True, scaled=False)

df = data.frame


# 2. MEMILIH VARIABEL
X = df[["bmi"]]
y = df["target"]


# 3. MEMBAGI DATA TRAINING DAN TESTING
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 4. MEMBUAT MODEL REGRESI LINEAR
model = LinearRegression()

model.fit(X_train, y_train)


# 5. MENGUJI MODEL
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)


# 6. MENAMPILKAN INFORMASI MODEL
print("=" * 45)
print("   DIABETES PROGRESSION PREDICTOR")
print("=" * 45)

print("\nModel berhasil dibuat!")

print("Konstanta (a):", model.intercept_)
print("Koefisien (b):", model.coef_[0])

print("\nPersamaan regresi:")
print(f"Y = {model.intercept_:.2f} + ({model.coef_[0]:.2f} x BMI)")


# 7. INPUT BMI DARI PENGGUNA
print("\n" + "=" * 45)

bmi = float(input("Masukkan nilai BMI pasien: "))

# Validasi rentang BMI berdasarkan dataset
bmi_min = df["bmi"].min()
bmi_max = df["bmi"].max()

if bmi < bmi_min or bmi > bmi_max:
    print("BMI berada di luar rentang dataset.")
else:
    input_data = pd.DataFrame({"bmi": [bmi]})

    hasil = model.predict(input_data)[0]

    print("\n========== HASIL PREDIKSI ==========")
    print(f"BMI pasien       : {bmi:.2f}")
    print(f"Prediksi target  : {hasil:.2f}")


# 8. EVALUASI MODEL
print("\n========== EVALUASI MODEL ==========")

print(f"R2 Score         : {r2:.4f}")
print(f"Mean Absolute Error: {mae:.2f}")


# 9. MEMBUAT GRAFIK REGRESI
plt.figure(figsize=(8, 5))

plt.scatter(
    X_test["bmi"],
    y_test,
    label="Data Aktual"
)

urut = X_test.sort_values("bmi")

plt.plot(
    urut["bmi"],
    model.predict(urut),
    color="red",
    label="Garis Regresi"
)

plt.xlabel("BMI")
plt.ylabel("Diabetes Progression Score")
plt.title("Regresi Linear BMI terhadap Diabetes Progression")
plt.legend()
plt.grid()

plt.show()
