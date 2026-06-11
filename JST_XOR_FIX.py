import math

# DATASET XOR
data = [
    ([0, 0], 0),
    ([0, 1], 1),
    ([1, 0], 1),
    ([1, 1], 0)
]

# INISIALISASI AWAL

# Learning Rate
alpha = 0.1

# Bobot Input -> Hidden
w11 = 0.3
w12 = 0.3
w21 = 0.3
w22 = 0.3

# Bias Hidden
b1 = 0.1
b2 = -0.1

# Bobot Hidden -> Output
v1 = 3
v2 = 5

# Bias Output
b3 = 0.2

# Maksimum Epoch
max_epoch = 10000

# Target Error (Konvergen)
target_error = 0.01


# FUNGSI AKTIVASI SIGMOID
def sigmoid(x):
    return 1 / (1 + math.exp(-x))


# TURUNAN SIGMOID
def sigmoid_derivative(y):
    return y * (1 - y)


# TRAINING JST XOR
converged = False

for epoch in range(max_epoch):

    total_error = 0

    for input_data, target in data:

        x1 = input_data[0]
        x2 = input_data[1]

        # FORWARD PROPAGATION

        # Hitung net hidden
        net_h1 = (x1 * w11) + (x2 * w21) + b1
        net_h2 = (x1 * w12) + (x2 * w22) + b2

        # Aktivasi hidden
        h1 = sigmoid(net_h1)
        h2 = sigmoid(net_h2)

        # Hitung net output
        net_y = (h1 * v1) + (h2 * v2) + b3

        # Aktivasi output
        y = sigmoid(net_y)

        # HITUNG ERROR
        error = target - y
        total_error += error ** 2

        # BACKPROPAGATION

        # Delta Output
        delta_y = error * sigmoid_derivative(y)

        # Delta Hidden
        delta_h1 = sigmoid_derivative(h1) * (delta_y * v1)
        delta_h2 = sigmoid_derivative(h2) * (delta_y * v2)

        # UPDATE BOBOT HIDDEN -> OUTPUT
        v1 = v1 + (alpha * delta_y * h1)
        v2 = v2 + (alpha * delta_y * h2)

        # Update bias output
        b3 = b3 + (alpha * delta_y)

        # UPDATE BOBOT INPUT -> HIDDEN
        w11 = w11 + (alpha * delta_h1 * x1)
        w21 = w21 + (alpha * delta_h1 * x2)

        w12 = w12 + (alpha * delta_h2 * x1)
        w22 = w22 + (alpha * delta_h2 * x2)

        # Update bias hidden
        b1 = b1 + (alpha * delta_h1)
        b2 = b2 + (alpha * delta_h2)

    # HITUNG MSE
    mse = total_error / len(data)

    # Tampilkan progress tiap 1000 epoch
    if epoch % 1000 == 0:
        print(f"Epoch {epoch} | MSE = {mse:.6f}")

    # CEK KONVERGENSI
    if mse <= target_error:
        converged = True

        print("\n===================================")
        print(f"JST KONVERGEN PADA EPOCH : {epoch}")
        print(f"MSE AKHIR                : {mse:.6f}")
        print("===================================\n")

        break

# PENGUJIAN HASIL
print("=== HASIL PENGUJIAN XOR ===")

benar = 0

for input_data, target in data:

    x1 = input_data[0]
    x2 = input_data[1]

    # Forward propagation
    net_h1 = (x1 * w11) + (x2 * w21) + b1
    net_h2 = (x1 * w12) + (x2 * w22) + b2

    h1 = sigmoid(net_h1)
    h2 = sigmoid(net_h2)

    net_y = (h1 * v1) + (h2 * v2) + b3
    y = sigmoid(net_y)

    # Threshold output
    prediksi = 1 if y >= 0.5 else 0

    # Hitung akurasi
    if prediksi == target:
        benar += 1

    print(f"Input    : ({x1}, {x2})")
    print(f"Target   : {target}")
    print(f"Output   : {y:.4f}")
    print(f"Prediksi : {prediksi}")
    print("-" * 30)

# HITUNG AKURASI
akurasi = (benar / len(data)) * 100

print(f"\nAKURASI = {akurasi:.2f}%")

# JIKA TIDAK KONVERGEN
if not converged:
    print("\n===================================")
    print("JST TIDAK KONVERGEN")
    print(f"Training dihentikan pada epoch {max_epoch}")
    print("===================================")

# TAMPILKAN BOBOT AKHIR
print("\nBOBOT & BIAS AKHIR")
print(f"w11 = {w11:.4f}")
print(f"w12 = {w12:.4f}")
print(f"w21 = {w21:.4f}")
print(f"w22 = {w22:.4f}")
print(f"b1  = {b1:.4f}")
print(f"b2  = {b2:.4f}")
print(f"v1  = {v1:.4f}")
print(f"v2  = {v2:.4f}")
print(f"b3  = {b3:.4f}")