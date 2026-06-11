import numpy as np

# DATASET AND
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 0, 0, 1])

# PARAMETER
w1 = 0.0
w2 = 0.0
b = 0.0

alpha = 0.5  # learning rate
epoch = 0
max_epoch = 100

# HEADER TABEL
print("=" * 100)
print(f"{'Epoch':<6} {'x1':<3} {'x2':<3} {'t':<3} {'Net':<6} "
      f"{'y':<3} {'e':<3} {'Δw1':<6} {'Δw2':<6} {'Δb':<6} "
      f"{'w1':<6} {'w2':<6} {'b':<6} {'Status'}")
print("=" * 100)

training_selesai = False

# TRAINING
while epoch < max_epoch:
    epoch += 1
    all_correct = True

    for i in range(len(X)):
        x1, x2 = X[i]
        target = y[i]

        # Hitung net
        net = (x1 * w1) + (x2 * w2) + b
        net = round(net, 2)

        # Fungsi aktivasi
        output = 1 if net >= 0 else 0

        # Error
        error = target - output

        # Update bobot
        dw1 = round(alpha * error * x1, 2)
        dw2 = round(alpha * error * x2, 2)
        db = round(alpha * error, 2)

        w1 += dw1
        w2 += dw2
        b += db

        w1 = round(w1, 2)
        w2 = round(w2, 2)
        b = round(b, 2)

        # Status
        status = "✓ Benar" if error == 0 else "✗ Salah"

        print(f"{epoch:<6} {x1:<3} {x2:<3} {target:<3} "
              f"{net:<6.2f} {output:<3} {error:<3} "
              f"{dw1:<6.2f} {dw2:<6.2f} {db:<6.2f} "
              f"{w1:<6.2f} {w2:<6.2f} {b:<6.2f} {status}")

        if error != 0:
            all_correct = False

    # Jika semua data sudah benar
    if all_correct:
        training_selesai = True
        break

# HASIL AKHIR
print("\n" + "=" * 40)

if training_selesai:
    print("✅ TRAINING SELESAI")
    print(f"Berhenti di epoch ke-{epoch}")
else:
    print("⚠ TRAINING BERHENTI")
    print(f"Mencapai batas maksimum epoch ({max_epoch})")

print(f"Final bobot: w1={w1:.2f}, w2={w2:.2f}, b={b:.2f}")
print("=" * 40)