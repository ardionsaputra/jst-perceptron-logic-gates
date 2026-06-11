import numpy as np

# DATASET OR
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 1])


# PARAMETER

w1 = 0.0
w2 = 0.0
b  = 0.0

alpha = 0.5    # learning rate
theta = 0.0     # threshold

max_epoch = 100

# HEADER TABEL

print("=" * 95)
print(f"{'Epoch':<6} {'x1':<3} {'x2':<3} {'t':<3} {'Net':<6} {'y':<3} {'e':<3} "
      f"{'Δw1':<6} {'Δw2':<6} {'Δb':<6} {'w1':<6} {'w2':<6} {'b':<6} {'Status'}")
print("=" * 95)

# TRAINING

epoch = 0

while epoch < max_epoch:
    epoch += 1
    all_correct = True

    for i in range(len(X)):
        x1, x2 = X[i]
        target = y[i]

        # FORWARD
      
        net = (x1 * w1) + (x2 * w2) + b

        output = 1 if net >= theta else 0

        # ERROR

        error = target - output

        # UPDATE

        dw1 = alpha * error * x1
        dw2 = alpha * error * x2
        db  = alpha * error

        w1 += dw1
        w2 += dw2
        b  += db

        status = "✓ Benar" if error == 0 else "✗ Salah"

        if error != 0:
            all_correct = False

        # PRINT

        print(f"{epoch:<6} {x1:<3} {x2:<3} {target:<3} "
              f"{net:<6.2f} {output:<3} {error:<3} "
              f"{dw1:<6.2f} {dw2:<6.2f} {db:<6.2f} "
              f"{w1:<6.2f} {w2:<6.2f} {b:<6.2f} {status}")

    # STOP

    if all_correct:
        print("\n" + "=" * 40)
        print("✅ TRAINING SELESAI (OR)")
        print(f"Berhenti di epoch ke-{epoch}")
        print(f"Final bobot: w1={w1:.2f}, w2={w2:.2f}, b={b:.2f}")
        print("=" * 40)
        break

if not all_correct:
    print("\n❌ Tidak konvergen")