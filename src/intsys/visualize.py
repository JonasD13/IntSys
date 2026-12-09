
import os
import csv
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# Einstellungen
# --------------------------------------------------

DATA_FOLDER = os.path.join(os.path.dirname(__file__), "data/zylinder_small")

MEDIAN_WINDOW = 5          # Glättung einzelner Ausreißer
AGREEMENT_PERCENT = 0.70   # Mindestens 70 % müssen übereinstimmen
ABS_TOLERANCE_CM = 0.5     # Mindesttoleranz zwischen den Scans
REL_TOLERANCE = 0.05       # Alternativ 5 % der mittleren Entfernung


# --------------------------------------------------
# CSV laden
# --------------------------------------------------

def load_csv(filepath):
    distances = []

    with open(filepath, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            try:
                distance = float(row["distance_cm"])

                if np.isfinite(distance) and distance > 0:
                    distances.append(distance)

            except (ValueError, KeyError):
                continue

    return np.array(distances)


# --------------------------------------------------
# Noise reduzieren: Medianfilter
# --------------------------------------------------

def median_filter(data, window=5):
    if len(data) < window:
        return data.copy()

    if window % 2 == 0:
        window += 1

    padding = window // 2
    padded = np.pad(data, padding, mode="edge")

    filtered = []

    for i in range(len(data)):
        section = padded[i:i + window]
        filtered.append(np.median(section))

    return np.array(filtered)


# --------------------------------------------------
# Scans laden
# --------------------------------------------------

files = [
    f for f in os.listdir(DATA_FOLDER)
    if f.lower().endswith(".csv")
]

forward_file = next(
    (f for f in files if "forward" in f.lower()), None
)

backward_file = next(
    (f for f in files if "backward" in f.lower()), None
)

if not forward_file or not backward_file:
    raise FileNotFoundError(
        "Benötigt zwei CSV-Dateien mit 'forward' "
        "und 'backward' im Dateinamen."
    )

forward = load_csv(os.path.join(DATA_FOLDER, forward_file))
backward = load_csv(os.path.join(DATA_FOLDER, backward_file))

if len(forward) < 3 or len(backward) < 3:
    raise ValueError("Zu wenige gültige Messwerte in den CSV-Dateien.")


# --------------------------------------------------
# Scans aufeinander abstimmen
# --------------------------------------------------

# Rückwärtsscan umdrehen
backward = backward[::-1]

# Falls unterschiedlich viele Messpunkte vorhanden sind:
# Rückwärtsscan auf die Länge des Vorwärtsscans interpolieren.
if len(forward) != len(backward):
    old_positions = np.linspace(0, 1, len(backward))
    new_positions = np.linspace(0, 1, len(forward))

    backward = np.interp(
        new_positions,
        old_positions,
        backward
    )

# Beide Scans einzeln glätten
forward_filtered = median_filter(forward, MEDIAN_WINDOW)
backward_filtered = median_filter(backward, MEDIAN_WINDOW)


# --------------------------------------------------
# Vergleich und Mittelwertbildung
# --------------------------------------------------

differences = np.abs(forward_filtered - backward_filtered)

reference_distance = np.median(
    np.concatenate((forward_filtered, backward_filtered))
)

tolerance = max(
    ABS_TOLERANCE_CM,
    reference_distance * REL_TOLERANCE
)

agreement = differences <= tolerance
agreement_ratio = np.mean(agreement)

print("\n--- Scan-Vergleich ---")
print(f"Messpunkte: {len(forward)}")
print(f"Mittlere Abweichung: {np.mean(differences):.2f} cm")
print(f"Maximale Abweichung: {np.max(differences):.2f} cm")
print(f"Übereinstimmung: {agreement_ratio * 100:.1f} %")

# Gemeinsames Profil nur dort bilden, wo beide Scans
# ausreichend gut übereinstimmen.
combined = np.full(len(forward), np.nan)

if agreement_ratio >= AGREEMENT_PERCENT:
    combined[agreement] = (
        forward_filtered[agreement]
        + backward_filtered[agreement]
    ) / 2

    print("Scans ausreichend ähnlich: Mittelwert wird verwendet.")

else:
    print("WARNUNG: Scans weichen deutlich voneinander ab.")
    print("Nur übereinstimmende Messpunkte werden gemittelt.")

    combined[agreement] = (
        forward_filtered[agreement]
        + backward_filtered[agreement]
    ) / 2

valid_count = np.sum(~np.isnan(combined))
print(f"Verwendbare gemeinsame Messpunkte: {valid_count}/{len(combined)}")


# --------------------------------------------------
# Winkel berechnen
# --------------------------------------------------

# Gleichmäßig verteilte Messpunkte über 360 Grad.
angles = np.linspace(
    0,
    2 * np.pi,
    len(forward),
    endpoint=False
)


# --------------------------------------------------
# Visualisierung
# --------------------------------------------------

fig = plt.figure(figsize=(14, 7))

# 1. Kartesischer Plot
ax1 = fig.add_subplot(1, 2, 1)

ax1.plot(
    np.arange(len(forward)),
    forward,
    alpha=0.25,
    label="Forward original"
)

ax1.plot(
    np.arange(len(backward)),
    backward,
    alpha=0.25,
    label="Backward original"
)

ax1.plot(
    np.arange(len(forward)),
    forward_filtered,
    label="Forward gefiltert"
)

ax1.plot(
    np.arange(len(backward)),
    backward_filtered,
    label="Backward gefiltert"
)

ax1.plot(
    np.arange(len(combined)),
    combined,
    linewidth=2.5,
    label="Gemeinsames Profil"
)

ax1.set_title("Vergleich der Scans")
ax1.set_xlabel("Messpunkt")
ax1.set_ylabel("Entfernung (cm)")
ax1.grid(True)
ax1.legend()


# 2. Polarplot
ax2 = fig.add_subplot(1, 2, 2, projection="polar")

ax2.plot(
    angles,
    forward_filtered,
    alpha=0.6,
    label="Forward"
)

ax2.plot(
    angles,
    backward_filtered,
    alpha=0.6,
    label="Backward"
)

ax2.plot(
    angles,
    combined,
    linewidth=2.5,
    label="Gemeinsames Profil"
)

ax2.set_title("Objektprofil (Polarplot)")
ax2.set_theta_zero_location("N")
ax2.set_theta_direction(-1)
ax2.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))


plt.tight_layout()
plt.show()
