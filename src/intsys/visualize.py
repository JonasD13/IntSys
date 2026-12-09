
import os
import csv
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# Einstellungen
# --------------------------------------------------

DATA_FOLDER = os.path.join(os.path.dirname(__file__), "data/zylinder_small")

MEDIAN_WINDOW = 5
AGREEMENT_PERCENT = 0.70
ABS_TOLERANCE_CM = 0.5
REL_TOLERANCE = 0.05


# --------------------------------------------------
# CSV laden
# --------------------------------------------------

def load_csv(filepath):
    distances = []

    with open(filepath, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            try:
                value = float(row["distance_cm"])

                if np.isfinite(value) and value > 0:
                    distances.append(value)
                else:
                    distances.append(np.nan)

            except (ValueError, TypeError, KeyError):
                distances.append(np.nan)

    return np.array(distances, dtype=float)


# --------------------------------------------------
# Noise reduzieren: NaN-fähiger Medianfilter
# --------------------------------------------------

def median_filter(data, window=5):
    if len(data) < window:
        return data.copy()

    if window % 2 == 0:
        window += 1

    padding = window // 2

    # wrap: Der Scan ist zyklisch (360 Grad).
    padded = np.pad(data, padding, mode="wrap")

    filtered = []

    for i in range(len(data)):
        section = padded[i:i + window]
        valid = section[np.isfinite(section)]

        if len(valid) > 0:
            filtered.append(np.median(valid))
        else:
            filtered.append(np.nan)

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
    raise ValueError("Zu wenige Messpunkte vorhanden.")

if len(forward) != len(backward):
    raise ValueError(
        "Die Scans haben unterschiedlich viele CSV-Zeilen. "
        "Eine zuverlässige Zuordnung ist so nicht möglich."
    )


# --------------------------------------------------
# Scans aufeinander abstimmen
# --------------------------------------------------

backward = backward[::-1]

forward_filtered = median_filter(forward, MEDIAN_WINDOW)
backward_filtered = median_filter(backward, MEDIAN_WINDOW)


# --------------------------------------------------
# Vergleich und Mittelwertbildung
# --------------------------------------------------

valid = (
    np.isfinite(forward_filtered)
    & np.isfinite(backward_filtered)
)

differences = np.abs(
    forward_filtered[valid] - backward_filtered[valid]
)

if np.sum(valid) == 0:
    raise ValueError(
        "Keine gemeinsamen gültigen Messpunkte vorhanden."
    )

reference_distance = np.median(
    np.concatenate((
        forward_filtered[np.isfinite(forward_filtered)],
        backward_filtered[np.isfinite(backward_filtered)]
    ))
)

tolerance = max(
    ABS_TOLERANCE_CM,
    reference_distance * REL_TOLERANCE
)

agreement = np.zeros(len(forward), dtype=bool)
agreement[valid] = differences <= tolerance

agreement_ratio = np.mean(agreement[valid])

combined = np.full(len(forward), np.nan)

combined[agreement] = (
    forward_filtered[agreement]
    + backward_filtered[agreement]
) / 2


# --------------------------------------------------
# Statistiken
# --------------------------------------------------

print("\n--- Scan-Vergleich ---")

print(f"Messpunkte insgesamt: {len(forward)}")
print(f"Gültige Messpunkte Forward: {np.sum(np.isfinite(forward))}")
print(f"Gültige Messpunkte Backward: {np.sum(np.isfinite(backward))}")
print(f"Gemeinsam gültige Punkte: {np.sum(valid)}")
print(f"Mittlere Abweichung: {np.mean(differences):.2f} cm")
print(f"Maximale Abweichung: {np.max(differences):.2f} cm")
print(f"Übereinstimmung: {agreement_ratio * 100:.1f} %")

if agreement_ratio >= AGREEMENT_PERCENT:
    print("Scans ausreichend ähnlich.")
    print("Gemeinsames Profil durch Mittelwertbildung erstellt.")
else:
    print("WARNUNG: Scans weichen deutlich voneinander ab.")
    print("Nur übereinstimmende Messpunkte werden gemittelt.")

print(
    f"Verwendbare gemeinsame Messpunkte: "
    f"{np.sum(np.isfinite(combined))}/{len(combined)}"
)


# --------------------------------------------------
# Winkel berechnen
# --------------------------------------------------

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

# Kartesischer Plot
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


# Polarplot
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
