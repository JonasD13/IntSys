
import os
import csv
import numpy as np
import matplotlib.pyplot as plt


# ==================================================
# EINSTELLUNGEN
# ==================================================

DATA_FOLDER = os.path.join(os.path.dirname(__file__), "data/quader")

# Ausreißererkennung (Hampel-Filter)
OUTLIER_WINDOW = 5
OUTLIER_SIGMA = 3.5
MIN_OUTLIER_THRESHOLD_CM = 0.75

# Fehlende Werte
MAX_INTERPOLATION_GAP = 3

# Glättung
MOVING_AVERAGE_WINDOW = 5

# Vergleich der Scans
ABS_TOLERANCE_CM = 0.5
REL_TOLERANCE = 0.05


# ==================================================
# CSV LADEN
# ==================================================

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


# ==================================================
# AUSREISSER ERKENNEN: HAMPEL-FILTER
# ==================================================

def remove_outliers(data, window=5):
    result = data.copy()
    radius = window // 2

    for i in range(len(data)):
        if not np.isfinite(data[i]):
            continue

        indices = [
            (i + offset) % len(data)
            for offset in range(-radius, radius + 1)
        ]

        local_values = data[indices]
        local_values = local_values[np.isfinite(local_values)]

        if len(local_values) < 3:
            continue

        median = np.median(local_values)

        mad = np.median(np.abs(local_values - median))

        # MAD in eine robuste Standardabweichung umrechnen
        robust_sigma = 1.4826 * mad

        threshold = max(
            MIN_OUTLIER_THRESHOLD_CM,
            OUTLIER_SIGMA * robust_sigma
        )

        if abs(data[i] - median) > threshold:
            result[i] = np.nan

    return result


# ==================================================
# KLEINE LÜCKEN INTERPOLIEREN
# ==================================================

def interpolate_short_gaps(data, max_gap=3):
    result = data.copy()
    n = len(data)

    valid_indices = np.where(np.isfinite(data))[0]

    if len(valid_indices) < 2:
        return result

    for i in range(n):
        if np.isfinite(data[i]):
            continue

        # Nächsten gültigen Wert links finden
        left_distance = 1

        while left_distance < n:
            left_index = (i - left_distance) % n

            if np.isfinite(data[left_index]):
                break

            left_distance += 1

        # Nächsten gültigen Wert rechts finden
        right_distance = 1

        while right_distance < n:
            right_index = (i + right_distance) % n

            if np.isfinite(data[right_index]):
                break

            right_distance += 1

        gap_length = left_distance + right_distance - 1

        if gap_length <= max_gap:
            left_value = data[left_index]
            right_value = data[right_index]

            result[i] = (
                left_value
                + (right_value - left_value)
                * left_distance
                / (left_distance + right_distance)
            )

    return result


# ==================================================
# MOVING AVERAGE
# ==================================================

def moving_average(data, window=5):
    result = np.full(len(data), np.nan)

    radius = window // 2

    for i in range(len(data)):
        indices = [
            (i + offset) % len(data)
            for offset in range(-radius, radius + 1)
        ]

        values = data[indices]
        values = values[np.isfinite(values)]

        if len(values) > 0:
            result[i] = np.mean(values)

    return result


# ==================================================
# GESAMTE DATENBEREINIGUNG
# ==================================================

def clean_data(data):
    original = data.copy()

    # 1. Starke Ausreißer entfernen
    cleaned = remove_outliers(
        data,
        OUTLIER_WINDOW
    )

    # 2. Kleine Lücken schließen
    cleaned = interpolate_short_gaps(
        cleaned,
        MAX_INTERPOLATION_GAP
    )

    # 3. Kleine Schwankungen glätten
    cleaned = moving_average(
        cleaned,
        MOVING_AVERAGE_WINDOW
    )

    return original, cleaned


# ==================================================
# DATEIEN LADEN
# ==================================================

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
        "Forward- und Backward-CSV nicht gefunden."
    )

forward = load_csv(
    os.path.join(DATA_FOLDER, forward_file)
)

backward = load_csv(
    os.path.join(DATA_FOLDER, backward_file)
)

if len(forward) < 3 or len(backward) < 3:
    raise ValueError("Zu wenige Messpunkte vorhanden.")

if len(forward) != len(backward):
    raise ValueError(
        "Forward und Backward haben unterschiedliche "
        "Anzahlen an CSV-Zeilen."
    )


# ==================================================
# SCANS AUSRICHTEN
# ==================================================

# Rückwärtsscan umdrehen
backward = backward[::-1]


# ==================================================
# DATENBEREINIGUNG
# ==================================================

forward_original, forward_clean = clean_data(forward)
backward_original, backward_clean = clean_data(backward)


# ==================================================
# FORWARD UND BACKWARD VERGLEICHEN
# ==================================================

valid = (
    np.isfinite(forward_clean)
    & np.isfinite(backward_clean)
)

if not np.any(valid):
    raise ValueError(
        "Keine gemeinsamen gültigen Messpunkte vorhanden."
    )

differences = np.abs(
    forward_clean[valid] - backward_clean[valid]
)

reference_distance = np.median(
    np.concatenate((
        forward_clean[np.isfinite(forward_clean)],
        backward_clean[np.isfinite(backward_clean)]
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
    forward_clean[agreement]
    + backward_clean[agreement]
) / 2


# ==================================================
# MITTLEREN ABSTAND HERAUSRECHNEN
# ==================================================

valid_combined = np.isfinite(combined)

mean_distance = np.mean(combined[valid_combined])

# Abweichung vom mittleren Abstand
centered = combined - mean_distance


# ==================================================
# STATISTIKEN
# ==================================================

print("\n========== DATENQUALITÄT ==========")

print(f"Messpunkte insgesamt: {len(forward)}")

print(
    f"Forward gültig vorher: "
    f"{np.sum(np.isfinite(forward_original))}"
)

print(
    f"Forward gültig nachher: "
    f"{np.sum(np.isfinite(forward_clean))}"
)

print(
    f"Backward gültig vorher: "
    f"{np.sum(np.isfinite(backward_original))}"
)

print(
    f"Backward gültig nachher: "
    f"{np.sum(np.isfinite(backward_clean))}"
)

print(
    f"Gemeinsam gültige Punkte: "
    f"{np.sum(valid)}"
)

print(
    f"Mittlere Scan-Abweichung: "
    f"{np.mean(differences):.2f} cm"
)

print(
    f"Maximale Scan-Abweichung: "
    f"{np.max(differences):.2f} cm"
)

print(
    f"Übereinstimmung: "
    f"{agreement_ratio * 100:.1f} %"
)

print("\n========== ABSTAND ==========")

print(f"Mittlerer Abstand: {mean_distance:.2f} cm")
print(f"Minimale Abweichung: {np.nanmin(centered):.2f} cm")
print(f"Maximale Abweichung: {np.nanmax(centered):.2f} cm")

print(
    f"Verwendbare gemeinsame Punkte: "
    f"{np.sum(valid_combined)}/{len(combined)}"
)


# ==================================================
# WINKEL
# ==================================================

angles = np.linspace(
    0,
    2 * np.pi,
    len(forward),
    endpoint=False
)


# ==================================================
# VISUALISIERUNG
# ==================================================

fig = plt.figure(figsize=(18, 6))


# --------------------------------------------------
# 1. Rohdaten und bereinigte Daten
# --------------------------------------------------

ax1 = fig.add_subplot(1, 3, 1)

x = np.arange(len(forward))

ax1.plot(
    x,
    forward_original,
    alpha=0.25,
    label="Forward roh"
)

ax1.plot(
    x,
    backward,
    alpha=0.25,
    label="Backward roh"
)

ax1.plot(
    x,
    forward_clean,
    label="Forward bereinigt"
)

ax1.plot(
    x,
    backward_clean,
    label="Backward bereinigt"
)

ax1.set_title("Datenbereinigung")
ax1.set_xlabel("Messpunkt")
ax1.set_ylabel("Abstand (cm)")
ax1.grid(True)
ax1.legend()


# --------------------------------------------------
# 2. Zentriertes Profil
# --------------------------------------------------

ax2 = fig.add_subplot(1, 3, 2)

ax2.plot(
    x,
    centered,
    linewidth=2,
    label="Abstand - Mittelwert"
)

ax2.axhline(
    0,
    linestyle="--",
    alpha=0.7,
    label="Mittlerer Abstand"
)

ax2.set_title("Relative Kontur")
ax2.set_xlabel("Messpunkt")
ax2.set_ylabel("Abweichung (cm)")
ax2.grid(True)
ax2.legend()


# --------------------------------------------------
# 3. Polarplot
# --------------------------------------------------

ax3 = fig.add_subplot(1, 3, 3, projection="polar")

# Negative Radien sind im Polarplot problematisch.
# Deshalb verschieben wir die relativen Werte
# rein zur Darstellung in einen positiven Bereich.

display_offset = abs(np.nanmin(centered)) + 1

polar_radius = centered + display_offset

ax3.plot(
    angles,
    polar_radius,
    linewidth=2,
    label="Relative Kontur"
)

ax3.set_title("Relative Kontur (Polar)")
ax3.set_theta_zero_location("N")
ax3.set_theta_direction(-1)
ax3.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))


plt.tight_layout()
plt.show()
