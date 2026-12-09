
import os
import csv
import numpy as np
import matplotlib.pyplot as plt


# ==================================================
# EINSTELLUNGEN
# ==================================================

DATA_FOLDER = os.path.join(os.path.dirname(__file__), "data/quader400_2")

# Geometrie
SENSOR_TO_AXIS_CM = 8.0

# Ausreißererkennung
OUTLIER_WINDOW = 5
OUTLIER_SIGMA = 3.5
MIN_OUTLIER_THRESHOLD_CM = 0.95

# Fehlende Werte
MAX_INTERPOLATION_GAP = 3

# Glättung
MOVING_AVERAGE_WINDOW = 5

# Vergleich der Scans
ABS_TOLERANCE_CM = 0.8
REL_TOLERANCE = 0.1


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

    # Start direkt nach einem gültigen Wert suchen.
    # So können auch Lücken über den 360°-Übergang
    # korrekt behandelt werden.
    start = (valid_indices[0] + 1) % n
    visited = 0
    i = start

    while visited < n:
        if np.isfinite(result[i]):
            i = (i + 1) % n
            visited += 1
            continue

        gap_indices = []

        while visited < n and not np.isfinite(result[i]):
            gap_indices.append(i)
            i = (i + 1) % n
            visited += 1

        if len(gap_indices) > max_gap:
            continue

        left_index = (gap_indices[0] - 1) % n
        right_index = (gap_indices[-1] + 1) % n

        if (
            not np.isfinite(result[left_index])
            or not np.isfinite(result[right_index])
        ):
            continue

        left_value = result[left_index]
        right_value = result[right_index]

        gap_length = len(gap_indices)

        for position, index in enumerate(gap_indices, start=1):
            result[index] = (
                left_value
                + (right_value - left_value)
                * position
                / (gap_length + 1)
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
    smoothed = moving_average(
        cleaned,
        MOVING_AVERAGE_WINDOW
    )

    # Große, nicht interpolierte Lücken erhalten
    smoothed[~np.isfinite(cleaned)] = np.nan

    return original, cleaned, smoothed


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

forward_original, forward_interpolated, forward_clean = clean_data(
    forward
)

backward_original, backward_interpolated, backward_clean = clean_data(
    backward
)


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

combined_distance = np.full(len(forward), np.nan)

combined_distance[agreement] = (
    forward_clean[agreement]
    + backward_clean[agreement]
) / 2


# ==================================================
# GEOMETRISCHE UMRECHNUNG
# ==================================================

# Radius der Oberfläche zur Drehachse
# r = Abstand Sensor zur Achse - gemessene Distanz

radius_forward = SENSOR_TO_AXIS_CM - forward_clean
radius_backward = SENSOR_TO_AXIS_CM - backward_clean

radius_combined = SENSOR_TO_AXIS_CM - combined_distance

# Negative Radien sind geometrisch ungültig.
radius_forward[radius_forward < 0] = np.nan
radius_backward[radius_backward < 0] = np.nan
radius_combined[radius_combined < 0] = np.nan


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

print(f"Gemeinsam gültige Punkte: {np.sum(valid)}")

print(
    f"Mittlere Abweichung zwischen Scans: "
    f"{np.mean(differences):.2f} cm"
)

print(
    f"Maximale Abweichung zwischen Scans: "
    f"{np.max(differences):.2f} cm"
)

print(
    f"Übereinstimmung: "
    f"{agreement_ratio * 100:.1f} %"
)

print("\n========== GEOMETRIE ==========")

print(f"Sensor zur Drehachse: {SENSOR_TO_AXIS_CM:.2f} cm")

valid_distances = combined_distance[np.isfinite(combined_distance)]

if len(valid_distances) > 0:
    print(
        f"Mittlerer Sensorabstand: "
        f"{np.mean(valid_distances):.2f} cm"
    )

valid_radii = radius_combined[np.isfinite(radius_combined)]

if len(valid_radii) > 0:
    print(
        f"Mittlerer geschätzter Radius: "
        f"{np.mean(valid_radii):.2f} cm"
    )

    print(
        f"Minimaler geschätzter Radius: "
        f"{np.min(valid_radii):.2f} cm"
    )

    print(
        f"Maximaler geschätzter Radius: "
        f"{np.max(valid_radii):.2f} cm"
    )

print(
    f"Verwendbare Konturpunkte: "
    f"{len(valid_radii)}/{len(forward)}"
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
ax1.set_ylabel("Sensorabstand (cm)")
ax1.grid(True)
ax1.legend()


# --------------------------------------------------
# 2. Geschätzter Radius
# --------------------------------------------------

ax2 = fig.add_subplot(1, 3, 2)

ax2.plot(
    x,
    radius_forward,
    alpha=0.5,
    label="Forward"
)

ax2.plot(
    x,
    radius_backward,
    alpha=0.5,
    label="Backward"
)

ax2.plot(
    x,
    radius_combined,
    linewidth=2.5,
    label="Gemeinsame Kontur"
)

ax2.set_title("Geschätzter Radius zur Drehachse")
ax2.set_xlabel("Messpunkt")
ax2.set_ylabel("Radius (cm)")
ax2.grid(True)
ax2.legend()


# --------------------------------------------------
# 3. Polarplot
# --------------------------------------------------

ax3 = fig.add_subplot(1, 3, 3, projection="polar")

ax3.plot(
    angles,
    radius_forward,
    alpha=0.5,
    label="Forward"
)

ax3.plot(
    angles,
    radius_backward,
    alpha=0.5,
    label="Backward"
)

ax3.plot(
    angles,
    radius_combined,
    linewidth=2.5,
    label="Gemeinsame Kontur"
)

ax3.set_title("Objektkontur (Polarplot)")
ax3.set_theta_zero_location("N")
ax3.set_theta_direction(-1)
ax3.set_ylim(bottom=0)
ax3.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))


plt.tight_layout()
plt.show()
