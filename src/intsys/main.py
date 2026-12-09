
import csv
import sys
import os

import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# EINSTELLUNGEN
# ==========================================

MAX_FOURIER_ORDER = 10

# Maximale Abweichung zwischen Forward und Backward,
# ab der die Messqualität kritisch wird.
MAX_DIRECTION_ERROR_CM = 1.5

# Mindestanforderungen für die Klassifikation
MIN_VALID_POINTS = 30


# ==========================================
# 1. CSV EINLESEN
# ==========================================

def load_scan(filename):

    steps = []
    times = []
    distances = []

    with open(filename, "r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        required = {"step", "time_ms", "distance_cm"}

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"{filename}: Erwartete Spalten: "
                "step,time_ms,distance_cm"
            )

        for row in reader:

            try:
                step = int(row["step"])
                time_ms = float(row["time_ms"])
                distance = float(row["distance_cm"])

                if not np.isfinite(distance):
                    continue

                # Unplausible oder ungültige Werte entfernen
                if distance <= 0 or time_ms <= 0:
                    continue

                steps.append(step)
                times.append(time_ms)
                distances.append(distance)

            except (ValueError, TypeError):
                continue

    if len(distances) < MIN_VALID_POINTS:
        raise ValueError(
            f"{filename}: Zu wenige gültige Messwerte."
        )

    # Reihenfolge nach Schrittindex
    order = np.argsort(steps)

    return (
        np.array(steps)[order],
        np.array(times)[order],
        np.array(distances)[order]
    )


# ==========================================
# 2. MESSWERTE BEREINIGEN
# ==========================================

def median_filter(values, window=5):

    result = []
    half = window // 2
    n = len(values)

    for i in range(n):

        section = [
            values[(i + offset) % n]
            for offset in range(-half, half + 1)
        ]

        result.append(np.median(section))

    return np.array(result)


def remove_outliers(values):

    median = np.median(values)

    deviations = np.abs(values - median)

    mad = np.median(deviations)

    if mad < 0.000001:
        return values.copy()

    # Robuste Streuungsschätzung
    robust_sigma = 1.4826 * mad

    mask = deviations <= 3.5 * robust_sigma

    cleaned = values.copy()

    # Ausreißer zunächst als fehlend markieren
    cleaned[~mask] = np.nan

    # Fehlende Werte durch lineare Interpolation ersetzen
    valid = np.where(~np.isnan(cleaned))[0]

    if len(valid) < 3:
        return values.copy()

    indices = np.arange(len(cleaned))

    cleaned = np.interp(
        indices,
        valid,
        cleaned[valid]
    )

    return cleaned


# ==========================================
# 3. WINKEL ZUORDNEN
# ==========================================

def assign_angles(distances, direction):

    n = len(distances)

    # Annahme:
    # Forward beginnt bei 0 Grad.
    # Backward beginnt am Endpunkt bei 0 Grad
    # und dreht anschließend rückwärts.

    indices = np.arange(n)

    if direction == "forward":
        angles = indices * 360 / n

    else:
        angles = (-indices * 360 / n) % 360

    return angles


def interpolate_circular(angles, values, target_angles):

    order = np.argsort(angles)

    angles = angles[order]
    values = values[order]

    # Kreisförmige Interpolation:
    # Letzten und ersten Messpunkt verbinden.

    extended_angles = np.concatenate((
        [angles[-1] - 360],
        angles,
        [angles[0] + 360]
    ))

    extended_values = np.concatenate((
        [values[-1]],
        values,
        [values[0]]
    ))

    return np.interp(
        target_angles,
        extended_angles,
        extended_values
    )


# ==========================================
# 4. REGRESSION
# ==========================================

def fourier_regression(angles, distances, max_order=10):

    theta = np.radians(angles)

    best_model = None
    best_bic = float("inf")

    results = []

    for k in range(max_order + 1):

        columns = [np.ones(len(theta))]

        for harmonic in range(1, k + 1):

            columns.append(np.cos(harmonic * theta))
            columns.append(np.sin(harmonic * theta))

        X = np.column_stack(columns)

        coefficients, _, _, _ = np.linalg.lstsq(
            X,
            distances,
            rcond=None
        )

        prediction = X @ coefficients

        residuals = distances - prediction

        rss = np.sum(residuals ** 2)

        rss = max(rss, 1e-12)

        n = len(distances)
        p = X.shape[1]

        # Bayesian Information Criterion
        bic = n * np.log(rss / n) + p * np.log(n)

        results.append({
            "order": k,
            "coefficients": coefficients,
            "prediction": prediction,
            "rss": rss,
            "bic": bic
        })

        if bic < best_bic:

            best_bic = bic
            best_model = results[-1]

    return best_model, results


# ==========================================
# 5. MERKMALE BERECHNEN
# ==========================================

def extract_features(distances, prediction):

    residuals = distances - prediction

    average = np.mean(distances)
    minimum = np.min(distances)
    maximum = np.max(distances)

    spread = maximum - minimum

    std = np.std(distances)

    cv = std / average if average else 0

    r_squared = 1 - (
        np.sum(residuals ** 2) /
        np.sum((distances - average) ** 2)
    ) if std > 0 else 1

    # Differenzen zwischen benachbarten Messpunkten
    gradients = np.diff(
        np.concatenate((distances, [distances[0]]))
    )

    # Fourier-Amplituden
    theta = np.linspace(
        0, 2 * np.pi,
        len(distances),
        endpoint=False
    )

    amplitudes = []

    for k in range(1, MAX_FOURIER_ORDER + 1):

        a = 2 / len(distances) * np.sum(
            distances * np.cos(k * theta)
        )

        b = 2 / len(distances) * np.sum(
            distances * np.sin(k * theta)
        )

        amplitudes.append(np.sqrt(a ** 2 + b ** 2))

    return {
        "average": average,
        "minimum": minimum,
        "maximum": maximum,
        "spread": spread,
        "std": std,
        "cv": cv,
        "r_squared": r_squared,
        "residuals": residuals,
        "gradients": gradients,
        "amplitudes": np.array(amplitudes)
    }


# ==========================================
# 6. OBJEKTKLASSIFIKATION
# ==========================================

def classify_object(features, model):

    cv = features["cv"]
    r2 = features["r_squared"]
    amplitudes = features["amplitudes"]

    dominant_harmonic = np.argmax(amplitudes) + 1

    # Fourier-Modell muss die Daten ausreichend erklären
    if r2 < 0.50:

        return (
            "Nicht zuverlässig bestimmbar",
            "Die Regressionsmodelle erklären die Kontur nicht ausreichend."
        )

    # Nahezu konstanter Abstand
    if cv < 0.03:

        return (
            "Nahezu rotationssymmetrisch",
            "Konstanter Abstand über die gesamte Umdrehung. "
            "Ein zylindrisches Objekt ist möglich."
        )

    # Dominante erste oder zweite Harmonische
    if dominant_harmonic in [1, 2] and r2 >= 0.75:

        if dominant_harmonic == 1:

            return (
                "Oval oder exzentrisch",
                "Die Kontur wird hauptsächlich durch eine "
                "einmalige periodische Schwankung beschrieben."
            )

        return (
            "Oval / elliptisch",
            "Die zweite Harmonische dominiert die Kontur."
        )

    # Dominante höhere Harmonische
    if dominant_harmonic >= 3 and r2 >= 0.75:

        return (
            "Möglicherweise polygonal",
            f"Dominante {dominant_harmonic}-fache "
            "periodische Struktur erkannt."
        )

    return (
        "Unregelmäßige oder komplexe Kontur",
        "Kein einfaches geometrisches Modell beschreibt "
        "die Messwerte ausreichend eindeutig."
    )


# ==========================================
# 7. AUSWERTUNG
# ==========================================

def analyse(forward_file, backward_file):

    print("\n========================================")
    print("         OBJEKT-SCAN ANALYSE")
    print("========================================")

    # Dateien einlesen
    f_steps, f_times, f_distances = load_scan(forward_file)

    b_steps, b_times, b_distances = load_scan(backward_file)

    if len(f_distances) != len(b_distances):
        raise ValueError(
            "Forward und Backward haben unterschiedlich viele "
            "gültige Messwerte. Winkelzuordnung prüfen."
        )

    n = len(f_distances)

    print("\nMesspunkte:", n)

    # Bereinigung
    f_clean = median_filter(
        remove_outliers(f_distances)
    )

    b_clean = median_filter(
        remove_outliers(b_distances)
    )

    # Winkel
    f_angles = assign_angles(f_clean, "forward")
    b_angles = assign_angles(b_clean, "backward")

    # Gemeinsame Winkelachse
    angles = np.arange(n) * 360 / n

    f_profile = interpolate_circular(
        f_angles,
        f_clean,
        angles
    )

    b_profile = interpolate_circular(
        b_angles,
        b_clean,
        angles
    )

    # Vergleich der Drehrichtungen
    direction_difference = np.abs(
        f_profile - b_profile
    )

    mean_direction_error = np.mean(direction_difference)

    # Gemeinsames Profil
    combined = (f_profile + b_profile) / 2

    # Regression
    model, all_models = fourier_regression(
        angles,
        combined,
        MAX_FOURIER_ORDER
    )

    prediction = model["prediction"]

    features = extract_features(
        combined,
        prediction
    )

    # Klassifikation
    object_type, explanation = classify_object(
        features,
        model
    )

    # Qualitätsbewertung
    print("\n--- MESSQUALITAET ---")

    print(
        "Mittlere Abweichung Forward/Backward:",
        round(mean_direction_error, 2), "cm"
    )

    if mean_direction_error > MAX_DIRECTION_ERROR_CM:

        print("WARNUNG: Hohe Abweichung zwischen den Scans.")
        print("Die Klassifikation ist möglicherweise unzuverlässig.")

    else:

        print("Forward und Backward stimmen ausreichend gut überein.")

    # Statistische Auswertung
    print("\n--- STATISTIK ---")

    print("Durchschnitt:", round(features["average"], 2), "cm")
    print("Minimum:", round(features["minimum"], 2), "cm")
    print("Maximum:", round(features["maximum"], 2), "cm")
    print("Spannweite:", round(features["spread"], 2), "cm")
    print("Standardabweichung:", round(features["std"], 2), "cm")
    print("Variationskoeffizient:", round(features["cv"], 4))

    # Regression
    print("\n--- REGRESSION ---")

    print("Gewählte Fourier-Ordnung:", model["order"])
    print("R²:", round(features["r_squared"], 4))
    print("BIC:", round(model["bic"], 2))

    print("\nModellvergleich:")

    for result in all_models:

        print(
            "Ordnung:", result["order"],
            "| BIC:", round(result["bic"], 2)
        )

    # Klassifikation
    print("\n--- OBJEKTERKENNUNG ---")

    print("Ergebnis:", object_type)
    print("Begründung:", explanation)

    if mean_direction_error > MAX_DIRECTION_ERROR_CM:
        print("VERTRAUENSSTATUS: Niedrig")
    elif features["r_squared"] < 0.75:
        print("VERTRAUENSSTATUS: Eingeschränkt")
    else:
        print("VERTRAUENSSTATUS: Modell passt gut")

    # Auffällige Übergänge
    gradients = features["gradients"]

    gradient_limit = max(
        1.0,
        np.std(gradients) * 2.5
    )

    edges = np.where(
        np.abs(gradients) > gradient_limit
    )[0]

    print("\n--- MOEGLICHE KANTEN ---")

    if len(edges) == 0:

        print("Keine deutlichen Übergänge erkannt.")

    else:

        for index in edges:

            print(
                "Winkel:",
                round(angles[index], 1),
                "Grad | Änderung:",
                round(gradients[index], 2),
                "cm"
            )

    # Diagramm
    plt.figure(figsize=(12, 7))

    plt.plot(
        angles,
        f_profile,
        label="Forward",
        alpha=0.5
    )

    plt.plot(
        angles,
        b_profile,
        label="Backward",
        alpha=0.5
    )

    plt.plot(
        angles,
        combined,
        label="Gemeinsames Profil",
        linewidth=2
    )

    plt.plot(
        angles,
        prediction,
        label="Fourier-Regression",
        linestyle="--",
        linewidth=2
    )

    plt.xlabel("Winkel (Grad)")
    plt.ylabel("Abstand (cm)")

    plt.title(
        "Objektprofil – " + object_type
    )

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig("scan_analysis.png", dpi=150)

    plt.show()

    print("\nDiagramm gespeichert: scan_analysis.png")
    print("Analyse abgeschlossen.")


# ==========================================
# 8. PROGRAMMSTART
# ==========================================

charger_forwards = "src/data/charger/scan_forward.csv"
charger_backwards = "src/data/charger/scan_backward.csv"

zyli_bigF = "src/data/zyli big/scan_forward.csv"
zyli_bigB = "src/data/zyli big/scan_backward.csv"

zyli_smallF = "src/data/Zylinder small/scan_forward.csv"
zyli_smallB = "src/data/Zylinder small/scan_backward.csv"

analyse(zyli_smallF, zyli_smallB)
