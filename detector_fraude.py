import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

print("Christian Garcia Jimenez Nc = 0068")
# ==========================================
# DATOS DEL ALUMNO PARA TÍTULOS
# ==========================================
autor = "Christian Garcia Jimenez Nc = 0068"

# ==========================================
# PASO 2: SIMULACIÓN DEL DATASET BANCARIO
# ==========================================
os.makedirs("datos", exist_ok=True)
np.random.seed(42)

# Generamos 100 transacciones: 80 normales y 20 fraudulentas (ocultas para el modelo)
monto_normal = np.random.normal(loc=150, scale=60, size=80).clip(10, 400)
hora_normal = np.random.normal(loc=14, scale=3, size=80).clip(8, 21)

monto_fraude = np.random.normal(loc=1800, scale=400, size=20).clip(900, 3000)
hora_fraude = np.random.normal(loc=3, scale=1.5, size=20).clip(0, 6)

# Unimos todos los datos
montos = np.concatenate([monto_normal, monto_fraude])
horas = np.concatenate([hora_normal, hora_fraude])
etiquetas_reales = np.array([0] * 80 + [1] * 20)  # 0 = Normal, 1 = Fraude

# Simulamos la realidad: ocultamos el 90% de las etiquetas asignándoles -1
etiquetas_semisupervisadas = np.full(100, -1)
indices_conocidos = [0, 1, 2, 3, 4, 80, 81, 82, 83, 84]  # Solo 5 normales y 5 fraudes auditados
etiquetas_semisupervisadas[indices_conocidos] = etiquetas_reales[indices_conocidos]

df = pd.DataFrame({
    "Transaccion_ID": [f"TX-{i:03d}" for i in range(1, 101)],
    "Monto_USD": np.round(montos, 2),
    "Hora_Dia": np.round(horas, 1),
    "Etiqueta_Conocida": etiquetas_semisupervisadas
})

df.to_csv("datos/transacciones.csv", index=False)

print(f"\n--- RESUMEN DE ETIQUETAS INICIALES ({autor}) ---")
print(df["Etiqueta_Conocida"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    0: "Normal (0)",
    1: "Fraude (1)"
}))

# ==========================================
# PASO 3: ESCALADO DE CARACTERÍSTICAS
# ==========================================
X = df[["Monto_USD", "Hora_Dia"]]
y_semi = df["Etiqueta_Conocida"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# ==========================================
# PASO 4: CONFIGURACIÓN Y ENTRENAMIENTO SEMISUPERVISADO
# ==========================================
# RETO 2 - EXPLICACIÓN SOBRE EL UMBRAL (threshold):
# - Con threshold=0.99 (muy estricto): El modelo exige casi 100% de certeza. Se realizan
#   más iteraciones o algunas transacciones dudosas quedan sin auto-etiquetarse porque no
#   alcanzan ese nivel de seguridad, priorizando evitar falsos positivos.
# - Con threshold=0.60 (muy permisivo): El modelo auto-etiqueta casi todo en 1 sola iteración
#   con baja confianza, aumentando el riesgo de propagar errores si se equivoca al inicio.
# - Con threshold=0.85: Mantiene un equilibrio óptimo entre cobertura y seguridad.

modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# Entrenamos combinando los 10 datos etiquetados y los 90 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Legítima", 1: "FRAUDE DETECTADO"})

print(f"\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ({autor}) ---")
print(df["Estado_Final"].value_counts())

print("\nEjemplos de fraudes descubiertos automáticamente:")
print(df[(df["Etiqueta_Conocida"] == -1) & (df["Prediccion_Final"] == 1)].head(5))

# ==========================================
# RETO 1: EVALUACIÓN DE PRECISIÓN REAL (ACCURACY)
# ==========================================
precision = accuracy_score(etiquetas_reales, df["Prediccion_Final"])
print(f"\n--- EVALUACIÓN DEL MODELO ({autor}) ---")
print(f"Precisión real alcanzada (con solo 10% de etiquetas): {precision * 100:.2f}%")

# ==========================================
# PASO 5: VISUALIZACIÓN DE RESULTADOS (ANTES VS. DESPUÉS)
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"Detección de Fraude Bancario - {autor}", fontsize=13, fontweight="bold")

# Gráfica 1: Lo que sabía el banco al principio
sns.scatterplot(
    data=df, x="Hora_Dia", y="Monto_USD",
    hue="Etiqueta_Conocida", palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=90, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (90% Sin Etiquetar en Gris)")
axes[0].set_xlabel("Hora del Día (0 - 24 hrs)")
axes[0].set_ylabel("Monto de Transacción ($ USD)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df, x="Hora_Dia", y="Monto_USD",
    hue="Estado_Final", palette={"Legítima": "dodgerblue", "FRAUDE DETECTADO": "crimson"},
    s=90, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas)")
axes[1].set_xlabel("Hora del Día (0 - 24 hrs)")
axes[1].set_ylabel("Monto de Transacción ($ USD)")

plt.tight_layout()
plt.show()

# ==========================================
# RETO 3: EVALUADOR DE TRANSACCIONES EN TIEMPO REAL
# ==========================================
print(f"\n--- EVALUADOR DE FRAUDE EN TIEMPO REAL ({autor}) ---")
try:
    monto_usuario = float(input("Ingresa el monto de la transacción ($ USD, ej. 2100): "))
    hora_usuario = float(input("Ingresa la hora del día (0 a 24 hrs, ej. 2.5): "))

    # Convertir a DataFrame con los mismos nombres de columnas y escalar
    nueva_tx = pd.DataFrame([[monto_usuario, hora_usuario]], columns=["Monto_USD", "Hora_Dia"])
    nueva_tx_escalada = scaler.transform(nueva_tx)

    prediccion = modelo_semisupervisado.predict(nueva_tx_escalada)[0]
    probabilidades = modelo_semisupervisado.predict_proba(nueva_tx_escalada)[0]

    print(f"\nAnalizando transacción de ${monto_usuario:,.2f} USD a las {hora_usuario} hrs...")
    if prediccion == 1:
        print(f"🚨 ALERTA DE FRAUDE (Confianza: {probabilidades[1]*100:.1f}%) -> TARJETA BLOQUEADA.")
    else:
        print(f"✅ TRANSACCIÓN LEGÍTIMA (Confianza: {probabilidades[0]*100:.1f}%) -> OPERACIÓN APROBADA.")
except ValueError:
    print("Error: Debes ingresar valores numéricos válidos.")

print("\nChristian Garcia Jimenez Nc = 0068")