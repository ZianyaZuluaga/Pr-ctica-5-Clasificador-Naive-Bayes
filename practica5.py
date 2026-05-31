import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PRÁCTICA 5: CLASIFICADOR NAIVE BAYES GAUSSIANO
# ============================================================
# Datasets usados:
# 1. Iris - UCI
# 2. Wine - UCI
#
# El clasificador Naive Bayes Gaussiano se implementa manualmente.
# scikit-learn solo se usa para comparar resultados.
# ============================================================


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

np.random.seed(42)

CARPETA_SALIDA = "resultados_practica5"
os.makedirs(CARPETA_SALIDA, exist_ok=True)

EPSILON = 1e-9


# ============================================================
# CARGA DE DATASETS
# ============================================================

def cargar_iris():
    columnas = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "class"
    ]

    df = pd.read_csv("iris.csv", names=columnas)

    return df, "class"


def cargar_wine():
    columnas = [
        "class",
        "alcohol",
        "malic_acid",
        "ash",
        "alcalinity_of_ash",
        "magnesium",
        "total_phenols",
        "flavanoids",
        "nonflavanoid_phenols",
        "proanthocyanins",
        "color_intensity",
        "hue",
        "od280_od315",
        "proline"
    ]

    df = pd.read_csv("wine.csv", names=columnas)

    return df, "class"


# ============================================================
# FUNCIONES PARA EDA
# ============================================================

def calcular_probabilidades_a_priori(df, columna_clase):
    total = len(df)
    conteo = df[columna_clase].value_counts().sort_index()
    probabilidades = conteo / total

    tabla = pd.DataFrame({
        "Cantidad": conteo,
        "Probabilidad a priori": probabilidades
    })

    return tabla


def calcular_media_desviacion_por_clase(df, columna_clase):
    features = [col for col in df.columns if col != columna_clase]

    estadisticas = df.groupby(columna_clase)[features].agg(["mean", "std"])

    return estadisticas


# ============================================================
# KDE MANUAL
# ============================================================

def calcular_kde_manual(datos, puntos):
    datos = np.asarray(datos, dtype=float)
    n = len(datos)

    if n <= 1:
        return np.zeros_like(puntos)

    desviacion = np.std(datos, ddof=1)

    if desviacion == 0:
        desviacion = EPSILON

    # Regla de Silverman para el ancho de banda
    h = 1.06 * desviacion * (n ** (-1 / 5))

    if h == 0:
        h = EPSILON

    densidades = []

    for x in puntos:
        suma = 0

        for xi in datos:
            z = (x - xi) / h
            suma += math.exp(-0.5 * z ** 2)

        densidad = suma / (n * h * math.sqrt(2 * math.pi))
        densidades.append(densidad)

    return np.array(densidades)


def generar_graficas_kde(df, columna_clase, nombre_dataset):
    carpeta = os.path.join(CARPETA_SALIDA, f"kde_{nombre_dataset}")
    os.makedirs(carpeta, exist_ok=True)

    features = [col for col in df.columns if col != columna_clase]
    clases = sorted(df[columna_clase].unique())

    for feature in features:
        plt.figure(figsize=(8, 5))

        minimo = df[feature].min()
        maximo = df[feature].max()

        margen = (maximo - minimo) * 0.1
        puntos = np.linspace(minimo - margen, maximo + margen, 300)

        for clase in clases:
            datos_clase = df[df[columna_clase] == clase][feature]
            densidad = calcular_kde_manual(datos_clase, puntos)
            plt.plot(puntos, densidad, label=f"Clase {clase}")

        plt.title(f"KDE de {feature} - {nombre_dataset}")
        plt.xlabel(feature)
        plt.ylabel("Densidad")
        plt.legend()
        plt.tight_layout()

        nombre_archivo = f"kde_{feature}.png"
        plt.savefig(os.path.join(carpeta, nombre_archivo))
        plt.close()


# ============================================================
# MATRICES DE CORRELACIÓN POR CLASE
# ============================================================

def generar_matrices_correlacion(df, columna_clase, nombre_dataset):
    carpeta = os.path.join(CARPETA_SALIDA, f"correlaciones_{nombre_dataset}")
    os.makedirs(carpeta, exist_ok=True)

    features = [col for col in df.columns if col != columna_clase]
    clases = sorted(df[columna_clase].unique())

    for clase in clases:
        datos_clase = df[df[columna_clase] == clase][features]
        matriz_corr = datos_clase.corr()

        matriz_corr.to_csv(os.path.join(carpeta, f"correlacion_clase_{clase}.csv"))

        plt.figure(figsize=(10, 8))
        plt.imshow(matriz_corr, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar(label="Correlación")
        plt.title(f"Matriz de correlación - {nombre_dataset} - Clase {clase}")

        plt.xticks(range(len(features)), features, rotation=90)
        plt.yticks(range(len(features)), features)

        for i in range(len(features)):
            for j in range(len(features)):
                valor = matriz_corr.iloc[i, j]
                plt.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=7)

        plt.tight_layout()
        plt.savefig(os.path.join(carpeta, f"correlacion_clase_{clase}.png"))
        plt.close()


def analizar_independencia(df, columna_clase):
    features = [col for col in df.columns if col != columna_clase]
    clases = sorted(df[columna_clase].unique())

    resumen = []

    for clase in clases:
        datos_clase = df[df[columna_clase] == clase][features]
        matriz_corr = datos_clase.corr().abs()

        correlaciones_altas = []

        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                valor = matriz_corr.iloc[i, j]

                if valor >= 0.70:
                    correlaciones_altas.append(
                        f"{features[i]} - {features[j]}: {valor:.2f}"
                    )

        if len(correlaciones_altas) == 0:
            conclusion = "No se observaron correlaciones fuertes mayores o iguales a 0.70."
        else:
            conclusion = "; ".join(correlaciones_altas)

        resumen.append({
            "Clase": clase,
            "Correlaciones fuertes": conclusion
        })

    return pd.DataFrame(resumen)


# ============================================================
# NAIVE BAYES GAUSSIANO MANUAL
# ============================================================

class NaiveBayesGaussianoManual:
    def __init__(self):
        self.clases = None
        self.prioris = {}
        self.medias = {}
        self.desviaciones = {}

    def fit(self, X, y):
        self.clases = np.unique(y)

        total = len(y)

        for clase in self.clases:
            X_clase = X[y == clase]

            self.prioris[clase] = len(X_clase) / total
            self.medias[clase] = np.mean(X_clase, axis=0)

            # ddof=0 para acercarse más al cálculo usado por GaussianNB de scikit-learn
            self.desviaciones[clase] = np.std(X_clase, axis=0, ddof=0)

            self.desviaciones[clase][self.desviaciones[clase] == 0] = EPSILON

    def calcular_log_verosimilitud_gaussiana(self, x, media, desviacion):
        varianza = desviacion ** 2

        log_prob = -0.5 * np.log(2 * np.pi * varianza)
        log_prob -= ((x - media) ** 2) / (2 * varianza)

        return np.sum(log_prob)

    def predict_one(self, x):
        puntajes = {}

        for clase in self.clases:
            log_priori = np.log(self.prioris[clase])

            log_verosimilitud = self.calcular_log_verosimilitud_gaussiana(
                x,
                self.medias[clase],
                self.desviaciones[clase]
            )

            puntajes[clase] = log_priori + log_verosimilitud

        return max(puntajes, key=puntajes.get)

    def predict(self, X):
        predicciones = []

        for x in X:
            predicciones.append(self.predict_one(x))

        return np.array(predicciones)


# ============================================================
# MÉTRICAS Y PARTICIONES
# ============================================================

def accuracy(y_real, y_pred):
    return np.mean(y_real == y_pred)


def dividir_hold_out_80_20(X, y):
    indices_train = []
    indices_test = []

    clases = np.unique(y)

    for clase in clases:
        indices_clase = np.where(y == clase)[0]
        np.random.shuffle(indices_clase)

        corte = int(len(indices_clase) * 0.8)

        indices_train.extend(indices_clase[:corte])
        indices_test.extend(indices_clase[corte:])

    indices_train = np.array(indices_train)
    indices_test = np.array(indices_test)

    np.random.shuffle(indices_train)
    np.random.shuffle(indices_test)

    return indices_train, indices_test


def crear_folds_estratificados(y, k=10):
    folds = [[] for _ in range(k)]
    clases = np.unique(y)

    for clase in clases:
        indices_clase = np.where(y == clase)[0]
        np.random.shuffle(indices_clase)

        partes = np.array_split(indices_clase, k)

        for i in range(k):
            folds[i].extend(partes[i])

    folds = [np.array(fold) for fold in folds]

    return folds


# ============================================================
# VALIDACIÓN COMPARATIVA MANUAL VS SCIKIT-LEARN
# ============================================================

def evaluar_manual_con_indices(X, y, train_idx, test_idx):
    modelo = NaiveBayesGaussianoManual()
    modelo.fit(X[train_idx], y[train_idx])

    predicciones = modelo.predict(X[test_idx])

    return accuracy(y[test_idx], predicciones)


def evaluar_sklearn_con_indices(X, y, train_idx, test_idx):
    from sklearn.naive_bayes import GaussianNB

    modelo = GaussianNB()
    modelo.fit(X[train_idx], y[train_idx])

    predicciones = modelo.predict(X[test_idx])

    return accuracy(y[test_idx], predicciones)


def validar_hold_out_comparativo(X, y):
    train_idx, test_idx = dividir_hold_out_80_20(X, y)

    acc_manual = evaluar_manual_con_indices(X, y, train_idx, test_idx)
    acc_sklearn = evaluar_sklearn_con_indices(X, y, train_idx, test_idx)

    return acc_manual, acc_sklearn


def validar_10_fold_comparativo(X, y):
    folds = crear_folds_estratificados(y, k=10)

    accuracies_manual = []
    accuracies_sklearn = []

    for i in range(10):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(10) if j != i])

        acc_manual = evaluar_manual_con_indices(X, y, train_idx, test_idx)
        acc_sklearn = evaluar_sklearn_con_indices(X, y, train_idx, test_idx)

        accuracies_manual.append(acc_manual)
        accuracies_sklearn.append(acc_sklearn)

    return np.mean(accuracies_manual), np.mean(accuracies_sklearn)


def validar_leave_one_out_comparativo(X, y):
    predicciones_manual = []
    predicciones_sklearn = []
    reales = []

    from sklearn.naive_bayes import GaussianNB

    for i in range(len(X)):
        X_test = X[i:i + 1]
        y_test = y[i:i + 1]

        X_train = np.delete(X, i, axis=0)
        y_train = np.delete(y, i, axis=0)

        modelo_manual = NaiveBayesGaussianoManual()
        modelo_manual.fit(X_train, y_train)
        pred_manual = modelo_manual.predict(X_test)

        modelo_sklearn = GaussianNB()
        modelo_sklearn.fit(X_train, y_train)
        pred_sklearn = modelo_sklearn.predict(X_test)

        predicciones_manual.append(pred_manual[0])
        predicciones_sklearn.append(pred_sklearn[0])
        reales.append(y_test[0])

    acc_manual = accuracy(np.array(reales), np.array(predicciones_manual))
    acc_sklearn = accuracy(np.array(reales), np.array(predicciones_sklearn))

    return acc_manual, acc_sklearn


# ============================================================
# PROCESAR DATASET COMPLETO
# ============================================================

def procesar_dataset(df, columna_clase, nombre_dataset):
    print("\n====================================================")
    print(f"PROCESANDO DATASET: {nombre_dataset}")
    print("====================================================")

    carpeta_dataset = os.path.join(CARPETA_SALIDA, nombre_dataset)
    os.makedirs(carpeta_dataset, exist_ok=True)

    print("\nPrimeras filas:")
    print(df.head())

    print("\nFilas y columnas:")
    print(df.shape)

    # Probabilidades a priori
    print("\nProbabilidades a priori por clase:")
    tabla_prioris = calcular_probabilidades_a_priori(df, columna_clase)
    print(tabla_prioris)

    tabla_prioris.to_csv(
        os.path.join(carpeta_dataset, f"prioris_{nombre_dataset}.csv")
    )

    # Media y desviación estándar por clase
    print("\nMedia y desviación estándar por característica y clase:")
    estadisticas = calcular_media_desviacion_por_clase(df, columna_clase)
    print(estadisticas)

    estadisticas.to_csv(
        os.path.join(carpeta_dataset, f"media_desviacion_{nombre_dataset}.csv")
    )

    # Gráficas KDE
    print("\nGenerando gráficas KDE...")
    generar_graficas_kde(df, columna_clase, nombre_dataset)

    # Matrices de correlación
    print("Generando matrices de correlación por clase...")
    generar_matrices_correlacion(df, columna_clase, nombre_dataset)

    # Análisis de independencia
    print("\nAnálisis de independencia entre rasgos:")
    independencia = analizar_independencia(df, columna_clase)
    print(independencia)

    independencia.to_csv(
        os.path.join(carpeta_dataset, f"analisis_independencia_{nombre_dataset}.csv"),
        index=False
    )

    # Preparar X y y
    features = [col for col in df.columns if col != columna_clase]

    X = df[features].values.astype(float)
    y = df[columna_clase].values

    # Validaciones comparativas
    print("\nValidando Naive Bayes manual y scikit-learn con las mismas particiones...")

    acc_hold_manual, acc_hold_sklearn = validar_hold_out_comparativo(X, y)

    acc_10_manual, acc_10_sklearn = validar_10_fold_comparativo(X, y)

    acc_loo_manual, acc_loo_sklearn = validar_leave_one_out_comparativo(X, y)

    resultados = [
        {
            "Dataset": nombre_dataset,
            "Método de validación": "Hold-Out 80/20",
            "Naive Bayes Manual (%)": round(acc_hold_manual * 100, 2),
            "GaussianNB scikit-learn (%)": round(acc_hold_sklearn * 100, 2)
        },
        {
            "Dataset": nombre_dataset,
            "Método de validación": "10-Fold Cross-Validation",
            "Naive Bayes Manual (%)": round(acc_10_manual * 100, 2),
            "GaussianNB scikit-learn (%)": round(acc_10_sklearn * 100, 2)
        },
        {
            "Dataset": nombre_dataset,
            "Método de validación": "Leave-One-Out",
            "Naive Bayes Manual (%)": round(acc_loo_manual * 100, 2),
            "GaussianNB scikit-learn (%)": round(acc_loo_sklearn * 100, 2)
        }
    ]

    tabla_resultados = pd.DataFrame(resultados)

    print("\nResultados comparativos:")
    print(tabla_resultados)

    tabla_resultados.to_csv(
        os.path.join(carpeta_dataset, f"resultados_{nombre_dataset}.csv"),
        index=False
    )

    return tabla_resultados


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():
    resultados_totales = []

    # Dataset Iris
    df_iris, clase_iris = cargar_iris()
    resultados_iris = procesar_dataset(df_iris, clase_iris, "Iris")
    resultados_totales.append(resultados_iris)

    # Dataset Wine
    df_wine, clase_wine = cargar_wine()
    resultados_wine = procesar_dataset(df_wine, clase_wine, "Wine")
    resultados_totales.append(resultados_wine)

    # Tabla final de ambos datasets
    tabla_final = pd.concat(resultados_totales, ignore_index=True)

    print("\n====================================================")
    print("TABLA FINAL COMPARATIVA")
    print("====================================================")
    print(tabla_final)

    tabla_final.to_csv(
        os.path.join(CARPETA_SALIDA, "tabla_final_comparativa.csv"),
        index=False
    )

    print("\nArchivos generados en la carpeta:")
    print(CARPETA_SALIDA)

    print("\nEl programa terminó correctamente.")


if __name__ == "__main__":
    main()