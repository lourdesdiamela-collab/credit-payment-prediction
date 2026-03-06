import os
import pandas as pd


def _ruta_proyecto():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cargarDatos():
    """Carga la base de datos cruda desde data/raw/Base_de_datos.xlsx"""
    ruta_excel = os.path.join(_ruta_proyecto(), "data", "raw", "Base_de_datos.xlsx")
    df = pd.read_excel(ruta_excel)
    print(df)
    return df


def cargarDatosLimpios():
    """Carga el dataset limpio desde data/processed/dataset_limpio.csv"""
    ruta_csv_limpio = os.path.join(_ruta_proyecto(), "data", "processed", "dataset_limpio.csv")
    df = pd.read_csv(ruta_csv_limpio)
    print(f"Dataset limpio cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
    return df


if __name__ == "__main__":
    datos = cargarDatos()
    print(datos.head())
    print(datos.columns)
