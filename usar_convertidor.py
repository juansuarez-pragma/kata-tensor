# pylint: disable=E1101
import tensorflow as tf
import numpy as np

# 1. Cargamos el modelo desde el archivo (NO entrenamos)
print("Cargando modelo...")
model = tf.keras.models.load_model('convertidor_celsius.keras')
print("Modelo cargado exitosamente!")

# 2. Pedimos el dato al usuario (opcional, para hacerlo interactivo)
celsius = float(input("Ingresa los grados Celsius a convertir: "))

# 3. Hacemos la predicción
# Recordamos usar np.array como aprendimos antes
resultado = model.predict(np.array([celsius]))

print(f"El resultado es {resultado[0][0]} farenheit")
