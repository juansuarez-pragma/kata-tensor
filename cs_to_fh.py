# pylint: disable=E1101
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


celsius = np.array([-40, -10, 0, 8, 15, 22, 38], dtype=float)
farenheit = np.array([-40, 14, 32, 46, 59, 72, 100], dtype=float)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),  # Capa explícita de entrada
    tf.keras.layers.Dense(units=1)     # Tu capa densa
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.1),
    loss='mean_squared_error'
)

print("Comenzando entrenamiento...")
history = model.fit(celsius, farenheit, epochs=500, verbose=False)
print("Modelo entrenado.")

plt.xlabel("Epocas")
plt.ylabel("Magnitud de la perdida")
plt.plot(history.history['loss'])
plt.show()

print("Haciendo predicciones...")
resultado = model.predict(np.array([100.0]))
print("El resultado es " + str(resultado) + " Farenheit!")

print("Variables internas del modelo:")
print(model.layers[0].get_weights())
# Nota: usamos layers[1] porque la layers[0] es la capa de entrada (Input)
