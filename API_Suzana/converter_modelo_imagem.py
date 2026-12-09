"""Gera o modelo de inferência a partir do arquivo Keras do notebook.

Execute em um ambiente de treinamento com TensorFlow instalado. O servidor
publicado utiliza apenas o arquivo TFLite e o interpretador LiteRT.
"""

from pathlib import Path
import argparse


def converter(entrada: Path, saida: Path) -> None:
    import tensorflow as tf

    modelo = tf.keras.models.load_model(entrada, compile=False)
    conversor = tf.lite.TFLiteConverter.from_keras_model(modelo)
    saida.write_bytes(conversor.convert())
    print(f"Modelo de inferência salvo em {saida}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("entrada", type=Path, help="Modelo .keras treinado")
    parser.add_argument(
        "--saida",
        type=Path,
        default=Path(__file__).with_name("MobileNetV2_regional_robusto.tflite"),
    )
    args = parser.parse_args()
    converter(args.entrada, args.saida)
