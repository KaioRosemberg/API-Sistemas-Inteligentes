"""Classificação direta dos pixels com o MobileNetV2 regional treinado."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

CLASSES = ("RG_antigo", "RG_novo", "Invalido")
RESOLUCAO = 640
ARQUIVO_MODELO = Path(__file__).resolve().parent / "MobileNetV2_regional_robusto.tflite"
ACESSO_MODELO = Lock()


class ImagemInvalida(ValueError):
    """O conteúdo recebido não pode ser aberto como uma imagem."""


class ModeloImagemIndisponivel(RuntimeError):
    """Não foi possível carregar ou executar o modelo de visão computacional."""


def preparar_imagem(conteudo: bytes) -> np.ndarray:
    """Reproduz o pré-processamento determinístico do notebook de treinamento."""
    try:
        with Image.open(BytesIO(conteudo)) as original:
            imagem = ImageOps.exif_transpose(original).convert("RGB")
            imagem = ImageOps.pad(
                imagem,
                (RESOLUCAO, RESOLUCAO),
                method=Image.Resampling.LANCZOS,
                color=(127, 127, 127),
            )
            # A normalização [-1, 1] já faz parte do modelo convertido.
            return np.asarray(imagem, dtype=np.float32)[np.newaxis, ...]
    except (OSError, ValueError, Image.DecompressionBombError) as erro:
        raise ImagemInvalida("O conteúdo recebido não é uma imagem legível.") from erro


@lru_cache(maxsize=1)
def carregar_modelo():
    # Importação tardia para manter a rota de texto leve.
    try:
        from ai_edge_litert.interpreter import Interpreter

        motor = Interpreter(model_path=str(ARQUIVO_MODELO), num_threads=1)
        motor.allocate_tensors()
        entrada = motor.get_input_details()[0]
        saida = motor.get_output_details()[0]
    except (ImportError, OSError, ValueError, RuntimeError) as erro:
        raise ModeloImagemIndisponivel("Não foi possível carregar o modelo de imagem.") from erro

    if (
        tuple(entrada["shape"]) != (1, RESOLUCAO, RESOLUCAO, 3)
        or entrada["dtype"] != np.float32
        or tuple(saida["shape"]) != (1, len(CLASSES))
    ):
        raise ModeloImagemIndisponivel("O modelo de imagem tem uma entrada ou saída incompatível.")

    return motor, entrada["index"], saida["index"]


def classificar(conteudo: bytes) -> tuple[str, float]:
    imagem = preparar_imagem(conteudo)
    # Um único interpretador é compartilhado entre as requisições, com acesso serializado.
    with ACESSO_MODELO:
        motor, entrada, saida = carregar_modelo()
        try:
            motor.set_tensor(entrada, imagem)
            motor.invoke()
            probabilidades = motor.get_tensor(saida)[0]
        except (ValueError, RuntimeError) as erro:
            raise ModeloImagemIndisponivel("O modelo de imagem não conseguiu realizar a previsão.") from erro

    indice = int(np.argmax(probabilidades))
    return CLASSES[indice], float(probabilidades[indice])
