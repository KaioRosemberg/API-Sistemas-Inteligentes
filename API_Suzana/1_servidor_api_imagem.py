import base64
import os
from http.client import HTTPException as ErroDeConexao
from importlib import import_module
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pytesseract
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict

from baixar_imagem import baixar_imagem

extrator = import_module("1_extrair_features")


app = FastAPI(title="API de leitura e classificação de documentos")
PASTA_PROJETO = Path(__file__).resolve().parent
LIMITE_BYTES = 10 * 1024 * 1024


def configurar_tesseract():
    # O projeto inclui os arquivos de português e inglês usados no OCR.
    os.environ["TESSDATA_PREFIX"] = str(PASTA_PROJETO / "1_tessdata")
    executavel = os.environ.get("TESSERACT_CMD")
    if executavel:
        pytesseract.pytesseract.tesseract_cmd = executavel
    elif os.name == "nt":
        pasta_programas = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        instalacao_padrao = pasta_programas / "Tesseract-OCR" / "tesseract.exe"
        if instalacao_padrao.is_file():
            pytesseract.pytesseract.tesseract_cmd = str(instalacao_padrao)


configurar_tesseract()
modelo_salvo = joblib.load(PASTA_PROJETO / "1_ArvoreDecisao.joblib")
pipeline = modelo_salvo["pipeline"]


class Entrada(BaseModel):
    fonte: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "fonte": "https://www.python.org/static/community_logos/python-logo.png"
            }
        }
    )


class Predicao(BaseModel):
    doc: str
    confidence: float


def obter_bytes(fonte: str) -> bytes:
    if fonte.startswith(("http://", "https://")):
        try:
            dados = baixar_imagem(fonte, LIMITE_BYTES)
        except (OSError, ValueError, ErroDeConexao) as erro:
            raise HTTPException(400, "Não foi possível baixar a imagem da URL.") from erro
    else:
        if fonte.startswith("data:image/"):
            cabecalho, separador, fonte = fonte.partition(",")
            if not separador or not cabecalho.endswith(";base64"):
                raise HTTPException(400, "O formato da imagem em Base64 é inválido.")

        limite_base64 = 4 * ((LIMITE_BYTES + 2) // 3)
        if len(fonte) > limite_base64:
            raise HTTPException(413, "A imagem deve ter até 10 MB.")

        try:
            dados = base64.b64decode(fonte, validate=True)
        except ValueError as erro:
            raise HTTPException(400, "Envie uma URL ou uma imagem em Base64 válida.") from erro

    if len(dados) > LIMITE_BYTES:
        raise HTTPException(413, "A imagem deve ter até 10 MB.")
    return dados


@app.post("/ler-imagem")
def ler_imagem(entrada: Entrada):
    """Abre uma imagem e devolve as dimensões e a imagem em Base64."""
    dados = obter_bytes(entrada.fonte.strip())

    try:
        with Image.open(BytesIO(dados)) as original:
            imagem = original.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as erro:
        raise HTTPException(400, "O conteúdo recebido não é uma imagem legível.") from erro

    buffer = BytesIO()
    imagem.save(buffer, format="PNG")
    return {
        "shape": [imagem.height, imagem.width, 3],
        "imagem_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


@app.post("/predict", response_model=Predicao)
def prever_documento(entrada: Entrada) -> Predicao:
    """Lê a imagem, extrai as características e aplica a Árvore de Decisão."""
    dados = obter_bytes(entrada.fonte.strip())
    try:
        tabela = extrator.preparar_entrada(dados, modelo_salvo["colunas_entrada"])
    except extrator.ImagemInvalida as erro:
        raise HTTPException(400, str(erro)) from erro
    except pytesseract.TesseractNotFoundError as erro:
        raise HTTPException(503, "Instale o Tesseract OCR para usar a rota /predict.") from erro
    except pytesseract.TesseractError as erro:
        raise HTTPException(503, "O Tesseract falhou. Confira a instalação e a pasta 1_tessdata.") from erro
    except RuntimeError as erro:
        if str(erro) != "Tesseract process timeout":
            raise
        raise HTTPException(504, "O OCR demorou mais que o limite previsto.") from erro

    probabilidades = pipeline.predict_proba(tabela)[0]
    # A decisão usa os pesos do treino. A resposta usa a probabilidade da classe escolhida.
    indice = int(np.argmax(probabilidades * modelo_salvo["pesos_decisao"]))
    # Exige algum indício de identidade antes de aceitar uma classe de RG.
    campos_rg = [
        "texto_titulo_identidade_flexivel",
        "termo_identidade_nacional",
        "ocr_registro_geral",
        "texto_instituto_identificacao",
    ]
    sinais = tabela.iloc[0]
    tem_indicio_rg = sinais[campos_rg].any() or (
        sinais["ocr_filiacao"] and sinais["ocr_naturalidade"]
    )
    if not tem_indicio_rg:
        classe_invalida = modelo_salvo["classes"].index("Invalido")
        indice = int(np.flatnonzero(pipeline.classes_ == classe_invalida)[0])

    classe = int(pipeline.classes_[indice])
    return Predicao(doc=modelo_salvo["classes"][classe], confidence=float(probabilidades[indice]))
