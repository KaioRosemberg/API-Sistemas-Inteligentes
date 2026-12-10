import base64
import os
from http.client import HTTPException as ErroDeConexao
from importlib import import_module
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import joblib
import numpy as np
import pytesseract
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, ConfigDict

from baixar_imagem import baixar_imagem
import classificar_imagem

extrator = import_module("1_extrair_features")


app = FastAPI(
    title="API de leitura e classificação de documentos",
    description=(
        "Classifica RG antigo, RG novo e documentos inválidos. "
        "O modo texto utiliza o modelo da primeira etapa (OCR e Árvore de Decisão); "
        "o modo imagem utiliza o MobileNetV2; o modo ambos retorna as duas previsões. "
        "Na política de revisão, a ausência de indícios no OCR gera um aviso, sem alterar a classe. "
        "Use /predict para URL ou Base64 e /predict-upload para enviar um arquivo. "
        "A classificação não comprova a autenticidade do documento."
    ),
    version="0.2.2",
)
PASTA_PROJETO = Path(__file__).resolve().parent
LIMITE_BYTES = 10 * 1024 * 1024
ACESSO_CLASSIFICACAO = Lock()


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


class EntradaPredicao(Entrada):
    modo: Literal["texto", "imagem", "ambos"] = "texto"
    politica_ocr: Literal["revisao", "estrita"] = "revisao"

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"fonte": "https://www.python.org/static/community_logos/python-logo.png", "modo": modo}
                for modo in ("texto", "imagem", "ambos")
            ]
        }
    )


class Predicao(BaseModel):
    doc: str
    confidence: float
    aviso_ocr: str | None = None


class PredicaoConjunta(BaseModel):
    texto: Predicao
    imagem: Predicao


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


def prever_texto(dados: bytes, politica_ocr: Literal["revisao", "estrita"] = "revisao") -> Predicao:
    """Executa o pipeline da primeira etapa, com OCR e a Árvore de Decisão."""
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
    # Verifica os indícios de identidade identificados pelo OCR.
    # A regra antiga pode ser reproduzida com politica_ocr="estrita".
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
    aviso_ocr = None
    classe_prevista = modelo_salvo["classes"][int(pipeline.classes_[indice])]
    if not tem_indicio_rg:
        if politica_ocr == "estrita":
            # Reproduz a decisão da versão anterior sem alterar o modelo treinado.
            classe_invalida = modelo_salvo["classes"].index("Invalido")
            indice = int(np.flatnonzero(pipeline.classes_ == classe_invalida)[0])
        elif classe_prevista != "Invalido":
            # Não converter uma previsão de RG em Invalido apenas por falha lexical.
            aviso_ocr = (
                "OCR sem indícios textuais suficientes de identidade. "
                "Revisão manual necessária; a previsão não comprova autenticidade."
            )

    classe = int(pipeline.classes_[indice])
    return Predicao(
        doc=modelo_salvo["classes"][classe],
        confidence=float(probabilidades[indice]),
        aviso_ocr=aviso_ocr,
    )


def prever_imagem(dados: bytes) -> Predicao:
    """Executa somente a rede neural de visão computacional."""
    try:
        classe, confianca = classificar_imagem.classificar(dados)
    except classificar_imagem.ImagemInvalida as erro:
        raise HTTPException(400, str(erro)) from erro
    except classificar_imagem.ModeloImagemIndisponivel as erro:
        raise HTTPException(503, str(erro)) from erro

    return Predicao(doc=classe, confidence=confianca)


def classificar_dados(
    dados: bytes,
    modo: Literal["texto", "imagem", "ambos"],
    politica_ocr: Literal["revisao", "estrita"],
) -> Predicao | PredicaoConjunta:
    """Executa o classificador selecionado, independentemente do formato de envio."""
    # Limita a concorrência das classificações intensivas em memória no Render.
    with ACESSO_CLASSIFICACAO:
        if modo == "texto":
            return prever_texto(dados, politica_ocr)
        if modo == "imagem":
            return prever_imagem(dados)
        return PredicaoConjunta(
            texto=prever_texto(dados, politica_ocr),
            imagem=prever_imagem(dados),
        )


@app.post("/predict", response_model=Predicao | PredicaoConjunta, response_model_exclude_none=True)
def prever_documento(entrada: EntradaPredicao) -> Predicao | PredicaoConjunta:
    """Seleciona o modelo de texto, imagem ou os dois modelos.

    O campo modo é opcional (padrão: texto). No modo ambos, as previsões são separadas.
    politica_ocr="revisao" preserva a classe escolhida pela árvore e sinaliza a falta de indícios.
    Use politica_ocr="estrita" para reproduzir a rejeição automática da API anterior.
    A política não modifica o resultado do modo imagem.
    """
    # O download é realizado uma única vez, inclusive no modo ambos.
    dados = obter_bytes(entrada.fonte.strip())

    return classificar_dados(dados, entrada.modo, entrada.politica_ocr)

@app.post(
    "/predict-upload",
    response_model=Predicao | PredicaoConjunta,
    response_model_exclude_none=True,
)
def prever_documento_upload(
    arquivo: Annotated[UploadFile, File(description="Imagem do documento, até 10 MB.", json_schema_extra={"format": "binary"})],
    modo: Annotated[Literal["texto", "imagem", "ambos"], Form(description="Modelo de classificação.")] = "texto",
    politica_ocr: Annotated[Literal["revisao", "estrita"], Form(description="Política do modelo de texto.")] = "revisao",
) -> Predicao | PredicaoConjunta:
    """Classifica uma imagem enviada diretamente como arquivo (multipart/form-data).

    No Swagger, selecione o arquivo e o modo de classificação. A saída segue
    o mesmo formato da rota /predict, sem precisar converter a imagem em Base64.
    """
    try:
        # Lê no máximo 10 MB + 1 byte para identificar arquivos acima do limite.
        dados = arquivo.file.read(LIMITE_BYTES + 1)
    except OSError as erro:
        raise HTTPException(400, "Não foi possível ler o arquivo enviado.") from erro
    finally:
        arquivo.file.close()

    if not dados:
        raise HTTPException(400, "O arquivo enviado está vazio.")
    if len(dados) > LIMITE_BYTES:
        raise HTTPException(413, "A imagem deve ter até 10 MB.")

    # A leitura real dos bytes pelos classificadores valida se o arquivo é uma imagem.
    # Não confiamos apenas no nome ou na extensão informada pelo cliente.
    return classificar_dados(dados, modo, politica_ocr)

