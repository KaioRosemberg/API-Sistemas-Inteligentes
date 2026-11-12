"""Preparação de uma imagem com as mesmas medidas do treinamento.

OCR e medidas iniciais de Criacao_Features.ipynb.
Indicadores do texto de rg_sem_ocr.py e descritores de ajuste_controlado_colab.py.
"""

import re
import statistics
import unicodedata
from difflib import SequenceMatcher
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image
from pytesseract import Output


class ImagemInvalida(ValueError):
    """O arquivo recebido não pode ser aberto como imagem."""


LIMITE_CONFIANCA_BAIXA = 40
LIMITE_CONFIANCA_ALTA = 80
LADO_QUALIDADE = 1000
LADO_MAXIMO_OCR = 2200
TIMEOUT_OCR = 60

TERMOS = ['rg', 'cnh', 'detran', 'cpf', 'documento', 'identidade',
          'nacional', 'registro', 'validade']
EXPRESSOES_CABECALHO = [
    'republica federativa do brasil', 'secretaria de seguranca publica',
    'secretaria da seguranca publica', 'secretaria de estado de seguranca',
    'instituto de identificacao', 'instituto de identificacao civil',
    'instituto geral de pericia', 'carteira de identidade',
    'estado de minas gerais', 'governo do estado',
]
EXPRESSOES_IDENTIDADE_NACIONAL = [
    'carteira de identidade nacional', 'carteira identidade nacional',
    'identidade nacional',
]


BASE36 = [
    'quantidade_palavras', 'proporcao_alfanumerica_ocr',
    'score_legibilidade_ocr', 'mediana_confianca_ocr',
    'proporcao_palavras_confianca_baixa', 'quantidade_palavras_confianca_alta',
    'ocr_sem_palavras', 'x_face_relativo', 'y_face_relativo', 'w_face_relativo',
    'h_face_relativo', 'area_face_relativa', 'tem_rosto', 'tem_qrcode',
    'cor_h_seno', 'cor_h_cosseno', 'cor_media_s', 'cor_media_v',
    'nitidez_laplaciano', 'proporcao_pixels_escuros', 'proporcao_pixels_claros',
    'contraste_cinza', 'borda_documento_detectada', 'proporcao_documento',
    'cabecalho_oficial', 'termo_identidade_nacional', 'termo_orgao_expedidor',
    'palavra_rg', 'palavra_cnh', 'palavra_detran', 'palavra_cpf',
    'palavra_documento', 'palavra_identidade', 'palavra_nacional',
    'palavra_registro', 'palavra_validade',
]


# 2. TEXTO
def normalizar_texto(texto):
    texto = unicodedata.normalize('NFKD', str(texto).lower())
    return ''.join(c for c in texto if not unicodedata.combining(c))


def tem_expressao(texto, expressao):
    partes = normalizar_texto(expressao).split()
    if not partes:
        return 0
    padrao = r'\b' + r'\s+'.join(re.escape(p) for p in partes) + r'\b'
    return int(re.search(padrao, normalizar_texto(texto)) is not None)


def tem_expressao_flexivel(texto, expressao, limite=0.84):
    texto, expressao = normalizar_texto(texto), normalizar_texto(expressao)
    if tem_expressao(texto, expressao):
        return 1
    palavras = re.findall(r'\b\w+\b', texto)
    quantidade = len(expressao.split())
    # Evita correspondencias aproximadas de siglas e expressoes curtas.
    if quantidade < 3 or len(palavras) < 2:
        return 0
    for tamanho in range(max(2, quantidade - 1), quantidade + 2):
        for inicio in range(len(palavras) - tamanho + 1):
            trecho = ' '.join(palavras[inicio:inicio + tamanho])
            if SequenceMatcher(None, expressao, trecho).ratio() >= limite:
                return 1
    return 0


# 3. OCR E ORIENTACAO
def rotacionar_imagem(imagem, graus):
    if graus == 0:
        return imagem
    codigos = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
               270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    if graus not in codigos:
        raise ValueError('Rotacao deve ser 0, 90, 180 ou 270.')
    return cv2.rotate(imagem, codigos[graus])


def preparar_imagem_ocr(cinza):
    altura, largura = cinza.shape
    escala = min(2.0, max(1.0, 1000 / min(altura, largura)))
    escala = min(escala, LADO_MAXIMO_OCR / max(altura, largura))
    if escala != 1.0:
        cinza = cv2.resize(cinza, (max(1, round(largura * escala)),
                                  max(1, round(altura * escala))),
                           interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_CUBIC)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cinza)


def resumir_confiancas(confiancas, baixa=40, alta=80):
    # Limites sao descritivos/experimentais, nao regras de invalidacao.
    n = len(confiancas)
    return {
        'score_legibilidade_ocr': statistics.mean(confiancas) if n else 0.0,
        'mediana_confianca_ocr': statistics.median(confiancas) if n else 0.0,
        'proporcao_palavras_confianca_baixa': sum(c < baixa for c in confiancas) / n if n else 0.0,
        'quantidade_palavras_confianca_alta': sum(c >= alta for c in confiancas),
        'ocr_sem_palavras': int(n == 0),
    }


def executar_ocr(cinza):
    melhor = None
    preparada = preparar_imagem_ocr(cinza)
    for graus in (0, 90, 180, 270):
        # Erro/timeout vai para o log; nao vira uma falsa imagem ilegivel.
        dados = pytesseract.image_to_data(
            rotacionar_imagem(preparada, graus), lang='por+eng',
            config='--psm 6', output_type=Output.DICT, timeout=TIMEOUT_OCR)
        textos, confiancas = [], []
        for texto, conf in zip(dados['text'], dados['conf']):
            texto = str(texto).strip()
            try:
                conf = float(conf)
            except (ValueError, TypeError):
                continue
            if texto and np.isfinite(conf) and 0 <= conf <= 100:
                textos.append(texto)
                confiancas.append(conf)
        texto = ' '.join(textos)
        norm = normalizar_texto(texto)
        resumo = resumir_confiancas(confiancas, LIMITE_CONFIANCA_BAIXA, LIMITE_CONFIANCA_ALTA)
        palavras = re.findall(r'\b\w+\b', norm)
        caracteres = [c for c in norm if not c.isspace()]
        proporcao = sum(c.isalnum() for c in caracteres) / len(caracteres) if caracteres else 0.0
        termos = sum(tem_expressao(norm, t) for t in TERMOS)
        pontuacao = (resumo['score_legibilidade_ocr'] + min(len(palavras), 50) * 0.25
                     + min(termos, 5) * 2.0 + proporcao * 5.0)
        candidato = {
            'texto_ocr': texto, 'texto_norm': norm, 'rotacao_ocr_graus': graus,
            'pontuacao_selecao_ocr': pontuacao, 'quantidade_palavras': len(palavras),
            'proporcao_alfanumerica_ocr': proporcao, **resumo,
        }
        if melhor is None or pontuacao > melhor['pontuacao_selecao_ocr']:
            melhor = candidato
    return melhor


# 4. ROSTO, QR CODE E BORDA
def detectar_rosto(cinza, cascata):
    # Limite de tamanho reduz custo e efeito de resolucoes muito diferentes.
    altura, largura = cinza.shape
    escala = min(1.0, 1600 / max(altura, largura))
    reduzida = cv2.resize(cinza, (max(1, round(largura * escala)),
                                 max(1, round(altura * escala))), interpolation=cv2.INTER_AREA)
    rostos = cascata.detectMultiScale(reduzida, scaleFactor=1.1, minNeighbors=5, minSize=(25, 25))
    if len(rostos) == 0:
        return 0, 0, 0, 0, 0
    x, y, w, h = max(rostos, key=lambda r: r[2] * r[3])
    sx, sy = largura / reduzida.shape[1], altura / reduzida.shape[0]
    return float(x * sx), float(y * sy), float(w * sx), float(h * sy), 1


def normalizar_rosto(rosto, formato):
    x, y, w, h, presente = rosto
    altura, largura = formato[:2]
    return {'x_face_relativo': x / largura, 'y_face_relativo': y / altura,
            'w_face_relativo': w / largura, 'h_face_relativo': h / altura,
            'area_face_relativa': (w * h) / (largura * altura), 'tem_rosto': presente}


def detectar_qrcode(imagem, detector):
    # Detecta estrutura visual; nao verifica autenticidade nem conteudo.
    detectado, pontos = detector.detect(imagem)
    return int(detectado and pontos is not None)


def detectar_borda_e_proporcao(cinza):
    altura, largura = cinza.shape
    escala = min(1.0, 1600 / max(altura, largura))
    reduzida = cv2.resize(cinza, (max(1, round(largura * escala)),
                                 max(1, round(altura * escala))), interpolation=cv2.INTER_AREA)
    bordas = cv2.Canny(reduzida, 50, 150)
    contornos, _ = cv2.findContours(bordas, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidatos = []
    for contorno in contornos:
        perimetro = cv2.arcLength(contorno, True)
        if perimetro <= 0:
            continue
        aprox = cv2.approxPolyDP(contorno, 0.02 * perimetro, True)
        area = abs(cv2.contourArea(aprox))
        if len(aprox) != 4 or not cv2.isContourConvex(aprox) or area < reduzida.size * 0.15:
            continue
        rw, rh = cv2.minAreaRect(aprox)[1]
        if min(rw, rh) <= 0:
            continue
        proporcao = max(rw, rh) / min(rw, rh)
        if 1 <= proporcao <= 5:
            candidatos.append((area, proporcao))
    if not candidatos:
        return 0, 0.0
    # Heuristica: um retangulo no fundo tambem pode ser escolhido.
    return 1, float(max(candidatos, key=lambda item: item[0])[1])


# 5. QUALIDADE E CORES
def extrair_qualidade(cinza):
    altura, largura = cinza.shape
    escala = LADO_QUALIDADE / max(altura, largura)
    padronizada = cv2.resize(cinza, (max(1, round(largura * escala)),
                                    max(1, round(altura * escala))),
                              interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_CUBIC)
    # Calcula antes do CLAHE: o realce nao deve mascarar qualidade original.
    return {
        'nitidez_laplaciano': float(cv2.Laplacian(padronizada, cv2.CV_64F).var()),
        'proporcao_pixels_escuros': float(np.mean(cinza <= 20)),
        'proporcao_pixels_claros': float(np.mean(cinza >= 235)),
        'contraste_cinza': float(cinza.std()),
    }


def extrair_cores(imagem):
    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
    angulo = hsv[:, :, 0].astype(np.float64) * (2 * np.pi / 180)
    saturacao = hsv[:, :, 1].astype(np.float64) / 255
    # Matiz e circular: media aritmetica pode juntar vermelhos e produzir verde.
    # Saturacao pondera para reduzir a influencia de pixels cinza/brancos.
    return {'cor_h_seno': float(np.mean(np.sin(angulo) * saturacao)),
            'cor_h_cosseno': float(np.mean(np.cos(angulo) * saturacao)),
            'cor_media_s': float(hsv[:, :, 1].mean()),
            'cor_media_v': float(hsv[:, :, 2].mean())}


def extrair_medidas_iniciais(conteudo):
    try:
        imagem = cv2.imdecode(np.frombuffer(conteudo, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as erro:
        raise ImagemInvalida("O conteúdo recebido não é uma imagem legível.") from erro
    if imagem is None or imagem.size == 0:
        raise ImagemInvalida("O conteúdo recebido não é uma imagem legível.")

    cascata = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    detector = cv2.QRCodeDetector()
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    ocr = executar_ocr(cinza)
    norm = ocr.pop('texto_norm')
    escolhida = rotacionar_imagem(cinza, ocr['rotacao_ocr_graus'])
    borda, proporcao = detectar_borda_e_proporcao(cinza)
    linha = {
        **ocr,
        **normalizar_rosto(detectar_rosto(escolhida, cascata), escolhida.shape),
        'tem_qrcode': detectar_qrcode(rotacionar_imagem(imagem, ocr['rotacao_ocr_graus']), detector),
        **extrair_cores(imagem), **extrair_qualidade(cinza),
        'borda_documento_detectada': borda, 'proporcao_documento': proporcao,
        'cabecalho_oficial': int(any(tem_expressao_flexivel(norm, e) for e in EXPRESSOES_CABECALHO)),
        'termo_identidade_nacional': int(any(tem_expressao_flexivel(norm, e) for e in EXPRESSOES_IDENTIDADE_NACIONAL)),
        'termo_orgao_expedidor': tem_expressao(norm, 'orgao expedidor'),
        **{f'palavra_{termo}': tem_expressao(norm, termo) for termo in TERMOS},
    }
    return linha


TITULOS_IDENTIDADE = ['carteira de identidade', 'carteira identidade', 'carteira de identidade nacional', 'cedula de identidade', 'documento de identidade']

ROTULOS_ORGAO = ['orgao expedidor', 'orgao emissor', 'autoridade emissora', 'issuing authority']

NOMES_SECRETARIA = ['secretaria de estado da seguranca publica', 'secretaria de estado de seguranca publica', 'secretaria de seguranca publica', 'secretaria da seguranca publica', 'secretaria de estado da seguranca', 'secretaria de seguranca e defesa social', 'secretaria de defesa social', 'secretaria da defesa social']

NOMES_INSTITUTO = ['instituto de identificacao', 'instituto de identificacao civil', 'instituto geral de pericias', 'instituto geral de pericia']

OUTROS_ORGAOS = ['policia civil', 'policia cientifica', 'departamento de identificacao', 'diretoria de identificacao civil']

EXPRESSOES_ADICIONAIS = {'ocr_registro_geral': ['registro geral'], 'ocr_nome_social': ['nome social', 'social name'], 'ocr_filiacao': ['filiacao', 'filiation'], 'ocr_naturalidade': ['naturalidade'], 'ocr_nacionalidade': ['nacionalidade', 'nationality'], 'ocr_campo_sexo': ['sexo', 'sex'], 'ocr_data_nascimento': ['data de nascimento', 'date of birth'], 'ocr_data_validade': ['data de validade', 'date of expiry'], 'ocr_personal_number': ['personal number'], 'ocr_habilitacao': ['habilitacao'], 'ocr_permissao': ['permissao'], 'ocr_condutor': ['condutor'], 'ocr_categoria': ['categoria'], 'ocr_carteira_habilitacao': ['carteira nacional de habilitacao'], 'ocr_cadastro_pessoas_fisicas': ['cadastro de pessoas fisicas'], 'ocr_receita_federal': ['receita federal'], 'ocr_ministerio_fazenda': ['ministerio da fazenda']}

def normalizar_texto_features(texto):
    texto = unicodedata.normalize('NFKD', str(texto).lower())
    texto = ''.join((c for c in texto if not unicodedata.combining(c)))
    return re.sub('[^a-z0-9]+', ' ', texto).strip()

def tem_expressao_features(texto, expressao):
    partes = normalizar_texto_features(expressao).split()
    return bool(partes and re.search('\\b' + '\\s+'.join(map(re.escape, partes)) + '\\b', texto))

def detectar_grupo_textual(texto, expressoes, flexivel=False):
    if any((tem_expressao_features(texto, e) for e in expressoes)):
        return 1
    if flexivel:
        palavras = texto.split()
        for expressao in expressoes:
            partes = normalizar_texto_features(expressao).split()
            if len(partes) < 3:
                continue
            ancoras = set(partes) - {'de', 'da', 'do', 'das', 'dos', 'e'}
            for tamanho in range(max(2, len(partes) - 1), len(partes) + 2):
                for inicio in range(len(palavras) - tamanho + 1):
                    trecho = palavras[inicio:inicio + tamanho]
                    if ancoras.intersection(trecho) and SequenceMatcher(None, ' '.join(partes), ' '.join(trecho)).ratio() >= 0.9:
                        return 1
    return 0

def extrair_features_textuais(texto):
    texto = normalizar_texto_features(texto)
    titulo = detectar_grupo_textual(texto, TITULOS_IDENTIDADE, True)
    rotulo = detectar_grupo_textual(texto, ROTULOS_ORGAO)
    secretaria = detectar_grupo_textual(texto, NOMES_SECRETARIA, True)
    instituto = detectar_grupo_textual(texto, NOMES_INSTITUTO, True)
    policia = detectar_grupo_textual(texto, OUTROS_ORGAOS, True)
    ufs = 'ac|al|ap|am|ba|ce|df|es|go|ma|mt|ms|mg|pa|pb|pr|pe|pi|rj|rn|rs|ro|rr|sc|sp|se|to'
    sigla = int(bool(re.search('\\b(?:ssp(?:\\s*(?:' + ufs + '))?|s\\s+s\\s+p|iirgd|igp|iipr|sds)\\b', texto)))
    sinais = {'texto_titulo_identidade_exato': detectar_grupo_textual(texto, TITULOS_IDENTIDADE), 'texto_titulo_identidade_flexivel': titulo, 'texto_rotulo_orgao_expedidor': rotulo, 'texto_secretaria_seguranca': secretaria, 'texto_instituto_identificacao': instituto, 'texto_policia_civil_cientifica': policia, 'texto_sigla_orgao_identificacao': sigla, 'texto_qtd_sinais_identidade': sum([titulo, rotulo, secretaria, instituto, policia, sigla]), 'texto_titulo_e_orgao': int(titulo and any([rotulo, secretaria, instituto, policia, sigla]))}
    for coluna, expressoes in EXPRESSOES_ADICIONAIS.items():
        sinais[coluna] = detectar_grupo_textual(texto, expressoes)
    return sinais


def normalizar_ocr(texto):
    texto = unicodedata.normalize('NFKD', str(texto).lower())
    texto = ''.join(c for c in texto if not unicodedata.combining(c))
    # Remove numeros individuais, como identificadores e datas.
    texto = re.sub(r'\d+', ' numero ', texto)
    texto = re.sub(r'[^a-z]+', ' ', texto).strip()
    return texto or 'ocrvazio'


PALAVRAS_GUIA = [
    'carteira', 'identidade', 'nacional', 'registro', 'geral', 'filiacao',
    'naturalidade', 'nacionalidade', 'nascimento', 'assinatura', 'titular',
    'expedidor', 'emissor', 'secretaria', 'seguranca', 'publica', 'instituto',
    'identificacao', 'republica', 'federativa', 'brasil', 'habilitacao',
    'permissao', 'condutor', 'categoria', 'receita', 'federal', 'validade',
    'orgao', 'documento',
]


def sinais_lexicais(texto):
    original = str(texto)
    normal = unicodedata.normalize('NFKD', original.lower())
    normal = ''.join(c for c in normal if not unicodedata.combining(c))
    tokens = re.findall(r'\b\w+\b', normal)
    palavras = sorted(set(re.findall(r'\b[a-z]{3,}\b', normal)))
    n = max(len(original), 1)
    total = max(len(tokens), 1)
    saida = {
        'lex_proporcao_digitos': sum(c.isdigit() for c in original) / n,
        'lex_proporcao_letras': sum(c.isalpha() for c in original) / n,
        'lex_proporcao_simbolos': sum(not c.isalnum() and not c.isspace() for c in original) / n,
        'lex_proporcao_tokens_curtos': sum(len(t) <= 2 for t in tokens) / total,
        'lex_proporcao_tokens_mistos': sum(any(c.isdigit() for c in t) and any(c.isalpha() for c in t) for t in tokens) / total,
        'lex_comprimento_medio_tokens': float(np.mean([len(t) for t in tokens])) if tokens else 0.,
        'lex_diversidade_tokens': len(set(tokens)) / total,
        'lex_quantidade_grupos_numericos': len(re.findall(r'\d{2,}', normal)),
    }
    for guia in PALAVRAS_GUIA:
        parecidas = [p for p in palavras if .65 * len(guia) <= len(p) <= 1.5 * len(guia)]
        saida[f'lex_sim_{guia}'] = max(
            (SequenceMatcher(None, guia, p).ratio() for p in parecidas), default=0.)
    return saida


def extrair_descritores_visuais(caminho, rotacao=0):
    """Reproduz as 272 medidas do CSV em uma futura imagem, sem executar OCR."""
    from PIL import Image, ImageOps
    with Image.open(caminho) as original:
        imagem = ImageOps.exif_transpose(original).convert('RGB')
        if int(rotacao) % 360:
            imagem = imagem.rotate(-int(rotacao), expand=True)
        rgb = np.asarray(imagem.resize((160, 160), Image.Resampling.BILINEAR), dtype=float) / 255.
    cinza = rgb @ np.array([.299, .587, .114])
    gy, gx = np.gradient(cinza)
    magnitude = np.hypot(gx, gy)
    angulo = np.mod(np.arctan2(gy, gx), np.pi)
    laplace = (-4 * cinza + np.roll(cinza, 1, 0) + np.roll(cinza, -1, 0)
               + np.roll(cinza, 1, 1) + np.roll(cinza, -1, 1))
    saida = {}
    for l in range(4):
        for c in range(4):
            sy, sx = slice(40*l,40*(l+1)), slice(40*c,40*(c+1))
            pixel, gray = rgb[sy,sx], cinza[sy,sx]
            prefixo = f'visual_l{l}_c{c}_'
            for nome, valor in zip(['r','g','b'], pixel.mean(axis=(0,1))):
                saida[prefixo + nome] = float(valor)
            saida[prefixo + 'contraste'] = float(gray.std())
            saida[prefixo + 'gradiente'] = float(magnitude[sy,sx].mean())
            saida[prefixo + 'escuro'] = float((gray < .2).mean())
            saida[prefixo + 'claro'] = float((gray > .85).mean())
            saida[prefixo + 'laplaciano'] = float(laplace[sy,sx][1:-1,1:-1].var())
            hist, _ = np.histogram(angulo[sy,sx], bins=9, range=(0,np.pi), weights=magnitude[sy,sx])
            hist = hist / np.sqrt(np.dot(hist,hist) + 1e-8)
            for i, valor in enumerate(hist):
                saida[prefixo + f'orientacao{i}'] = float(valor)
    return saida


def preparar_entrada(conteudo, colunas):
    """Gera uma linha com as colunas e a ordem esperadas pelo modelo salvo."""
    medidas = extrair_medidas_iniciais(conteudo)
    texto_ocr = medidas["texto_ocr"]
    rotacao = medidas["rotacao_ocr_graus"]

    try:
        descritores = extrair_descritores_visuais(BytesIO(conteudo), rotacao)
    except (OSError, ValueError, Image.DecompressionBombError) as erro:
        raise ImagemInvalida("O conteúdo recebido não é uma imagem legível.") from erro

    linha = {
        **{nome: medidas[nome] for nome in BASE36},
        **extrair_features_textuais(texto_ocr),
        **sinais_lexicais(texto_ocr),
        "texto_modelo": normalizar_ocr(texto_ocr),
        **descritores,
    }
    return pd.DataFrame([{nome: linha[nome] for nome in colunas}])
