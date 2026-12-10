"""Avalia a fusão usando os pesos Keras do projeto e os dois ZIPs de imagens."""
import argparse
import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ("RG_antigo", "RG_novo", "Invalido")
CAMADAS = ("block_3_expand_relu", "block_6_expand_relu", "block_13_expand_relu")
PASTA = Path(__file__).resolve().parent


def ler_imagens(arquivos):
    imagens = {}
    for arquivo in arquivos:
        with ZipFile(arquivo) as pacote:
            for nome in pacote.namelist():
                caminho = Path(nome)
                if caminho.suffix.lower() == ".jpg" and caminho.parent.name in CLASSES:
                    dados = pacote.read(nome)
                    imagens[hashlib.sha256(dados).hexdigest()] = dados
    return imagens


def preparar(dados, lado):
    with Image.open(BytesIO(dados)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(ImageOps.pad(rgb, (lado, lado), method=Image.Resampling.LANCZOS,
                                       color=(127, 127, 127)), dtype=np.float32)


def extrair(particao, linhas, imagens, mobile, efficient, textura):
    registros = [r for r in linhas if r["divisao_corrigida"] == particao]
    y = np.array([CLASSES.index(r["label"]) for r in registros])
    m, e, t = [], [], []
    for inicio in range(0, len(registros), 2):
        dados = [imagens[r["sha256_arquivo"]] for r in registros[inicio:inicio + 2]]
        xm = np.stack([preparar(d, 640) for d in dados])
        t.extend(textura(xm / 127.5 - 1, training=False).numpy())
        if particao == "treino":
            continue
        xe = np.stack([preparar(d, 384) for d in dados])
        for rede, lote, destino in ((mobile, xm, m), (efficient, xe, e)):
            predicoes = [rede(np.rot90(lote, k, axes=(1, 2)), training=False).numpy()
                         for k in range(4)]
            destino.extend(np.stack(predicoes, axis=1))
    return np.asarray(m), np.asarray(e), np.asarray(t), y


def combinar(m, e, textura, config):
    if config["modo"] == "rotacoes":
        m, e = m.mean(axis=1), e.mean(axis=1)
    else:
        m, e = m[:, 0], e[:, 0]
    p = (1 - config["peso_e"]) * m + config["peso_e"] * e
    if config["fator"] == 0:
        return p
    q = np.clip(textura, 0.01, 0.99)
    logits = np.log(np.maximum(p, 1e-12))
    logits[:, 2] += config["fator"] * np.log(q / (1 - q))
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def avaliar(arquivos):
    imagens = ler_imagens(arquivos)
    with (PASTA / "divisao_rg_corrigida.csv").open() as f:
        linhas = list(csv.DictReader(f))
    assert set(imagens) == {r["sha256_arquivo"] for r in linhas}
    pasta_modelos = PASTA / "modelos"
    mobile = tf.keras.models.load_model(pasta_modelos / "MobileNetV2_regional_robusto.keras", compile=False)
    efficient = tf.keras.models.load_model(pasta_modelos / "EfficientNetB0.keras", compile=False)
    backbone = mobile.get_layer("mobilenetv2_1.00_224")
    pooling = [tf.keras.layers.GlobalAveragePooling2D()(backbone.get_layer(n).output) for n in CAMADAS]
    textura = tf.keras.Model(backbone.input, tf.keras.layers.Concatenate()(pooling))

    def carregar(particao):
        return extrair(particao, linhas, imagens, mobile, efficient, textura)

    _, _, xt, yt = carregar("treino")
    m, e, xv, yv = carregar("validacao")
    auxiliares = {}
    for c in (0.01, 0.1, 1):
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=1000))
        auxiliares[c] = lr.fit(xt, yt == 2)
    candidatos = []
    for modo in ("original", "rotacoes"):
        for peso_e in (0, 0.25, 0.5, 0.75, 1):
            ajustes = [(0, 0)] + [(c, f) for c in auxiliares for f in (0.25, 0.5, 1)]
            for c, fator in ajustes:
                config = dict(modo=modo, peso_e=peso_e, c=c, fator=fator)
                q = auxiliares[c].predict_proba(xv)[:, 1] if c else None
                p = combinar(m, e, q, config)
                pred = p.argmax(axis=1)
                complexidade = int(modo == "rotacoes") + int(0 < peso_e < 1) + int(c > 0)
                chave = (min(recall_score(yv, pred, average=None)), f1_score(yv, pred, average="macro"),
                         -log_loss(yv, p), -complexidade)
                candidatos.append((chave, config))
    _, config = max(candidatos, key=lambda item: item[0])
    print("Configuração selecionada na validação", json.dumps(config), flush=True)
    m, e, x, y = carregar("teste")
    q = auxiliares[config["c"]].predict_proba(x)[:, 1] if config["c"] else None
    pred = combinar(m, e, q, config).argmax(axis=1)
    print(classification_report(y, pred, target_names=CLASSES, digits=4))
    print(confusion_matrix(y, pred))
    return config, y, pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zips", type=Path, nargs=2)
    avaliar(parser.parse_args().zips)
