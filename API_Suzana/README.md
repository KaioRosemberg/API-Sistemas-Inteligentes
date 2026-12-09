# API de leitura e classificação de documentos

Projeto da disciplina de Introdução a Sistemas Inteligentes, IFNMG — Campus Almenara. O serviço classifica imagens de documentos em três classes: `RG_antigo`, `RG_novo` e `Invalido`, conforme os critérios de tipo e legibilidade do dataset.

## Modelos integrados

- **Texto:** pipeline da primeira etapa, com Tesseract OCR, extração das características textuais e visuais existentes e Árvore de Decisão (`1_ArvoreDecisao.joblib`).
- **Imagem:** MobileNetV2 regional com transferência de aprendizado, fine-tuning e rotações no treino. A imagem é convertida para RGB, recebe a correção EXIF e é redimensionada para 640 × 640, preservando a proporção com preenchimento cinza. A normalização de pixels está incorporada ao modelo.
- **Ambos:** executa os dois pipelines sobre a mesma imagem e retorna as previsões separadamente.

O modelo de visão foi convertido do arquivo treinado `MobileNetV2_regional_robusto.keras` para `MobileNetV2_regional_robusto.tflite`, sem quantização. O interpretador LiteRT permite executar o modelo em CPU no ambiente Docker. A conversão preservou as classes previstas nas 43 imagens de validação e 59 de teste utilizadas na conferência.

O notebook registrou acurácia de 94,92% para o MobileNetV2 selecionado no teste, com recalls de 95,45% para RG antigo, 100% para RG novo e 88,89% para inválido. A meta de recall de 90% em todas as classes ficou pendente na classe inválida. Os testes posteriores estão documentados no notebook como exploratórios.

## Como executar

Requisitos: Python 3.12, Tesseract OCR, bibliotecas de `1_requirements.txt` e os arquivos de modelo e idiomas incluídos nesta pasta. O Dockerfile instala o Tesseract e as dependências automaticamente.

A partir da pasta `API_Suzana`:

```bash
docker build -t api-suzana .
docker run --rm -p 10000:10000 api-suzana
```

A documentação interativa fica em `http://localhost:10000/docs`.

Para executar sem Docker, instale o Tesseract e utilize:

```bash
python -m pip install -r 1_requirements.txt
python -m uvicorn 1_servidor_api_imagem:app --host 0.0.0.0 --port 10000
```

Em instalações não convencionais do Tesseract, defina a variável de ambiente `TESSERACT_CMD` com o caminho do executável.

## Endpoints

### POST /ler-imagem

Recebe `fonte` (URL pública HTTP/HTTPS ou imagem em Base64) e retorna as dimensões e a imagem em Base64. A API limita o conteúdo recebido a 10 MB.

### POST /predict

Recebe `fonte` e o campo opcional `modo`. Os valores permitidos são `texto`, `imagem` e `ambos`. O padrão é `texto`, preservando a chamada da primeira etapa.

Exemplo de execução apenas por imagem:

```json
{
  "fonte": "https://www.python.org/static/community_logos/python-logo.png",
  "modo": "imagem"
}
```

Exemplo do formato de resposta para os modos individuais (valores ilustrativos):

```json
{
  "doc": "Invalido",
  "confidence": 0.96
}
```

Para executar ambos:

```json
{
  "fonte": "https://www.python.org/static/community_logos/python-logo.png",
  "modo": "ambos"
}
```

Exemplo do formato de resposta (valores ilustrativos):

```json
{
  "texto": {
    "doc": "Invalido",
    "confidence": 0.92
  },
  "imagem": {
    "doc": "Invalido",
    "confidence": 0.96
  }
}
```

A confiança é a pontuação do modelo para sua classe escolhida. As pontuações dos dois modelos não são combinadas. Uma imagem pode receber classificações diferentes pelos dois métodos.

Também é possível enviar um campo `fonte` contendo uma imagem em Base64, incluindo o prefixo `data:image/...;base64,`. As URLs utilizadas devem apontar para endereços públicos. Um modo inválido é rejeitado pela validação de entrada da API.

## Publicação no Render

O serviço existente utiliza o Dockerfile da pasta `API_Suzana`. Atualize os arquivos desta pasta no repositório GitHub e faça o deploy da nova versão do serviço. O endpoint `/docs` apresenta os três modos de execução. O interpretador de imagem é carregado sob demanda.

## Reprodução do modelo de inferência

No ambiente de treinamento (TensorFlow), execute:

```bash
python converter_modelo_imagem.py MobileNetV2_regional_robusto.keras
```

O modelo original em formato Keras, o notebook de treinamento, a divisão corrigida do dataset e os resultados do Grad-CAM compõem a documentação acadêmica. O arquivo TFLite é utilizado exclusivamente como formato de inferência da API.
