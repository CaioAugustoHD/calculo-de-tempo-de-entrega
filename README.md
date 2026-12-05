# Previsão de tempo de entrega — TensorFlow.js

Duas redes neurais aprendem com o histórico de pedidos (`pedidos_pizza_faixas.csv`):

- **Regressão**: prevê o tempo de entrega em minutos.
- **Classificação**: prevê a faixa de entrega (10-20, 20-30, ...).

As duas usam a mesma divisão treino/validação e são comparadas lado a lado.

## Como rodar

Precisa de Node.js instalado.

```
npm install
npm start
```

Abra `http://localhost:3000` e carregue o arquivo `pedidos_pizza_faixas.csv`.

> Abrir o `index.html` direto (duplo clique, `file://`) **não funciona**: o treino roda num
> Web Worker e o código usa módulos ES (`import`), e o navegador bloqueia os dois fora de um servidor.
> O TensorFlow.js é baixado da CDN, então é preciso estar conectado à internet.

## Estrutura

| Arquivo | Papel |
|---|---|
| `src/main.js` | Estado da página, botões, orquestração |
| `src/data.js` | Ler o CSV, faixas, divisão estratificada 80/20 |
| `src/preprocess.js` | Normalização min-max e one-hot (usado pela página e pelo worker) |
| `src/models.js` | Arquitetura das duas redes |
| `src/trainingWorker.js` | Web Worker: tensores, treino e previsão (o único lugar com TensorFlow) |
| `src/workerClient.js` | Transforma as mensagens do worker em `Promise` |
| `src/metrics.js` | MAE, matriz de confusão, accuracy |
| `src/ui.js` | Tabelas e gráficos (tfjs-vis) |
| `src/config.js` | Hiperparâmetros e constantes |
