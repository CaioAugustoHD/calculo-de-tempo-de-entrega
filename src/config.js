// =====================================================================
//  Configuração compartilhada entre a página (main.js) e o worker
// =====================================================================

// Categorias aceitas para o clima. A ordem define a posição no one-hot.
export const WEATHER_CATEGORIES = ['noite_limpa', 'chuva'];

// Número de entradas da rede: [sabores, distancia, clima_noite_limpa, clima_chuva]
// Repare: tempo_entrega_min NÃO entra. Na classificação ele entregaria a
// resposta (a faixa é só o tempo agrupado) — isso seria vazamento de dados.
export const N_FEATURES = 4;

// Hiperparâmetros do treino (valores que NÓS escolhemos, não a rede).
// Os dois modelos usam os mesmos, para a comparação ser justa.
export const EPOCHS = 150;          // quantas vezes a rede vê o conjunto de treino inteiro
export const BATCH_SIZE = 32;       // quantos exemplos por ajuste de pesos
export const LEARNING_RATE = 0.01;  // tamanho do "passo" de cada ajuste
export const TRAIN_RATIO = 0.8;     // 80% treino / 20% validação

// Faixas com menos exemplos que isto na validação recebem um aviso:
// a accuracy delas oscila muito de um sorteio para outro.
export const SMALL_BAND_WARNING = 5;

// Mínimo de pedidos válidos para permitir o treino.
export const MIN_ROWS = 10;

// Curva de previsão em lote (seção 5): a grade vai de 0 km até
// CURVE_OVERSHOOT × (maior distância do treino), de propósito além do
// intervalo de treino, para mostrar o que acontece fora dele.
export const CURVE_STEP_KM = 0.1;
export const CURVE_OVERSHOOT = 1.25;
