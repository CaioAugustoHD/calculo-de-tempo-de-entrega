// =====================================================================
//  Cliente do worker: transforma postMessage em funções que devolvem Promise
// =====================================================================
//  Sem isto, a página teria de casar "resposta que chegou" com "pedido
//  que fiz" na mão. Cada chamada ganha um id; quando a resposta com o
//  mesmo id chega, a Promise correspondente é resolvida.
//
//    const { numTensors } = await client.call('train', { kind: 'reg' }, onEpoch);
// =====================================================================

export function createWorkerClient(url) {
  const worker = new Worker(url, { type: 'module' });
  const pending = new Map(); // id → { resolve, reject, onEpoch }
  let nextId = 1;
  let fatalError = null;

  worker.onmessage = ({ data }) => {
    const entry = pending.get(data.id);
    if (!entry) return;

    if (data.type === 'epoch') {
      entry.onEpoch?.(data.epoch, data.logs);
      return;
    }
    pending.delete(data.id);
    if (data.ok) entry.resolve(data.result);
    else entry.reject(new Error(data.error));
  };

  // Erro ao carregar o próprio worker (ex.: sem internet para baixar o
  // TensorFlow.js, ou página aberta via file://). Nenhuma chamada vai
  // ser respondida, então todas falham com uma mensagem clara.
  worker.onerror = (event) => {
    event.preventDefault();
    fatalError = new Error(
      'O worker do TensorFlow não carregou. Rode com "npm start" (não abra o ' +
      'index.html direto) e verifique a conexão com a CDN.'
    );
    for (const entry of pending.values()) entry.reject(fatalError);
    pending.clear();
  };

  function call(type, payload = {}, onEpoch = null) {
    if (fatalError) return Promise.reject(fatalError);
    return new Promise((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject, onEpoch });
      worker.postMessage({ id, type, payload });
    });
  }

  return { call };
}
