/**
 * Agentes de IA no navegador (DQN, A2C e PPO): só a conta da rede neural, sem biblioteca.
 * Os pesos vêm de data/agentes.js (gerado por `python -m udicoin.agente.exportar_agentes`):
 *   window.AGENTES = { dqn: {...}, a2c: {...}, ppo: {...} }.
 * (Se só existir o antigo data/agente_dqn.js, ele vira o agente 'dqn'.)
 *
 * É a MESMA conta do Python, para os três:
 *   observação (7 números) -> Linear(7,64) -> ReLU -> Linear(64,64) -> ReLU -> Linear(64,3) -> 3 saídas
 *   ação = a de maior saída; vira uma exposição-alvo (0, 0,5 ou 1).
 *   (DQN: as saídas são notas Q. A2C/PPO: são as preferências do ator; a maior vence, como no Python.)
 * As features são idênticas às de src/udicoin/env/features.py.
 * Interface: AgenteIA.ids()  AgenteIA.pronto(id)  AgenteIA.decidir(closes, exposicao, lucro, id)  AgenteIA.autoteste(id)
 * Em toda função, `id` é opcional (padrão: o primeiro agente disponível).
 */
(function (global) {
  'use strict';

  const LOOKBACK = 20; // precisa de 21 fechamentos
  const SIGMA_REF = 0.008;
  const clip = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

  const ORDEM = ['dqn', 'a2c', 'ppo'];
  const todos = () => {
    if (global.AGENTES && typeof global.AGENTES === 'object') return global.AGENTES;
    return global.AGENTE_DQN ? { dqn: global.AGENTE_DQN } : {};
  };
  const valido = (p) => !!(p && Array.isArray(p.camadas) && p.camadas.length > 0);
  /** ids dos agentes com pesos carregados, na ordem dqn, a2c, ppo. */
  const ids = () => ORDEM.filter((k) => valido(todos()[k])).concat(Object.keys(todos()).filter((k) => !ORDEM.includes(k) && valido(todos()[k])));
  const padrao = (id) => (id && todos()[id] ? id : ids()[0]);
  const pesos = (id) => { const k = padrao(id); return k ? todos()[k] : null; };
  const pronto = (id) => (id ? valido(todos()[id]) : ids().length > 0);

  /** closes: os últimos fechamentos (usa os 21 mais recentes). Devolve as 7 features. */
  function features(closes, exposicao, lucro) {
    if (closes.length < LOOKBACK + 1) throw new Error('precisa de ' + (LOOKBACK + 1) + ' fechamentos');
    const c = closes.slice(-(LOOKBACK + 1));
    const ln = c.map(Math.log);
    const r = [];
    for (let i = 1; i < ln.length; i++) r.push(ln[i] - ln[i - 1]);
    const last = ln.length - 1;
    const media = (v) => v.reduce((s, x) => s + x, 0) / v.length;
    const m = media(r);
    const dp = Math.sqrt(media(r.map((x) => (x - m) * (x - m)))); // desvio padrão populacional (como o numpy)
    return [
      clip((ln[last] - ln[last - 1]) / SIGMA_REF, -3, 3),
      clip((ln[last] - ln[last - 5]) / (SIGMA_REF * Math.sqrt(5)), -3, 3),
      clip((ln[last] - ln[0]) / (SIGMA_REF * Math.sqrt(LOOKBACK)), -3, 3),
      clip((media(c.slice(-5)) / media(c) - 1) / 0.01, -3, 3),
      clip(dp / SIGMA_REF, 0, 3),
      clip(exposicao, 0, 1),
      clip(lucro / 0.05, -3, 3),
    ];
  }

  /** A rede: camadas lineares com ReLU entre elas. */
  function forward(x, id) {
    const camadas = pesos(id).camadas;
    let a = x;
    camadas.forEach((L, i) => {
      const out = L.b.map((b, j) => {
        const w = L.W[j];
        let s = b;
        for (let k = 0; k < w.length; k++) s += w[k] * a[k];
        return s;
      });
      a = i < camadas.length - 1 ? out.map((v) => (v > 0 ? v : 0)) : out;
    });
    return a;
  }

  /** Ativação de TODAS as camadas para uma observação: [entrada, oculta1, oculta2, saída]. Usado pela tela "Rede neural". */
  function ativacoes(x, id) {
    const camadas = pesos(id).camadas;
    const todas = [x.slice()];
    let a = x;
    camadas.forEach((L, i) => {
      const out = L.b.map((b, j) => {
        const w = L.W[j];
        let s = b;
        for (let k = 0; k < w.length; k++) s += w[k] * a[k];
        return s;
      });
      a = i < camadas.length - 1 ? out.map((v) => (v > 0 ? v : 0)) : out;
      todas.push(a);
    });
    return todas;
  }

  /** Tamanhos das camadas e número de parâmetros (pesos + vieses). */
  function info(id) {
    const c = pesos(id).camadas;
    const tamanhos = [c[0].W[0].length].concat(c.map((L) => L.b.length));
    const parametros = c.reduce((s, L) => s + L.b.length * L.W[0].length + L.b.length, 0);
    return { tamanhos, parametros };
  }

  function decidir(closes, exposicao, lucro, id) {
    const f = features(closes, exposicao, lucro);
    const notas = forward(f, id);
    let acao = 0;
    for (let i = 1; i < notas.length; i++) if (notas[i] > notas[acao]) acao = i; // empate: a primeira (como o argmax)
    return { acao, alvo: pesos(id).niveis[acao], notas, features: f };
  }

  /** Confere o JavaScript contra os vetores calculados no PyTorch. Rode no console: AgenteIA.autoteste() */
  function autoteste(id) {
    if (!pronto(id)) return { ok: false, erro: 'pesos não carregados' };
    let maxF = 0, maxN = 0, acoesIguais = true;
    for (const t of pesos(id).testes || []) {
      const f = features(t.closes, t.exposicao, t.lucro);
      f.forEach((v, i) => { maxF = Math.max(maxF, Math.abs(v - t.features[i])); });
      const n = forward(t.features, id); // usa as features do Python: isola só a rede
      n.forEach((v, i) => { maxN = Math.max(maxN, Math.abs(v - t.notas[i])); });
      const am = (v) => v.indexOf(Math.max(...v));
      if (am(n) !== am(t.notas)) acoesIguais = false;
    }
    return { ok: maxF < 1e-4 && maxN < 1e-3 && acoesIguais, dif_features: maxF, dif_notas: maxN, mesma_acao: acoesIguais };
  }

  global.AgenteIA = { LOOKBACK, ids, pronto, features, forward, ativacoes, info, decidir, autoteste, pesos, nivel: (id) => (pesos(id) ? pesos(id).nivel : null) };
})(typeof window !== 'undefined' ? window : globalThis);
