/**
 * Tela "Resultados": os gráficos mais relevantes dos experimentos feitos no Python, com uma explicação curta.
 * Os números são FIXOS (copiados dos resumos impressos pelos scripts comparar_algoritmos.py e comparar_entradas.py),
 * todos em validação, no mercado com tendência 5× (exceto onde está escrito 1×), A2C/PPO com 5 sementes de treino.
 * Usa só Chart.js. Os gráficos são criados na primeira vez que a tela aparece (canvas escondido não mede tamanho).
 */
(function (global) {
  'use strict';

  const $ = (s, r = document) => r.querySelector(s);
  const pct = new Intl.NumberFormat('pt-BR', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const sinal = (v) => (v >= 0 ? '+' : '−') + pct.format(Math.abs(v)) + '%';

  const COR = {
    dqn: '#b388ff', a2c: '#ffb74d', ppo: '#4dd0e1', cinza: '#8491a3', verde: '#00e676', verm: '#ff4545',
    a2cCont: '#ffb74d99', ppoCont: '#4dd0e199',
  };

  /* ── dados ────────────────────────────────────────────────────── */
  // [rótulo, média, desvio entre sementes, cor]
  const ALGORITMOS = [
    ['DQN', 11.59, 10.07, COR.dqn],
    ['A2C\n3 ações', 25.16, 0.93, COR.a2c],
    ['PPO\n3 ações', 23.30, 1.96, COR.ppo],
    ['A2C\ncontínuo', 18.64, 0.65, COR.a2cCont],
    ['PPO\ncontínuo', 19.50, 2.72, COR.ppoCont],
  ];
  // TESTE FINAL (2023+, 200 episódios, 5 treinos por algoritmo): [rótulo, média das sementes, desvio entre sementes, cor]
  const TESTE = [
    ['DQN', 15.42, 11.82, COR.dqn],
    ['A2C\n3 ações', 30.75, 0.34, COR.a2c],
    ['PPO\n3 ações', 28.38, 2.86, COR.ppo],
    ['A2C\ncontínuo', 23.79, 0.38, COR.a2cCont],
    ['PPO\ncontínuo', 24.10, 2.81, COR.ppoCont],
  ];
  const BH_TESTE = 6.42;
  const BH = 2.0; // comprar e segurar nas mesmas condições: ≈ +2%

  const X_CURVA = [256, 504, 752, 1000, 1256, 1504, 1752, 2000, 2256, 2504, 2752, 3000];
  const CURVAS = {
    'A2C · 3 ações': { cor: COR.a2c, dash: [], v: [18.92, 24.49, 27.26, 27.47, 27.29, 27.12, 27.91, 28.08, 28.26, 28.01, 28.19, 28.15] },
    'PPO · 3 ações': { cor: COR.ppo, dash: [], v: [25.35, 27.43, 26.45, 26.26, 26.27, 26.51, 26.84, 28.37, 27.12, 27.10, 26.05, 26.69] },
    'A2C · contínuo': { cor: COR.a2c, dash: [6, 4], v: [3.87, 8.00, 12.19, 15.15, 17.37, 18.19, 18.77, 19.39, 20.00, 20.33, 20.74, 21.04] },
    'PPO · contínuo': { cor: COR.ppo, dash: [6, 4], v: [17.34, 19.77, 19.57, 20.78, 22.84, 22.84, 22.16, 21.56, 21.55, 22.57, 22.39, 21.94] },
  };

  const ENTRADAS = [
    ['Só a conta\n(2 · sem preço)', 1.22, 0.71, COR.cinza],
    ['Conta +\nret. 20d (3)', 19.34, 0.14, '#c8a165'],
    ['Estilo FinRL\nRSI+MACD (4)', 17.24, 3.59, '#2a9d8f'],
    ['ret. 1d + 5d\n(2)', 24.45, 0.23, COR.verde],
    ['ret. 1d, 5d, 20d\n(3)', 25.48, 0.28, COR.verde],
    ['Nossas 7\n(7)', 24.78, 0.33, COR.a2c],
    ['7 + RSI\n+ MACD (9)', 25.13, 1.16, '#457b9d'],
    ['7 + 40d\ne 60d (9)', 24.90, 0.76, '#8e6bbf'],
  ];

  const TETO = {
    rotulos: ['Como é hoje\n(7 entradas)', 'Vê também o\ndesvio do preço', 'Vê o regime\ndo mercado'],
    a2c: [24.07, 23.54, 31.96],
    ppo: [23.30, 23.71, 37.27],
  };

  /* ── gráficos ─────────────────────────────────────────────────── */
  /** Barras de erro (desvio entre sementes). opt: { erros:[], horizontal:bool } */
  const barraErro = {
    id: 'barraErro',
    afterDatasetsDraw(chart, _a, opt) {
      if (!opt || !opt.erros) return;
      const { ctx } = chart, meta = chart.getDatasetMeta(0), h = !!opt.horizontal;
      const eixo = h ? chart.scales.x : chart.scales.y;
      ctx.save(); ctx.strokeStyle = '#e5e7eb'; ctx.lineWidth = 1.4;
      meta.data.forEach((bar, i) => {
        const e = opt.erros[i]; if (!e) return;
        const v = chart.data.datasets[0].data[i];
        const p1 = eixo.getPixelForValue(v - e), p2 = eixo.getPixelForValue(v + e);
        ctx.beginPath();
        if (h) { const y = bar.y; ctx.moveTo(p1, y); ctx.lineTo(p2, y); ctx.moveTo(p1, y - 4); ctx.lineTo(p1, y + 4); ctx.moveTo(p2, y - 4); ctx.lineTo(p2, y + 4); }
        else { const x = bar.x; ctx.moveTo(x, p1); ctx.lineTo(x, p2); ctx.moveTo(x - 5, p1); ctx.lineTo(x + 5, p1); ctx.moveTo(x - 5, p2); ctx.lineTo(x + 5, p2); }
        ctx.stroke();
      });
      ctx.restore();
    },
  };

  /** Escreve o valor de cada barra (acima, ou à direita no gráfico horizontal), depois das barras de erro. */
  const rotuloValor = {
    id: 'rotuloValor',
    afterDatasetsDraw(chart, _a, opt) {
      if (!opt || !opt.ativo) return;
      const { ctx } = chart, h = !!opt.horizontal, erros = opt.erros || [];
      ctx.save(); ctx.fillStyle = '#e5e7eb'; ctx.font = '600 11px "JetBrains Mono", monospace';
      chart.data.datasets.forEach((ds, di) => {
        if (ds.type === 'line') return;
        chart.getDatasetMeta(di).data.forEach((bar, i) => {
          const v = ds.data[i]; const e = di === 0 ? (erros[i] || 0) : 0;
          if (h) { ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(sinal(v), chart.scales.x.getPixelForValue(v + e) + 8, bar.y); }
          else { ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText(sinal(v), bar.x, chart.scales.y.getPixelForValue(v + e) - 4); }
        });
      });
      ctx.restore();
    },
  };

  /** Linha tracejada de referência (ex.: comprar e segurar), atravessando o gráfico todo. */
  const linhaRef = {
    id: 'linhaRef',
    afterDatasetsDraw(chart, _a, opt) {
      if (!opt || opt.valor == null) return;
      const { ctx, chartArea: A } = chart, h = !!opt.horizontal;
      ctx.save(); ctx.strokeStyle = '#8491a3'; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.3; ctx.beginPath();
      if (h) { const x = chart.scales.x.getPixelForValue(opt.valor); ctx.moveTo(x, A.top); ctx.lineTo(x, A.bottom); }
      else { const y = chart.scales.y.getPixelForValue(opt.valor); ctx.moveTo(A.left, y); ctx.lineTo(A.right, y); }
      ctx.stroke();
      // legenda da linha, acima do gráfico, à direita
      const x1 = A.right - 150, y = A.top - 11;
      ctx.beginPath(); ctx.moveTo(x1 - 22, y); ctx.lineTo(x1 - 4, y); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = '#8491a3'; ctx.font = '10px Inter, system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      ctx.fillText(opt.rotulo, x1, y);
      ctx.restore();
    },
  };

  const base = (extra = {}) => ({
    responsive: true, maintainAspectRatio: false, animation: false,
    layout: { padding: { top: 14 } },
    scales: {
      x: { ticks: { color: '#8491a3', maxRotation: 0, autoSkip: false, font: { size: 10 } }, grid: { display: false }, border: { color: '#1F2933' } },
      y: { ticks: { color: '#8491a3', callback: (v) => v + '%' }, grid: { color: '#141a20' }, border: { color: '#1F2933' } },
    },
    ...extra,
  });
  const tooltip = { backgroundColor: '#0B0B0B', borderColor: '#1F2933', borderWidth: 1, titleColor: '#E5E7EB', bodyColor: '#E5E7EB' };
  const quebra = (s) => s.split('\n');

  function barras(id, dados, bh, bhRotulo, horizontal = false) {
    const rot = dados.map((d) => (horizontal ? d[0].replace('\n', ' ') : quebra(d[0])));
    const val = { ticks: { color: '#8491a3', callback: (v) => v + '%' }, grid: { color: '#141a20' }, border: { color: '#1F2933' } };
    const cat = { ticks: { color: '#8491a3', maxRotation: 0, autoSkip: false, font: { size: 10 } }, grid: { display: false }, border: { color: '#1F2933' } };
    return new global.Chart($(id), {
      type: 'bar',
      data: { labels: rot, datasets: [{ label: 'Retorno médio', data: dados.map((d) => d[1]), backgroundColor: dados.map((d) => d[3]), borderRadius: 4 }] },
      options: base({
        indexAxis: horizontal ? 'y' : 'x',
        layout: { padding: { top: 22, right: horizontal ? 64 : 4 } },
        scales: horizontal ? { x: { ...val, min: 0, max: 30 }, y: cat } : { x: cat, y: { ...val, min: 0, suggestedMax: 30 } },
        plugins: {
          legend: { display: false },
          tooltip: { ...tooltip, callbacks: {
            title: (it) => String(it[0].label).replace(/,/g, ' '),
            label: (c) => ` ${sinal(c.parsed[horizontal ? 'x' : 'y'])}  (± ${pct.format(dados[c.dataIndex][2])} entre sementes)`,
          } },
          barraErro: { erros: dados.map((d) => d[2]), horizontal },
          rotuloValor: { ativo: true, erros: dados.map((d) => d[2]), horizontal },
          linhaRef: { valor: bh, rotulo: bhRotulo, horizontal },
        },
      }),
      plugins: [barraErro, rotuloValor, linhaRef],
    });
  }

  /** Barras agrupadas (2 séries), com o valor escrito em cada uma. */
  function agrupadas(id, rotulos, series, extra = {}) {
    return new global.Chart($(id), {
      type: 'bar',
      data: { labels: rotulos.map(quebra), datasets: series.map((s) => ({ label: s[0], data: s[1], backgroundColor: s[2], borderRadius: 4 })) },
      options: base({
        layout: { padding: { top: 22 } },
        scales: { x: { ticks: { color: '#8491a3', maxRotation: 0, autoSkip: false, font: { size: 10 } }, grid: { display: false }, border: { color: '#1F2933' } },
                  y: { min: 0, ticks: { color: '#8491a3', callback: (v) => v + '%' }, grid: { color: '#141a20' }, border: { color: '#1F2933' } } },
        plugins: { legend: { labels: { color: '#8491a3', boxWidth: 14 } }, tooltip: { ...tooltip, callbacks: { label: (c) => ` ${c.dataset.label}: ${sinal(c.parsed.y)}` } }, rotuloValor: { ativo: true }, ...extra },
      }),
      plugins: [rotuloValor],
    });
  }

  function curvas() {
    return new global.Chart($('#res-curva'), {
      type: 'line',
      data: {
        labels: X_CURVA.map(String),
        datasets: Object.entries(CURVAS).map(([nome, c]) => ({ label: nome, data: c.v, borderColor: c.cor, borderDash: c.dash, borderWidth: 2.2, pointRadius: 0, pointHoverRadius: 4, tension: 0.2 })),
      },
      options: base({
        interaction: { mode: 'index', intersect: false },
        plugins: { legend: { labels: { color: '#8491a3', boxWidth: 16 } }, tooltip: { ...tooltip, callbacks: { label: (c) => ` ${c.dataset.label}: ${sinal(c.parsed.y)}` } } },
        scales: {
          x: { title: { display: true, text: 'episódios de treino', color: '#8491a3' }, ticks: { color: '#8491a3', maxTicksLimit: 7 }, grid: { color: '#141a20' }, border: { color: '#1F2933' } },
          y: { min: 0, ticks: { color: '#8491a3', callback: (v) => v + '%' }, grid: { color: '#141a20' }, border: { color: '#1F2933' } },
        },
      }),
    });
  }

  function teto() {
    return agrupadas('#res-teto', TETO.rotulos, [['A2C (3 ações)', TETO.a2c, COR.a2c], ['PPO (3 ações)', TETO.ppo, COR.ppo]]);
  }

  /* ── página ───────────────────────────────────────────────────── */
  function painel(titulo, texto, canvasId, nota) {
    const altura = canvasId === 'res-ent' ? '24rem' : '18rem';
    return `<div class="panel p-4 min-w-0">
      <h3 class="text-sm font-semibold">${titulo}</h3>
      <p class="text-xs text-mute mt-1">${texto}</p>
      <div class="mt-3" style="height:${altura}"><canvas id="${canvasId}"></canvas></div>
      <p class="text-[11px] text-mute mt-3"><span class="text-ink font-medium">Como ler.</span> ${nota}</p>
    </div>`;
  }

  function tile(valor, rotulo, cor) {
    return `<div class="rounded-lg border border-line bg-[#0F1417] p-3"><div class="num text-xl font-semibold ${cor}">${valor}</div><div class="text-[11px] text-mute mt-1">${rotulo}</div></div>`;
  }

  function montar() {
    const el = $('#view-resultados');
    el.innerHTML = `
      <div class="panel p-4">
        <h2 class="text-base font-semibold">Resultados dos experimentos</h2>
        <p class="text-xs text-mute mt-1 max-w-3xl">Tudo foi treinado do zero no Python, em simulação, e medido em episódios de <b>validação</b> que o agente nunca viu (252 dias úteis, capital de R$ 10.000).
          Salvo onde indicado, o mercado tem <b>tendência 5×</b> (reforçada) e cada resultado é a <b>média de 5 treinos</b> com sementes diferentes. Não é recomendação de investimento.</p>
      </div>

      <div class="grid grid-cols-1 xl:grid-cols-2 gap-4">
        ${painel('1 · DQN, A2C e PPO com várias sementes',
          'Cada algoritmo treinou 5 vezes do zero. A barra é a média, e o traço branco mostra o quanto o resultado varia entre os treinos.',
          'res-alg',
          'O A2C de 3 ações foi o melhor e o mais estável (variação de ±0,9). O DQN variou muito: um treino foi bem e outro quase não aprendeu. A exposição contínua (barras claras) ficou abaixo das 3 ações. A linha tracejada é comprar e segurar (≈ +2%).')}
        ${painel('2 · Aprendizado: PPO × A2C',
          'Retorno na validação ao longo do treino (média de 5 sementes). Linha cheia: 3 ações. Tracejada: exposição contínua.',
          'res-curva',
          'O PPO aprende mais rápido no começo porque reaproveita cada lote de experiência. O A2C o alcança por volta de 750 episódios, e no fim os dois terminam parecidos. Com exposição contínua, o A2C ainda sobe devagar.')}
        ${painel('3 · O que atrapalha: a ação ou o algoritmo?',
          'Testamos as quatro combinações com a mesma taxa de aprendizado. Trocar A2C por PPO quase não muda o resultado; trocar 3 ações por exposição contínua custa uns 4 a 5 pontos.',
          'res-2x2',
          'Os agentes de 3 ações aprenderam sozinhos a operar em liga/desliga (0% ou 100% quase todos os dias). Neste mercado de tendência forte, posições parciais renderam menos.')}
        ${painel('4 · Quanta informação o agente precisa?',
          'Mesmo agente (A2C, 3 ações), mudando só o que ele enxerga. Entre parênteses, o número de entradas.',
          'res-ent',
          'Sem informação de preço o agente empata com comprar e segurar. Só os retornos de 1 e 5 dias já dão ~99% do resultado das 7 entradas, e RSI, MACD ou tendências mais longas não acrescentaram nada. Os indicadores estilo FinRL, sozinhos, ficaram atrás. Vale para este simulador, que só gera preço de fechamento.')}
        ${painel('5 · O teto: e se o agente soubesse mais?',
          'Testes de limite superior (não são agentes reais): dar ao agente o desvio escondido do preço, ou o regime do mercado (alta, baixa ou lateral).',
          'res-teto',
          'Saber o desvio não ajudou. Saber o regime sim: até +32% (A2C) e +37% (PPO). O ganho possível existe, mas é limitado, e depende de descobrir o regime, algo que o agente só consegue indiretamente pelos retornos recentes.')}
        ${painel('6 · Teste final (2023 em diante)',
          'Avaliado uma única vez: 200 episódios que nenhum treino viu, mesmos 5 treinos de cada algoritmo, tendência 5×.',
          'res-teste',
          'O A2C confirmou o que a validação mostrava: +30,8% e quase sem variação entre os 5 treinos (±0,3). O DQN ficou em +15,4%, com treinos entre +2,9% e +28,9% (o +28,9% do primeiro teste era a melhor semente). O PPO ficou em +28,4%. O teste teve retorno maior que a validação porque comprar e segurar também foi melhor no período (+6,4%).')}
        <div class="panel p-4 min-w-0">
          <h3 class="text-sm font-semibold">7 · No mercado realista (tendência 1×)</h3>
          <p class="text-xs text-mute mt-1">O mesmo experimento com a tendência real do dólar, sem reforço, 5 treinos de cada.</p>
          <div class="grid grid-cols-2 gap-3 mt-4">
            ${tile('−0,1%', 'A2C (3 ações)', 'text-ink')}
            ${tile('+0,5%', 'PPO (3 ações)', 'text-ink')}
            ${tile('≈ 0%', 'comprar e segurar', 'text-mute')}
            ${tile('41% · 55%', 'episódios em que A2C · PPO ganham de comprar e segurar', 'text-ink')}
          </div>
          <p class="text-[11px] text-mute mt-4"><span class="text-ink font-medium">No teste (2023+).</span> A2C +2,1% e PPO +2,3% contra +3,2% de comprar e segurar: um pouco abaixo, como na validação.</p>
          <p class="text-[11px] text-mute mt-2"><span class="text-ink font-medium">Como ler.</span> Sem sinal forte, os agentes aprendem a não atrapalhar (ficam em média 73% comprados), mas não ganham vantagem sobre comprar e segurar. O ganho dos gráficos acima vem do mercado reforçado: é uma demonstração do método, e não uma previsão do dólar.</p>
        </div>
      </div>

      <div class="panel p-4 text-xs text-mute">
        <span class="text-ink font-medium">Limites.</span> Simulação com tendência reforçada (5×); resultados de validação (o período de teste só aparece no gráfico 6 e foi usado uma única vez);
        5 sementes por barra, então diferenças de 1 ou 2 pontos devem ser lidas como empate; hiperparâmetros sem ajuste fino. Os agentes da tela principal são o treino de semente 0 de cada algoritmo.
      </div>`;
  }

  let criado = false;
  function mostrar() {
    if (criado || !global.Chart) return;
    criado = true;
    barras('#res-alg', ALGORITMOS, BH, 'comprar e segurar (≈ +2%)');
    curvas();
    agrupadas('#res-2x2', ['3 ações', 'Exposição contínua'], [['Atualização A2C', [24.07, 18.64], COR.a2c], ['Atualização PPO', [23.30, 19.50], COR.ppo]]);
    barras('#res-ent', ENTRADAS, 1.6, 'comprar e segurar (≈ +1,6%)', true);
    teto();
    barras('#res-teste', TESTE, BH_TESTE, 'comprar e segurar (+6,4%)');
  }

  montar();
  global.ResultadosView = { mostrar };
})(window);
