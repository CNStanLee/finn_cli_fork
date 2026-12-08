window.fsG = {
  lit: { label: '既有工作', color: 'var(--cds-chart-muted)', sym: 'circle', z: 0 },
  lutnet: { label: 'LUT 网络和树模型', color: 'var(--cds-chart-muted)', sym: 'triangle', z: 0 },
  finn: { label: 'FINN 一族', color: dash.colors[0], sym: 'square', z: 1 },
  draft: { label: '原稿', color: dash.colors[0], sym: 'square', hollow: true, z: 1 },
  hgq_pub: { label: 'HGQ / da4ml 发表', color: dash.colors[1], sym: 'diamond', z: 2 },
  hgq_local: { label: 'HGQ + da4ml（同条件）', color: dash.colors[1], sym: 'diamond', hollow: true, z: 2 },
  this: { label: '本工作', color: dash.colors[2], sym: 'star', z: 3 },
};
window.fsSym = { circle: d3.symbolCircle, triangle: d3.symbolTriangle, square: d3.symbolSquare, diamond: d3.symbolDiamond, star: d3.symbolStar };
window.fsPaint = (sel, g, est) => {
  const hollow = g.hollow || est;
  sel.style('fill', hollow ? 'var(--color-bg)' : g.color).style('stroke', hollow ? g.color : 'var(--color-bg)').style('stroke-width', hollow ? 1.6 : 0.8);
};
window.fsPointTip = (r) => [
  [r.name, ''],
  [r.ref + (r.device ? '，' + r.device : ''), 'fs-tip-sub'],
  [(r.acc != null ? '精度 ' + r.acc + '%，' : '') + 'LUT ' + window.fsNum(r.lut) + (r.bram18 != null ? '，RAMB18 ' + window.fsNum(r.bram18) : '') + (r.dsp != null ? '，DSP ' + window.fsNum(r.dsp) : ''), 'fs-tip-sub'],
  [(r.lat_ns != null ? '延迟 ' + window.fsLat(r.lat_ns) : '') + (r.fps != null ? (r.lat_ns != null ? '，' : '') + '吞吐 ' + window.fsFps(r.fps) + ' FPS' : ''), 'fs-tip-sub'],
  [r.level + (r.note ? '；' + r.note : ''), 'fs-tip-sub'],
];

window.fsLogTicks = (sc, gap) => {
  const [a, b] = sc.domain();
  const lo = Math.floor(Math.log10(a)), hi = Math.ceil(Math.log10(b));
  const inside = (v) => v >= a && v <= b;
  let cand = d3.range(lo, hi + 1).map((e) => 10 ** e).filter(inside);
  if (cand.length < 3) cand = d3.range(lo, hi + 1).flatMap((e) => [1, 2, 5].map((k) => k * 10 ** e)).filter(inside);
  if (cand.length < 2) cand = d3.ticks(a, b, 3).filter((v) => v > 0);
  const out = [];
  cand.forEach((t) => { if (!out.length || Math.abs(sc(t) - sc(out[out.length - 1])) >= gap) out.push(t); });
  return out;
};
window.fsAxes = (svg, x, y, W, H, m, o) => {
  const nx = Math.max(2, Math.floor((W - m.l - m.r) / 70));
  const xa = d3.axisBottom(x).ticks(nx, o.xlog ? '~s' : undefined).tickSizeOuter(0);
  const xt = o.xlog ? window.fsLogTicks(x, 44) : null;
  if (xt) xa.tickValues(xt).tickFormat(d3.format('~s'));
  svg.append('g').attr('transform', `translate(0,${H - m.b})`).call(xa);
  const ya = d3.axisLeft(y).ticks(5, o.ylog ? '~s' : undefined).tickSizeOuter(0);
  const yt = o.ylog ? window.fsLogTicks(y, 18) : null;
  if (yt) ya.tickValues(yt).tickFormat(d3.format('~s'));
  svg.append('g').attr('transform', `translate(${m.l},0)`).call(ya);
  svg.append('g').selectAll('line').data(yt || y.ticks(5)).join('line')
    .attr('x1', m.l).attr('x2', W - m.r).attr('y1', (t) => y(t)).attr('y2', (t) => y(t)).style('stroke', 'var(--cds-chart-grid)');
};
window.fsExtent = (vals, log) => {
  const e = d3.extent(vals);
  if (log) return [e[0] / 1.5, e[1] * 1.5];
  const pad = (e[1] - e[0]) * 0.08 || Math.abs(e[0]) * 0.02 || 1;
  return [e[0] - pad, e[1] + pad];
};

window.fsScatter = (el, rows, o) => {
  el.replaceChildren();
  const pts = rows.filter((r) => r[o.x] != null && r[o.y] != null && +r[o.x] > 0 && +r[o.y] > 0)
    .sort((a, b) => (window.fsG[a.group] || {}).z - (window.fsG[b.group] || {}).z);
  if (!pts.length) { window.fsEmpty(el, '没有可画的数据。'); return; }
  const W = Math.max(el.clientWidth, 240), H = 230, m = { l: 46, r: 10, t: 8, b: 26 };
  const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img').attr('aria-label', o.aria);
  const x = (o.xlog ? d3.scaleLog() : d3.scaleLinear()).domain(window.fsExtent(pts.map((r) => +r[o.x]), o.xlog)).range([m.l, W - m.r]);
  const y = (o.ylog ? d3.scaleLog() : d3.scaleLinear()).domain(window.fsExtent(pts.map((r) => +r[o.y]), o.ylog)).range([H - m.b, m.t]);
  window.fsAxes(svg, x, y, W, H, m, o);
  (o.lines || []).forEach((g) => {
    const line = pts.filter((r) => r.group === g && r.level !== '估计').sort((a, b) => a[o.x] - b[o.x]);
    if (line.length > 1) {
      svg.append('path').datum(line).attr('d', d3.line().x((r) => x(+r[o.x])).y((r) => y(+r[o.y])))
        .style('fill', 'none').style('stroke', window.fsG[g].color).style('stroke-width', 1.4).style('stroke-opacity', 0.8);
    }
  });
  svg.append('g').selectAll('path').data(pts).join('path')
    .attr('transform', (r) => `translate(${x(+r[o.x])},${y(+r[o.y])})`)
    .attr('d', (r) => d3.symbol().type(window.fsSym[(window.fsG[r.group] || window.fsG.lit).sym]).size(r.group === 'this' ? 110 : 60)())
    .each(function (r) { window.fsPaint(d3.select(this), window.fsG[r.group] || window.fsG.lit, r.level === '估计'); });
  const tip = window.fsTipBox(el);
  svg.append('g').selectAll('circle').data(pts).join('circle')
    .attr('cx', (r) => x(+r[o.x])).attr('cy', (r) => y(+r[o.y])).attr('r', 8).style('fill', 'transparent')
    .on('pointermove', (ev, r) => tip.show(ev, window.fsPointTip(r))).on('pointerleave', () => tip.hide());
};

window.fsLines = (el, rows, o) => {
  el.replaceChildren();
  const pts = rows.filter((r) => r[o.x] != null && r[o.y] != null && +r[o.x] > 0 && +r[o.y] > 0);
  if (!pts.length) { window.fsEmpty(el, '没有可画的数据。'); return; }
  const series = [...new Set(pts.map((r) => r[o.s]))];
  const color = (s) => (o.colors && o.colors[s]) || dash.colors[series.indexOf(s) % dash.colors.length];
  const leg = document.createElement('div'); leg.className = 'fs-legend';
  series.forEach((s) => { const sp = document.createElement('span'); const sw = document.createElement('i'); sw.className = 'fs-sw'; sw.style.background = color(s); sp.append(sw, s); leg.append(sp); });
  el.append(leg);
  const W = Math.max(el.clientWidth, 240), H = 200, m = { l: 46, r: 10, t: 8, b: 26 };
  const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img').attr('aria-label', o.aria);
  const x = d3.scaleLog().domain(window.fsExtent(pts.map((r) => +r[o.x]), true)).range([m.l, W - m.r]);
  const y = d3.scaleLog().domain(window.fsExtent(pts.map((r) => +r[o.y]), true)).range([H - m.b, m.t]);
  window.fsAxes(svg, x, y, W, H, m, { xlog: true, ylog: true });
  series.forEach((s) => {
    const line = pts.filter((r) => r[o.s] === s).sort((a, b) => a[o.x] - b[o.x]);
    if (!(o.noLine || []).includes(s) && line.length > 1) {
      svg.append('path').datum(line).attr('d', d3.line().x((r) => x(+r[o.x])).y((r) => y(+r[o.y])))
        .style('fill', 'none').style('stroke', color(s)).style('stroke-width', 1.8);
    }
    svg.append('g').selectAll('circle').data(line).join('circle')
      .attr('cx', (r) => x(+r[o.x])).attr('cy', (r) => y(+r[o.y])).attr('r', 3.5)
      .style('fill', color(s)).style('stroke', 'var(--color-bg)').style('stroke-width', 1);
  });
  const tip = window.fsTipBox(el);
  svg.append('g').selectAll('circle').data(pts).join('circle')
    .attr('cx', (r) => x(+r[o.x])).attr('cy', (r) => y(+r[o.y])).attr('r', 8).style('fill', 'transparent')
    .on('pointermove', (ev, r) => tip.show(ev, o.tip(r))).on('pointerleave', () => tip.hide());
};

window.fsHBars = (el, items, o) => {
  el.replaceChildren();
  if (!items.length) { window.fsEmpty(el, '还没有实测数据。'); return; }
  const W = Math.max(el.clientWidth, 240), rowH = 20, top = 6, bottom = 24;
  const H = top + items.length * rowH + bottom;
  const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img').attr('aria-label', o.aria);
  const labels = svg.append('g').selectAll('text').data(items).join('text')
    .attr('x', 0).attr('y', (_, i) => top + i * rowH + rowH / 2).attr('dy', '0.35em')
    .style('font-size', 'var(--cds-font-size-caption)').style('fill', 'var(--color-fg)');
  const maxLab = Math.min(W * 0.45, 260);
  let lw = 0;
  labels.each(function (it) {
    let t = it.label;
    this.textContent = t;
    while (this.getComputedTextLength() > maxLab && t.length > 3) { t = t.slice(0, -1); this.textContent = t + '…'; }
    lw = Math.max(lw, this.getComputedTextLength());
  });
  const vmax = d3.max(items, (it) => it.v);
  const x = o.log ? d3.scaleLog().domain([Math.max(1, d3.min(items, (it) => it.v) / 2), vmax * 1.3]).range([lw + 8, W - 54])
    : d3.scaleLinear().domain([0, Math.max(vmax, o.ref || 0) * 1.08]).range([lw + 8, W - 54]);
  const bx = d3.axisBottom(x).ticks(Math.max(2, Math.floor((W - lw) / 80)), o.log ? '~s' : undefined).tickSizeOuter(0);
  if (o.log) bx.tickValues(window.fsLogTicks(x, 44)).tickFormat(d3.format('~s'));
  svg.append('g').attr('transform', `translate(0,${H - bottom + 2})`).call(bx);
  const x0 = o.log ? x.range()[0] : x(0);
  svg.append('g').selectAll('rect').data(items).join('rect')
    .attr('x', x0).attr('y', (_, i) => top + i * rowH + 3).attr('height', rowH - 6)
    .attr('width', (it) => Math.max(1, x(it.v) - x0)).attr('rx', 2).style('fill', (it) => it.color);
  svg.append('g').selectAll('text').data(items).join('text')
    .attr('x', (it) => x(it.v) + 4).attr('y', (_, i) => top + i * rowH + rowH / 2).attr('dy', '0.35em')
    .style('font-size', 'var(--cds-font-size-caption)').style('fill', 'var(--cds-text-secondary)').style('font-variant-numeric', 'tabular-nums')
    .text((it) => it.text);
  if (o.ref != null) {
    svg.append('line').attr('x1', x(o.ref)).attr('x2', x(o.ref)).attr('y1', top).attr('y2', H - bottom)
      .style('stroke', 'var(--cds-chart-reference)').style('stroke-dasharray', '4,3');
  }
  const tip = window.fsTipBox(el);
  svg.append('g').selectAll('rect').data(items).join('rect')
    .attr('x', 0).attr('width', W).attr('y', (_, i) => top + i * rowH).attr('height', rowH).style('fill', 'transparent')
    .on('pointermove', (ev, it) => tip.show(ev, it.tip)).on('pointerleave', () => tip.hide());
};

dash.draw('sym', (el) => {
  const g = window.fsG[el.dataset.g] || window.fsG.lit;
  el.replaceChildren();
  const s = d3.select(el).append('path').attr('transform', 'translate(7,7)').attr('d', d3.symbol().type(window.fsSym[g.sym]).size(g.sym === 'star' ? 80 : 50)());
  window.fsPaint(s, g, el.dataset.est === '1');
});

window.fsPanel = (name, bench, o) => dash.draw(name, (el) => {
  const d = dash.data('points');
  if (d.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  if (d.status !== 'ok') { el.replaceChildren(); if (d.status === 'error') window.fsFail(el, '这张图的数据没有加载出来。'); return; }
  window.fsScatter(el, d.data.filter((r) => r.bench === bench), o);
});
window.fsPanel('p-jsc', 'JSC', { x: 'lut', y: 'acc', xlog: true, lines: ['this', 'hgq_local'], aria: 'JSC 上各实现的精度对 LUT' });
window.fsPanel('p-unsw', 'UNSW-NB15', { x: 'lut', y: 'acc', xlog: true, aria: 'UNSW-NB15 上各实现的精度对 LUT' });
window.fsPanel('p-lenet', 'LeNet-5', { x: 'lut', y: 'fps', xlog: true, ylog: true, aria: 'LeNet-5 上各实现的吞吐对 LUT' });
window.fsPanel('p-mobilenet', 'MobileNet-V1', { x: 'lut', y: 'fps', xlog: true, ylog: true, aria: 'MobileNet-V1 上各实现的吞吐对 LUT' });

window.fsCurveColors = () => ({ '稠密': 'var(--cds-chart-muted)', '1:4 完整索引': dash.colors[0], '1:4 短索引': dash.colors[1], '1:8 短索引': dash.colors[2] });
window.fsCurveTip = (r) => [[r.net + '，' + r.variant, ''], ['吞吐 ' + window.fsFps(r.fps) + ' FPS', 'fs-tip-sub'],
  ['LUT ' + window.fsNum(r.lut) + '，RAMB18 ' + window.fsNum(r.bram18) + '，DSP ' + window.fsNum(r.dsp), 'fs-tip-sub'], [r.level, 'fs-tip-sub']];
window.fsCurve = (name, net, ykey, aria) => dash.draw(name, (el) => {
  const d = dash.data('curves');
  if (d.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  if (d.status !== 'ok') { el.replaceChildren(); if (d.status === 'error') window.fsFail(el, '这张图的数据没有加载出来。'); return; }
  window.fsLines(el, d.data.filter((r) => r.net === net), { x: 'fps', y: ykey, s: 'variant', colors: window.fsCurveColors(), aria, tip: window.fsCurveTip });
});
window.fsCurve('c-resnet', 'ResNet-18', 'bram18', 'ResNet-18 稠密与 N:M 的 RAMB18 随吞吐的变化');
window.fsCurve('c-transformer', 'Transformer（RadioML）', 'dsp', 'RadioML transformer 稠密与 N:M 的 DSP 随吞吐的变化');

dash.draw('unit-chart', (el) => {
  const d = dash.data('unit');
  if (d.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  if (d.status !== 'ok') { el.replaceChildren(); if (d.status === 'error') window.fsFail(el, '这张图的数据没有加载出来。'); return; }
  const meas = d.data.filter((r) => r.level === '实测' && r.pattern !== '稠密');
  const color = (r) => (r.pattern.startsWith('通道向') ? dash.colors[2] : r.impl.startsWith('全展开') ? dash.colors[0] : 'var(--cds-chart-muted)');
  window.fsHBars(el, meas.map((r) => ({
    label: 'W' + r.wbits + '  ' + r.pattern + ' ' + r.sparsity + '%', v: +r.rel_eq, color: color(r), text: d3.format('.2f')(r.rel_eq) + '×',
    tip: [[r.size + '，W' + r.wbits + '，' + r.impl + '，' + r.pattern + '，' + r.sparsity + '%', ''], ['LUT ' + window.fsNum(r.lut) + '，FF ' + window.fsNum(r.ff) + '，RAMB18 ' + r.bram18 + '，DSP ' + r.dsp, 'fs-tip-sub'],
      ['每向量 ' + r.cycles + ' 周期，fmax ' + r.fmax + ' MHz，功耗 ' + r.power + ' W', 'fs-tip-sub'], ['相对稠密：LUT ' + r.rel_lut + '×，RAMB18 ' + r.rel_bram + '×，LUT 当量 ' + r.rel_eq + '×', 'fs-tip-sub']],
  })), { ref: 1, aria: '算子消融：各图样相对稠密的 LUT 当量' });
});
window.fsTable('unit-rows', 'unit', [{ k: 'size' }, { k: 'wbits' }, { k: 'impl' }, { k: 'pattern' }, { k: 'sparsity', num: true }, { k: 'cycles', num: true }, { k: 'lut', num: true, f: (v) => window.fsNum(v) },
  { k: 'ff', num: true, f: (v) => window.fsNum(v) }, { k: 'bram18', num: true }, { k: 'dsp', num: true }, { k: 'fmax', num: true }, { k: 'power', num: true },
  { k: 'rel_lut', num: true }, { k: 'rel_bram', num: true }, { k: 'rel_eq', num: true }, { k: 'level', chip: true }]);

window.fsFusion = (name, key, fmt, aria) => dash.draw(name, (el) => {
  const d = dash.data('fusion');
  if (d.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  if (d.status !== 'ok') { el.replaceChildren(); if (d.status === 'error') window.fsFail(el, '这张图的数据没有加载出来。'); return; }
  const nets = [...new Set(d.data.map((r) => r.net))];
  const rows = d.data.filter((r) => r[key] != null);
  window.fsHBars(el, rows.map((r) => ({
    label: r.net + ' ' + r.step + ' ' + r.desc, v: +r[key], color: dash.colors[nets.indexOf(r.net) % dash.colors.length], text: fmt(r[key]),
    tip: [[r.net + '，' + r.step + '：' + r.desc, ''], ['延迟 ' + (r.lat_cycles == null ? '—' : r.lat_cycles + ' 周期') + (r.lat_ns == null ? '' : '，' + r.lat_ns + ' ns'), 'fs-tip-sub'],
      ['LUT ' + window.fsNum(r.lut) + '，FF ' + window.fsNum(r.ff) + '，fmax ' + (r.fmax == null ? '—' : r.fmax + ' MHz'), 'fs-tip-sub'], [r.level, 'fs-tip-sub']],
  })), { aria });
});
window.fsFusion('fusion-lat', 'lat_cycles', (v) => v + ' 周期', 'DA 与 FIFO 消融：每一级的延迟');
window.fsFusion('fusion-lut', 'lut', (v) => window.fsNum(v), 'DA 与 FIFO 消融：每一级的 LUT');
window.fsTable('fusion-rows', 'fusion', [{ k: 'net' }, { k: 'step' }, { k: 'desc' }, { k: 'lat_cycles', num: true }, { k: 'lat_ns', num: true }, { k: 'lut', num: true, f: (v) => window.fsNum(v) },
  { k: 'ff', num: true, f: (v) => window.fsNum(v) }, { k: 'fmax', num: true }, { k: 'level', chip: true }]);

dash.draw('dse-chart', (el) => {
  const d = dash.data('fpsdse');
  if (d.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  if (d.status !== 'ok') { el.replaceChildren(); if (d.status === 'error') window.fsFail(el, '这张图的数据没有加载出来。'); return; }
  window.fsLines(el, d.data, {
    x: 'fps', y: 'lut', s: 'strategy', noLine: ['本工作', 'FINN+ 稠密'],
    colors: { 'FINN（原稿表 I）': 'var(--cds-chart-muted)', 'FINN+ 稠密': dash.colors[0], '本工作': dash.colors[2] },
    aria: 'UNSW-NB15 上各吞吐目标的 LUT', tip: (r) => [[r.strategy + '，目标 ' + r.target + ' FPS', ''], ['各层：' + r.modes, 'fs-tip-sub'],
      ['LUT ' + window.fsNum(r.lut) + '，吞吐 ' + window.fsFps(r.fps) + ' FPS，fmax ' + (r.fmax == null ? '—' : r.fmax + ' MHz'), 'fs-tip-sub'], [r.level, 'fs-tip-sub']],
  });
});
window.fsTable('dse-rows', 'fpsdse', [{ k: 'target' }, { k: 'strategy' }, { k: 'modes' }, { k: 'ii', num: true }, { k: 'lut', num: true, f: (v) => window.fsNum(v) }, { k: 'ff', num: true, f: (v) => window.fsNum(v) },
  { k: 'bram18', num: true }, { k: 'fmax', num: true }, { k: 'fps', num: true, f: (v) => window.fsFps(v) }, { k: 'power', num: true }, { k: 'time_s', num: true, f: (v) => window.fsSecs(v) }, { k: 'level', chip: true }]);

dash.draw('dtime-chart', (el) => {
  const d = dash.data('dtime');
  if (d.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  if (d.status !== 'ok') { el.replaceChildren(); if (d.status === 'error') window.fsFail(el, '这张图的数据没有加载出来。'); return; }
  const ours = (f) => f.includes('DA') || f.includes('融合');
  window.fsHBars(el, d.data.filter((r) => r.seconds != null).map((r) => ({
    label: r.case + ' · ' + r.flow, v: +r.seconds, color: ours(r.flow) ? dash.colors[2] : 'var(--cds-chart-muted)', text: window.fsSecs(r.seconds),
    tip: [[r.case + '，' + r.flow, ''], ['用时 ' + window.fsSecs(r.seconds), 'fs-tip-sub'], [r.note, 'fs-tip-sub'], [r.level, 'fs-tip-sub']],
  })), { log: true, aria: '各流程的设计用时' });
});
window.fsTable('dtime-rows', 'dtime', [{ k: 'case' }, { k: 'flow' }, { k: 'seconds', num: true, f: (v) => window.fsSecs(v) }, { k: 'level', chip: true }, { k: 'note' }]);
window.fsTable('device-rows', 'device', [{ k: 'net' }, { k: 'device' }, { k: 'limit' }, { k: 'design' }, { k: 'fps' }, { k: 'gain' }, { k: 'latency' }, { k: 'level', chip: true }]);

dash.draw('master-filter', (sel) => {
  const d = dash.data('points');
  const benches = d.status === 'ok' ? [...new Set(d.data.map((r) => r.bench))] : [];
  sel.replaceChildren(new Option('全部基准', ''), ...benches.map((b) => new Option(b, b)));
  sel.value = window.fsBench;
  sel.onchange = () => { window.fsBench = sel.value; dash.draw('master-rows'); };
});
window.fsTable('master-rows', 'points', [{ k: 'bench' }, { k: 'group', f: (v) => (window.fsG[v] || {}).label || v }, { k: 'name' }, { k: 'ref' }, { k: 'device' },
  { k: 'acc', num: true }, { k: 'lat_ns', num: true, f: (v) => window.fsLat(v) }, { k: 'fps', num: true, f: (v) => window.fsFps(v) }, { k: 'lut', num: true, f: (v) => window.fsNum(v) },
  { k: 'ff', num: true, f: (v) => window.fsNum(v) }, { k: 'bram18', num: true, f: (v) => window.fsNum(v) }, { k: 'dsp', num: true, f: (v) => window.fsNum(v) }, { k: 'fmax', num: true },
  { k: 'level', chip: true }, { k: 'note' }], (rows) => rows.filter((r) => !window.fsBench || r.bench === window.fsBench));
