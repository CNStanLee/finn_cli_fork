dash.calc('summary', {
  inputs: ['experiments', 'checks', 'contrib'],
  title: '进度汇总',
  description: '按状态统计实验、期望检查和贡献的个数',
  fn: (experiments, checks, contrib) => {
    const n = (rows, key, vals) => rows.filter((r) => vals.includes(r[key])).length;
    return [{
      exp_total: experiments.length,
      exp_done: n(experiments, 'status', ['完成']),
      exp_active: n(experiments, 'status', ['进行中', '部分完成']),
      exp_todo: n(experiments, 'status', ['未开始', '可选']),
      chk_total: checks.length,
      chk_met: n(checks, 'met', ['达到']),
      chk_miss: n(checks, 'met', ['未达到']),
      chk_pending: n(checks, 'met', ['待测']),
      c_total: contrib.length,
      c_verified: n(contrib, 'status', ['已验证']),
      c_partial: n(contrib, 'status', ['部分验证']),
    }];
  },
});

window.fsChip = (s) => ({
  '完成': 'ok', '达到': 'ok', '已验证': 'ok', '实测': 'ok', '已集成': 'ok',
  '部分完成': 'warn', '部分验证': 'warn', '部分': 'warn', '估计': 'warn', '部分集成': 'warn',
  '未达到': 'bad', '失败': 'bad', '未集成': 'bad',
  '进行中': 'run', '运行中': 'run',
})[s] || '';
window.fsColor = (s) => ({ '完成': 'var(--color-ok)', '部分完成': 'var(--color-warn)', '进行中': dash.colors[0] })[s] || 'var(--cds-chart-muted)';
window.fsExp = window.fsExp || '';
window.fsBench = window.fsBench || 'JSC';
window.fsFail = (box, text, cols) => {
  if (cols) { const td = box.insertRow().insertCell(); td.colSpan = cols; td.className = 'fs-err'; td.textContent = text; return; }
  const p = document.createElement('p'); p.className = 'fs-err'; p.textContent = text; box.append(p);
};
window.fsEmpty = (box, text) => { const p = document.createElement('p'); p.className = 'fs-note'; p.textContent = text; box.append(p); };
window.fsNum = (v, digits) => (v == null || v === '' ? '—' : d3.format(',.' + (digits || 0) + 'f')(+v));
window.fsFps = (v) => {
  if (v == null || v === '') return '—';
  v = +v;
  if (v >= 1e6) return d3.format(',.0f')(v / 1e6) + ' M';
  if (v >= 1e4) return d3.format(',.1f')(v / 1e3) + ' k';
  return d3.format(',.0f')(v);
};
window.fsLat = (v) => {
  if (v == null || v === '') return '—';
  v = +v;
  if (v >= 1e6) return d3.format(',.2f')(v / 1e6) + ' ms';
  if (v >= 1e3) return d3.format(',.1f')(v / 1e3) + ' µs';
  return d3.format(',.1f')(v) + ' ns';
};
window.fsSecs = (s) => {
  if (s == null || s === '') return '—';
  s = +s;
  if (s >= 3600) return Math.floor(s / 3600) + ' 小时 ' + Math.round((s % 3600) / 60) + ' 分';
  if (s >= 60) return Math.floor(s / 60) + ' 分 ' + Math.round(s % 60) + ' 秒';
  return Math.round(s) + ' 秒';
};
window.fsRows = (tb, rows, cols) => {
  rows.forEach((r) => {
    const tr = tb.insertRow();
    tr.dataset.key = r.key;
    cols.forEach((c) => {
      const td = tr.insertCell();
      const v = r[c.k];
      if (c.chip) {
        const s = document.createElement('span'); s.className = 'fs-chip ' + window.fsChip(v); s.textContent = v == null ? '—' : v;
        if (window.fsChip(v) === 'run') s.style.setProperty('--fs-run', dash.colors[0]);
        td.append(s);
      } else td.textContent = c.f ? c.f(v, r) : (v == null || v === '' ? '—' : String(v));
      if (c.num) td.className = 'fs-num';
    });
  });
};
window.fsTable = (name, source, cols, pick) => {
  dash.draw(name, (tb) => {
    const d = dash.data(source);
    if (d.status === 'loading') return;
    tb.replaceChildren();
    if (d.status !== 'ok') { if (d.status === 'error') window.fsFail(tb, '这张表的数据没有加载出来。', cols.length); return; }
    window.fsRows(tb, pick ? pick(d.data) : d.data, cols);
  });
};
window.fsTipBox = (el) => {
  const tip = document.createElement('div');
  tip.className = 'fs-tip';
  tip.hidden = true;
  el.append(tip);
  return {
    show: (ev, lines) => {
      tip.replaceChildren(...lines.filter((l) => l && l[0]).map(([t, c]) => { const p = document.createElement('p'); p.textContent = t; if (c) p.className = c; return p; }));
      tip.hidden = false;
      const [mx, my] = d3.pointer(ev, el);
      tip.style.left = Math.max(0, Math.min(mx + 12, el.clientWidth - tip.offsetWidth - 4)) + 'px';
      tip.style.top = (my + 14) + 'px';
    },
    hide: () => { tip.hidden = true; },
  };
};

dash.draw('kpi', (el) => {
  const s = dash.data('summary');
  if (s.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  const v = s.status === 'ok' && s.data && s.data.length ? s.data[0][el.dataset.field] : null;
  el.textContent = v == null ? '—' : d3.format(',')(v);
});
dash.draw('runsw', (el) => { el.style.background = dash.colors[0]; });

dash.draw('jobs', (el) => {
  const d = dash.data('jobs');
  if (d.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  el.replaceChildren();
  if (d.status !== 'ok') { if (d.status === 'error') window.fsFail(el, '正在运行的任务没有加载出来。'); return; }
  if (!d.data.length) { window.fsEmpty(el, '现在没有在跑的任务。'); return; }
  d.data.forEach((r, i) => {
    const card = document.createElement('article');
    card.className = 'fs-card fs-job';
    card.id = 'job-' + i;
    const mark = (node, field) => { node.dataset.source = 'jobs'; node.dataset.field = field; node.dataset.row = String(i); return node; };
    const h = mark(document.createElement('h3'), 'what'); h.textContent = r.what;
    const chip = mark(document.createElement('span'), 'status'); chip.className = 'fs-chip ' + window.fsChip(r.status); chip.textContent = r.status;
    chip.style.setProperty('--fs-run', dash.colors[0]);
    const st = document.createElement('p'); st.append(chip);
    card.append(h, st);
    [['实验', 'exp'], ['开始', 'started'], ['步骤', 'step'], ['', 'sub'], ['', 'eta'], ['', 'detail']].forEach(([lab, k]) => {
      if (!r[k]) return;
      const p = document.createElement('p');
      const v = mark(document.createElement('span'), k); v.textContent = r[k];
      if (lab) p.append(lab + ' ');
      p.append(v);
      card.append(p);
    });
    if (r.progress != null) {
      const bar = document.createElement('div'); bar.className = 'fs-bar';
      const fill = document.createElement('div'); fill.style.width = Math.max(0, Math.min(100, +r.progress)) + '%'; fill.style.background = dash.colors[0];
      bar.append(fill);
      const pct = mark(document.createElement('span'), 'progress'); pct.textContent = r.progress;
      const pp = document.createElement('p'); pp.append('进度约 ', pct, '%');
      card.append(bar, pp);
    }
    el.append(card);
  });
});

dash.draw('gantt', (el) => {
  const d = dash.data('experiments');
  if (d.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  el.replaceChildren();
  if (d.status !== 'ok') { if (d.status === 'error') window.fsFail(el, '甘特图的数据没有加载出来。'); return; }
  const parse = d3.utcParse('%Y-%m-%d');
  const fmt = d3.utcFormat('%m-%d');
  const day = 864e5;
  const now = new Date();
  const items = d.data.map((r) => ({ r, ps: parse(r.plan_start), pe: parse(r.plan_end), as: r.act_start ? parse(r.act_start) : null, ae: r.act_end ? parse(r.act_end) : null }));
  const lo = d3.min(items, (i) => (i.as && i.as < i.ps ? i.as : i.ps));
  const hi = d3.max(items, (i) => i.pe);
  const domain = [new Date(+lo - day * 0.25), new Date(Math.max(+hi + day, +now) + day * 0.25)];
  const W = Math.max(el.clientWidth, 280);
  const narrow = W < 560;
  const rowH = 28, top = 24, mr = 40;
  const H = top + items.length * rowH + 6;
  const svg = d3.select(el).append('svg').attr('width', W).attr('height', H).attr('role', 'img').attr('aria-label', '实验甘特图：每个实验的计划时段、实际执行时段和进度');
  const maxLab = narrow ? 52 : Math.min(W * 0.4, 300);
  const labels = svg.append('g').selectAll('text').data(items).join('text')
    .attr('x', 0).attr('y', (_, i) => top + i * rowH + rowH / 2).attr('dy', '0.35em')
    .style('font-size', 'var(--cds-font-size-caption)').style('fill', 'var(--color-fg)');
  let lw = 0;
  labels.each(function (it) {
    let t = narrow ? it.r.id : it.r.id + '  ' + it.r.name;
    this.textContent = t;
    while (this.getComputedTextLength() > maxLab && t.length > 3) { t = t.slice(0, -1); this.textContent = t + '…'; }
    lw = Math.max(lw, this.getComputedTextLength());
  });
  const x = d3.scaleUtc().domain(domain).range([lw + 10, W - mr]);
  const days = d3.utcDay.range(d3.utcDay.ceil(domain[0]), domain[1]);
  const step = Math.max(1, Math.ceil(days.length / Math.max(2, Math.floor((W - lw - mr) / 46))));
  svg.append('g').attr('transform', `translate(0,${top - 4})`)
    .call(d3.axisTop(x).tickValues(days.filter((_, i) => i % step === 0)).tickFormat(fmt).tickSize(0))
    .call((g) => g.select('.domain').remove());
  svg.append('g').selectAll('line').data(days).join('line')
    .attr('x1', (t) => x(t)).attr('x2', (t) => x(t)).attr('y1', top).attr('y2', H - 4)
    .style('stroke', 'var(--cds-chart-grid)');
  const rows = svg.append('g').selectAll('g').data(items).join('g').attr('transform', (_, i) => `translate(0,${top + i * rowH})`);
  rows.append('rect').attr('x', (it) => x(it.ps)).attr('width', (it) => Math.max(2, x(new Date(+it.pe + day)) - x(it.ps)))
    .attr('y', 4).attr('height', rowH - 8).attr('rx', 3)
    .style('fill', 'var(--cds-chart-muted)').style('fill-opacity', 0.35)
    .style('stroke', 'var(--cds-chart-muted)').style('stroke-dasharray', (it) => (it.r.status === '可选' ? '3,3' : null));
  rows.filter((it) => it.as).append('rect').attr('x', (it) => x(it.as))
    .attr('width', (it) => Math.max(3, x(it.ae ? new Date(+it.ae + day) : now) - x(it.as)))
    .attr('y', 9).attr('height', rowH - 18).attr('rx', 2)
    .style('fill', (it) => window.fsColor(it.r.status));
  rows.append('text').attr('x', W - mr + 6).attr('y', rowH / 2).attr('dy', '0.35em')
    .style('font-size', 'var(--cds-font-size-caption)').style('fill', 'var(--cds-text-secondary)').style('font-variant-numeric', 'tabular-nums')
    .text((it) => it.r.progress + '%');
  if (now >= domain[0] && now <= domain[1]) {
    svg.append('line').attr('x1', x(now)).attr('x2', x(now)).attr('y1', top - 2).attr('y2', H - 2)
      .style('stroke', 'var(--color-bad)').style('stroke-width', 1.5);
  }
  const tip = window.fsTipBox(el);
  rows.append('rect').attr('x', 0).attr('width', W).attr('y', 0).attr('height', rowH).style('fill', 'transparent')
    .on('pointermove', (ev, it) => tip.show(ev, [
      [it.r.id + '  ' + it.r.name, ''],
      ['计划 ' + fmt(it.ps) + ' 至 ' + fmt(it.pe), 'fs-tip-sub'],
      ['实际 ' + (it.as ? fmt(it.as) + ' 至 ' + (it.ae ? fmt(it.ae) : '现在') : '未开始'), 'fs-tip-sub'],
      [it.r.status + '，进度 ' + it.r.progress + '%，' + it.r.owner + '做', 'fs-tip-sub'],
      ['验证 ' + it.r.contrib, 'fs-tip-sub'],
      [it.r.note, 'fs-tip-sub'],
    ]))
    .on('pointerleave', () => tip.hide());
});

window.fsTable('contrib-rows', 'contrib', [{ k: 'id' }, { k: 'claim' }, { k: 'experiments' }, { k: 'criterion' }, { k: 'status', chip: true }, { k: 'evidence' }]);
window.fsTable('integ-rows', 'integration', [{ k: 'contrib' }, { k: 'component' }, { k: 'where' }, { k: 'usage' }, { k: 'status', chip: true }, { k: 'next' }]);
dash.draw('exp-filter', (sel) => {
  const d = dash.data('checks');
  const ids = d.status === 'ok' ? [...new Set(d.data.map((r) => r.exp))] : [];
  sel.replaceChildren(new Option('全部实验', ''), ...ids.map((i) => new Option(i, i)));
  sel.value = window.fsExp;
  sel.onchange = () => { window.fsExp = sel.value; dash.draw('check-rows'); };
});
window.fsTable('check-rows', 'checks', [{ k: 'exp' }, { k: 'item' }, { k: 'baseline' }, { k: 'expected' }, { k: 'measured' }, { k: 'met', chip: true }, { k: 'level', chip: true }],
  (rows) => rows.filter((r) => !window.fsExp || r.exp === window.fsExp));

dash.draw('figs', (el) => {
  const d = dash.data('figtab');
  if (d.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  el.replaceChildren();
  if (d.status !== 'ok') { if (d.status === 'error') window.fsFail(el, '图表清单没有加载出来。'); return; }
  d.data.forEach((r, i) => {
    const card = document.createElement('article');
    card.className = 'fs-card fs-fig';
    card.id = 'figcard-' + i;
    const mark = (node, field) => { node.dataset.source = 'figtab'; node.dataset.field = field; node.dataset.row = String(i); return node; };
    const h = document.createElement('h3');
    const a = mark(document.createElement('span'), 'id'); a.textContent = r.id + '　';
    const b = mark(document.createElement('span'), 'title'); b.textContent = r.title;
    h.append(a, b);
    card.append(h);
    [['实验', 'exp'], ['验证', 'contrib'], ['对比', 'comparison'], ['内容', 'axes']].forEach(([lab, k]) => {
      const p = document.createElement('p');
      const l = document.createElement('b'); l.textContent = lab + '　';
      const v = mark(document.createElement('span'), k); v.textContent = r[k];
      p.append(l, v);
      card.append(p);
    });
    const st = document.createElement('p');
    const chip = mark(document.createElement('span'), 'status'); chip.className = 'fs-chip ' + window.fsChip(r.status); chip.textContent = r.status;
    st.append(chip);
    card.append(st);
    el.append(card);
  });
});
