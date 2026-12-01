/*
 * Motion for towards-effective-theory-of-llms.html ("Introducing RET").
 *
 *  1. [data-ret-analogy]: the effective-theory analogy, drawn live. Top row: molecules bouncing in a box
 *     are summarised by temperature and pressure. Bottom row: flickering hidden activations are
 *     summarised by RET's macrostate, a single loop with the state moving round it.
 *  2. figure.schematic svg: information flows through the existing RET diagram: h(0:t) up the encoder
 *     to z(t), across the predictor to the prediction of z(t+1), while h(0:t+1) goes up the target
 *     encoder; the prediction and the target then light up together.
 *
 * Both run only while on screen and stay still for readers who prefer reduced motion.
 * (The header emblem uses ret-emblem.js.)
 */
(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg';
  var BLUE = '#117caf', INK = '#222621', SOFT = '#62675f', RULE = '#dddeda', PALE = '#edf4f6', MOL = '#8fbfd6';
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function label(parent, x, y, s, o) {
    o = o || {};
    var t = el('text', { x: x, y: y, 'font-size': o.size || 14, fill: o.fill || SOFT, 'text-anchor': o.anchor || 'middle', 'font-weight': o.weight || 400 }, parent);
    t.textContent = s;
    return t;
  }
  function rng(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  var tri = function (u) { var f = ((u % 2) + 2) % 2; return f < 1 ? f : 2 - f; };

  // Runs frame(t) while the element is on screen.
  function animate(host, frame) {
    if (reduce) { frame(3); return; }
    var running = false, visible = false, t0 = null, last = 0, raf = 0;
    function loop(now) { if (t0 === null) t0 = now - last * 1000; last = (now - t0) / 1000; frame(last); raf = requestAnimationFrame(loop); }
    function update() {
      var go = visible && !document.hidden;
      if (go && !running) { running = true; t0 = null; raf = requestAnimationFrame(loop); }
      if (!go && running) { running = false; cancelAnimationFrame(raf); }
    }
    frame(0);
    if ('IntersectionObserver' in window) new IntersectionObserver(function (es) { visible = es[0].isIntersecting; update(); }, { threshold: 0.2 }).observe(host);
    else { visible = true; update(); }
    document.addEventListener('visibilitychange', update);
  }

  function arrow(g, x1, x2, y, text) {
    el('path', { d: 'M' + x1 + ' ' + y + 'H' + (x2 - 8), stroke: BLUE, 'stroke-width': 1.6 }, g);
    el('path', { d: 'M' + (x2 - 9) + ' ' + (y - 5) + 'L' + x2 + ' ' + y + 'L' + (x2 - 9) + ' ' + (y + 5) + 'Z', fill: BLUE }, g);
    label(g, (x1 + x2) / 2, y - 10, text, { size: 13 });
  }

  // ---- 1. the analogy -----------------------------------------------------
  function analogy(host) {
    var svg = el('svg', { viewBox: '0 0 720 352', width: '100%', role: 'img', 'aria-label': 'Top: molecules bouncing in a box are described by temperature and pressure. Bottom: flickering hidden activations of a language model are described by a learned macrostate, a single loop with the state moving round it.' });
    svg.style.display = 'block';
    svg.setAttribute('font-family', '-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif');
    var r = rng(5);

    // row 1: a gas
    var row1 = el('g', {}, svg);
    el('rect', { x: 0, y: 8, width: 250, height: 122, rx: 10, fill: PALE, stroke: RULE, 'stroke-width': 1.5 }, row1);
    var mols = [];
    for (var i = 0; i < 46; i++) mols.push({ el: el('circle', { r: 3 + r() * 2, fill: MOL, stroke: BLUE, 'stroke-width': 1 }, row1), px: r() * 2, py: r() * 2, vx: (0.22 + r() * 0.4) * (r() < 0.5 ? -1 : 1), vy: (0.22 + r() * 0.4) * (r() < 0.5 ? -1 : 1) });
    label(row1, 125, 152, 'Every molecule', { fill: INK });
    arrow(row1, 268, 382, 70, 'described by');
    // thermometer
    el('rect', { x: 430, y: 18, width: 16, height: 86, rx: 8, fill: '#fff', stroke: SOFT, 'stroke-width': 1.4 }, row1);
    el('circle', { cx: 438, cy: 110, r: 13, fill: BLUE }, row1);
    var merc = el('rect', { x: 434, y: 50, width: 8, height: 60, rx: 4, fill: BLUE }, row1);
    // pressure dial
    var dial = el('g', { transform: 'translate(560 86)' }, row1);
    el('path', { d: 'M-52 0A52 52 0 0 1 52 0Z', fill: '#fff', stroke: SOFT, 'stroke-width': 1.4 }, dial);
    for (var k = 0; k <= 8; k++) { var a = Math.PI * (1 + k / 8); el('line', { x1: Math.cos(a) * 40, y1: Math.sin(a) * 40, x2: Math.cos(a) * 47, y2: Math.sin(a) * 47, stroke: SOFT, 'stroke-width': 1.2 }, dial); }
    var needle = el('path', { d: 'M-3 0L0 -40L3 0Z', fill: BLUE }, dial);
    el('circle', { r: 5, fill: BLUE }, dial);
    label(row1, 500, 152, 'Temperature and pressure', { fill: INK });

    // row 2: a language model
    var row2 = el('g', { transform: 'translate(0 186)' }, svg);
    el('rect', { x: 0, y: 8, width: 250, height: 122, rx: 10, fill: PALE, stroke: RULE, 'stroke-width': 1.5 }, row2);
    var cells = [], COLS = 18, ROWS = 7;
    for (var cy = 0; cy < ROWS; cy++) for (var cx = 0; cx < COLS; cx++) {
      cells.push({ el: el('rect', { x: 10 + cx * 13, y: 18 + cy * 15, width: 11, height: 13, rx: 2, fill: BLUE }, row2), f: 0.6 + r() * 2.4, ph: r() * 6.3, b: r() });
    }
    label(row2, 125, 152, 'Every hidden activation', { fill: INK });
    arrow(row2, 268, 382, 70, 'RET learns');
    el('ellipse', { cx: 520, cy: 70, rx: 104, ry: 32, fill: 'none', stroke: '#6f8ea3', 'stroke-width': 1.2, 'stroke-dasharray': '4 4' }, row2);
    var loop = el('ellipse', { cx: 520, cy: 70, rx: 76, ry: 20, fill: 'none', stroke: BLUE, 'stroke-width': 3 }, row2);
    var trail = [0, 1, 2, 3, 4].map(function (j) { return el('circle', { r: 6 - j, fill: BLUE, opacity: (1 - j * 0.18).toFixed(2) }, row2); });
    label(row2, 520, 152, 'A macrostate with its own dynamics', { fill: INK });

    host.textContent = '';
    host.appendChild(svg);

    animate(host, function (t) {
      mols.forEach(function (m) {
        var rr = +m.el.getAttribute('r');
        m.el.setAttribute('cx', (rr + (250 - 2 * rr) * tri(m.px + m.vx * t)).toFixed(1));
        m.el.setAttribute('cy', (8 + rr + (122 - 2 * rr) * tri(m.py + m.vy * t)).toFixed(1));
      });
      var level = 60 + 3 * Math.sin(t * 1.3) + 1.5 * Math.sin(t * 3.1);
      merc.setAttribute('y', (110 - level).toFixed(1)); merc.setAttribute('height', level.toFixed(1));
      needle.setAttribute('transform', 'rotate(' + (24 + 4 * Math.sin(t * 1.7) + 2 * Math.sin(t * 4.3)).toFixed(2) + ')');
      cells.forEach(function (c) {
        var v = 0.5 + 0.5 * Math.sin(t * c.f + c.ph) * Math.cos(t * c.f * 0.37 + c.b * 6);
        c.el.setAttribute('opacity', (0.08 + 0.8 * v * v).toFixed(2));
      });
      trail.forEach(function (d, j) {
        var a = t * 0.9 - j * 0.07;
        d.setAttribute('cx', (520 + 76 * Math.cos(a)).toFixed(1));
        d.setAttribute('cy', (70 + 20 * Math.sin(a)).toFixed(1));
      });
    });
  }

  // ---- 2. the RET diagram ---------------------------------------------------
  function schematic(svg) {
    var g = el('g', { 'pointer-events': 'none' }, svg);
    var glow = el('rect', { x: 314, y: 18, width: 124, height: 36, rx: 8, fill: 'none', stroke: BLUE, 'stroke-width': 3, opacity: 0 }, g);
    var glow2 = el('rect', { x: 54, y: 18, width: 112, height: 36, rx: 8, fill: 'none', stroke: BLUE, 'stroke-width': 3, opacity: 0 }, g);
    var dA = el('circle', { r: 4.5, fill: BLUE, opacity: 0 }, g);
    var dB = el('circle', { r: 4.5, fill: '#8a8678', opacity: 0 }, g);
    var dC = el('circle', { r: 4.5, fill: BLUE, opacity: 0 }, g);
    var P = 4.2;
    function along(d, x1, y1, x2, y2, u) {
      var on = u > 0 && u < 1;
      d.setAttribute('opacity', on ? 1 : 0);
      if (on) { var e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2; d.setAttribute('cx', (x1 + (x2 - x1) * e).toFixed(1)); d.setAttribute('cy', (y1 + (y2 - y1) * e).toFixed(1)); }
    }
    animate(svg, function (t) {
      var s = t % P;
      along(dA, 110, 126, 110, 58, (s - 0.2) / 0.9);         // h(0:t) -> z(t), encoder
      along(dB, 376, 126, 376, 58, (s - 0.2) / 1.6);         // h(0:t+1) -> z(t+1), target encoder
      along(dC, 170, 36, 308, 36, (s - 1.25) / 1.0);         // z(t) -> prediction of z(t+1)
      var z = s > 1.0 && s < 1.7 ? Math.sin((s - 1.0) / 0.7 * Math.PI) : 0;
      glow2.setAttribute('opacity', (0.6 * z).toFixed(2));
      var m = s > 2.2 && s < 3.1 ? Math.sin((s - 2.2) / 0.9 * Math.PI) : 0;   // prediction meets target
      glow.setAttribute('opacity', (0.7 * m).toFixed(2));
    });
  }

  function init() {
    var a = document.querySelectorAll('[data-ret-analogy]');
    for (var i = 0; i < a.length; i++) analogy(a[i]);
    var s = document.querySelector('figure.schematic svg');
    if (s) schematic(s);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
