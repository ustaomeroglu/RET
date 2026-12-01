/*
 * Figure 1 (Proactive RET pipeline), animated.
 * Replaces assets/img/ret-teaser-pipeline.svg on reward-hacking.html.
 *
 * Usage: an element with data-ret-pipeline (it gets the 960 x 154 figure), loaded after ret-emblem.js.
 *
 * When the figure first scrolls into view it builds left to right: text feeds the earlier model,
 * RET forms (the live emblem) and is kept fixed, the updated model lights its reward-hacking path,
 * and the last arrow carries RET to it. Afterwards the emblem keeps moving and a few dots travel
 * along the arrows now and then. Reduced motion: the finished figure, still.
 */
(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg';
  var BLUE = '#0072B2', RED = '#B45143', WIRE = '#BCD0DE', INK = '#252823', SOFT = '#696E67';

  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, size, fill, s) {
    var t = el('text', { x: x, y: y, 'font-size': size, fill: fill }, parent);
    t.textContent = s;
    return t;
  }
  var clamp01 = function (x) { return x < 0 ? 0 : x > 1 ? 1 : x; };
  var seg = function (t, a, b) { return clamp01((t - a) / (b - a)); };
  var eio = function (x) { return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2; };
  var eob = function (x) { var c = 1.7; return 1 + (c + 1) * Math.pow(x - 1, 3) + c * Math.pow(x - 1, 2); };

  // The small three-column network from the figure, centred on (cx, 70).
  function network(parent, cx, hack) {
    var g = el('g', {}, parent);
    var cols = [[cx - 25, [53, 70, 87]], [cx, [46, 62, 78, 94]], [cx + 25, [53, 70, 87]]];
    var links = [[0, 0, 1, 0], [0, 0, 1, 1], [0, 1, 1, 1], [0, 1, 1, 2], [0, 2, 1, 3], [0, 2, 1, 2],
      [1, 0, 2, 0], [1, 0, 2, 1], [1, 1, 2, 1], [1, 1, 2, 0], [1, 2, 2, 1], [1, 2, 2, 2], [1, 3, 2, 2], [1, 3, 2, 1]];
    links.forEach(function (l) {
      el('path', { d: 'M' + cols[l[0]][0] + ' ' + cols[l[0]][1][l[1]] + 'L' + cols[l[2]][0] + ' ' + cols[l[2]][1][l[3]], stroke: WIRE, 'stroke-width': 1.3 }, g);
    });
    var red = null, redNodes = [];
    if (hack) red = el('path', { d: 'M' + cols[0][0] + ' 53L' + cols[1][0] + ' 62L' + cols[2][0] + ' 70', fill: 'none', stroke: RED, 'stroke-width': 2, pathLength: 1, 'stroke-dasharray': '0 1' }, g);
    cols.forEach(function (c, ci) {
      c[1].forEach(function (y, i) {
        var isRed = hack && ((ci === 0 && i === 0) || (ci === 1 && i === 1) || (ci === 2 && i === 1));
        var n = el('circle', { cx: c[0], cy: y, r: 4.1, fill: '#fff', stroke: BLUE, 'stroke-width': 1.8 }, g);
        if (isRed) redNodes.push(n);
      });
    });
    return { g: g, red: red, redNodes: redNodes };
  }

  function arrow(parent, x1, x2) {
    var line = el('path', { d: 'M' + x1 + ' 70H' + (x2 - 6), stroke: BLUE, 'stroke-width': 1.4, fill: 'none', pathLength: 1 }, parent);
    var head = el('path', { d: 'M' + (x2 - 7) + ' 66L' + (x2 + 1) + ' 70L' + (x2 - 7) + ' 74Z', fill: BLUE }, parent);
    var dots = [0, 1, 2].map(function () { return el('circle', { r: 2.4, cy: 70, fill: BLUE, opacity: 0 }, parent); });
    return { line: line, head: head, dots: dots, x1: x1, x2: x2 };
  }

  function mount(host) {
    if (!host || host.__retPipeline) return;
    host.__retPipeline = true;
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    var svg = el('svg', { viewBox: '0 0 960 154', width: '100%', 'aria-hidden': 'true', focusable: 'false' });
    svg.style.display = 'block';
    svg.style.overflow = 'visible';
    var g = el('g', { 'font-family': 'Arial,Helvetica,sans-serif', 'text-anchor': 'middle', fill: INK }, svg);

    var left = el('g', {}, g), right = el('g', {}, g);
    el('rect', { x: 1, y: 1, width: 410, height: 150, rx: 6, fill: '#F8FAFB', stroke: '#C9D1D8' }, left);
    text(left, 206, 25, 16, INK, 'Prepare RET before reward hacking emerges');
    el('rect', { x: 605, y: 1, width: 354, height: 150, rx: 6, fill: '#F8FAFB', stroke: '#C9D1D8' }, right);
    text(right, 782, 25, 16, INK, 'Use RET on the updated model');

    // synthetic text page, its lines written in
    var doc = el('g', {}, g);
    el('path', { d: 'M64 49H85L94 58V91H64Z', fill: '#fff', stroke: BLUE, 'stroke-width': 1.7 }, doc);
    el('path', { d: 'M85 49V58H94', fill: '#EDF4F6', stroke: BLUE, 'stroke-width': 1.7 }, doc);
    var docLines = ['M71 67H85', 'M71 75H85', 'M71 83H81'].map(function (d) {
      return el('path', { d: d, stroke: WIRE, 'stroke-width': 1.7, pathLength: 1, 'stroke-dasharray': '0 1' }, doc);
    });
    var c1 = el('g', {}, g); text(c1, 79, 116, 16, INK, 'Synthetic text'); text(c1, 79, 137, 13, SOFT, 'Off-policy');

    var old = network(g, 303, false);
    var c2 = el('g', {}, g); text(c2, 303, 116, 16, INK, 'Earlier model'); text(c2, 303, 137, 13, SOFT, 'No reward hacking');

    // RET: the live emblem, in place of the figure's raster image
    var emHost = el('svg', { x: 448, y: 34, width: 106, height: 72, overflow: 'visible' }, g);
    emHost.setAttribute('data-stroke', '2.3');
    var c3 = el('g', {}, g); text(c3, 501, 116, 16, INK, 'RET'); text(c3, 501, 137, 13, SOFT, 'Kept fixed');

    var neu = network(g, 854, true);
    var c4 = el('g', {}, g); text(c4, 854, 116, 16, INK, 'Updated model'); text(c4, 854, 137, 13, RED, 'Reward hacking');

    var arrows = [arrow(g, 113, 262), arrow(g, 342, 451), arrow(g, 556, 809)];
    var labels = [text(g, 187, 58, 13, SOFT, 'Feed text'), text(g, 397, 58, 13, SOFT, 'Learn RET'), text(g, 683, 58, 13, SOFT, 'Monitor, steer, guide training')];

    host.textContent = '';
    host.appendChild(svg);
    if (window.RETEmblem) window.RETEmblem.mount(emHost);

    // ---- one frame of the build, at time t (seconds since it started) ----
    var GHOST = 0.18;
    function fade(node, a, b, t) { node.setAttribute('opacity', (GHOST + (1 - GHOST) * eio(seg(t, a, b))).toFixed(3)); }
    var TIMES = [[0.5, 1.2], [1.6, 2.2], [3.2, 4.2]];
    function build(t) {
      fade(left, 0, 0.4, t);
      fade(doc, 0.1, 0.4, t); fade(c1, 0.1, 0.4, t);
      docLines.forEach(function (l, i) { var p = eio(seg(t, 0.2 + i * 0.12, 0.5 + i * 0.12)); l.setAttribute('stroke-dasharray', p.toFixed(3) + ' 1'); });
      arrows.forEach(function (a, i) {
        var p = eio(seg(t, TIMES[i][0], TIMES[i][1]));
        a.line.setAttribute('stroke-dasharray', p < 0.005 ? '1 0' : p.toFixed(3) + ' 1');
        a.line.setAttribute('opacity', p < 0.005 ? GHOST : 1);
        a.head.setAttribute('opacity', (GHOST + (1 - GHOST) * seg(t, TIMES[i][1] - 0.1, TIMES[i][1])).toFixed(3));
        fade(labels[i], TIMES[i][0], TIMES[i][1], t);
      });
      fade(old.g, 1.1, 1.5, t); fade(c2, 1.1, 1.5, t);
      fade(emHost, 2.1, 2.7, t); fade(c3, 2.3, 2.8, t);
      fade(right, 2.7, 3.1, t);
      fade(neu.g, 2.9, 3.3, t); fade(c4, 3.0, 3.4, t);
      var r = eio(seg(t, 3.5, 4.1));
      neu.red.setAttribute('stroke-dasharray', r.toFixed(3) + ' 1');
      neu.redNodes.forEach(function (n, i) {
        var k = seg(t, 3.5 + i * 0.18, 3.8 + i * 0.18);
        n.setAttribute('stroke', k > 0.5 ? RED : BLUE);
        n.setAttribute('r', (4.1 * (k > 0 && k < 1 ? eob(k) : 1)).toFixed(2));
      });
    }
    // dots travel along the arrows: during the build, then every few seconds
    function dots(t) {
      arrows.forEach(function (a, i) {
        var start = TIMES[i][0], period = 6.5, local;
        local = t < start + period ? t - start : ((t - start) % period);
        a.dots.forEach(function (d, j) {
          var u = (local - j * 0.18) / 1.1;
          var on = u > 0 && u < 1;
          d.setAttribute('opacity', on ? (Math.sin(u * Math.PI) * 0.9).toFixed(2) : 0);
          if (on) d.setAttribute('cx', (a.x1 + (a.x2 - 8 - a.x1) * eio(u)).toFixed(1));
        });
      });
    }

    if (reduce) { build(99); return; }
    build(0);

    var started = false, running = false, visible = false, t0 = null, last = 0, raf = 0;
    function loop(now) {
      if (t0 === null) t0 = now - last * 1000;
      last = (now - t0) / 1000;
      build(last); dots(last);
      raf = requestAnimationFrame(loop);
    }
    function update() {
      var go = visible && !document.hidden;
      if (go && !running) { running = true; t0 = null; raf = requestAnimationFrame(loop); }
      if (!go && running) { running = false; cancelAnimationFrame(raf); }
    }
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) {
        visible = es[0].isIntersecting && (started || es[0].intersectionRatio >= 0.5);
        if (visible) started = true;
        update();
      }, { threshold: [0, 0.5] }).observe(host);
    } else { visible = true; update(); }
    document.addEventListener('visibilitychange', update);
  }

  function init() {
    var hosts = document.querySelectorAll('[data-ret-pipeline]');
    for (var i = 0; i < hosts.length; i++) mount(hosts[i]);
  }
  window.RETPipeline = { mount: mount };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
