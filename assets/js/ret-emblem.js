/*
 * RET emblem, animated.
 * Drop-in replacement for assets/img/ret-emblem-v1.png.
 *
 * Usage: give the hero-art div a data-ret-emblem attribute and load
 * assets/js/ret-emblem.js with a deferred script tag. Optional data-stroke="2" thickens the lines
 * for small copies. Any element works as the host, an <svg> inside a figure too.
 *
 * Three levels of a cone, read bottom to top:
 *   bottom  – the microstate: several bold strands that wander and deform on their own clocks,
 *             with restless noise around them
 *   middle  – a figure-eight lying in its plane, slowly turning
 *   top     – the macrostate: one calm loop
 * Every curve is drawn in its own ring's plane and projected with that ring's tilt, so
 * the perspective matches the dashed ellipses. Light flows along each curve at its own,
 * unrelated speed, so nothing crosses in lockstep.
 * Respects prefers-reduced-motion and pauses when off screen or in a hidden tab.
 */
(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg';
  var TAU = Math.PI * 2;

  var C = {
    loopA: '#2aaad0',     // teal end of the loop gradient
    loopB: '#0a7ab8',     // blue end
    comet: '#075f92',     // flowing highlight
    cone: '#6f8ea3',      // dashed cone lines
    glow: '#c9e9f7',      // light funnels between levels
    noise: '#8fbfd6',     // micro-noise strands
    mote: '#2a9ccc'
  };

  // The three rings: centre height, radius across, and tilt (ry / rx).
  var RING = {
    top: { cy: -112, rx: 76, ry: 24 },
    mid: { cy: -4, rx: 140, ry: 38 },
    bot: { cy: 112, rx: 190, ry: 50 }
  };
  function tilt(r) { return r.ry / r.rx; }

  // Seeded random, so every visitor sees the same picture.
  function rng(seed) {
    var s = seed >>> 0;
    return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  }

  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  // A closed curve given in a ring's own plane (x across, z into the page), turned by `rot`
  // inside that plane and projected onto the screen with the ring's tilt.
  function planar(ring, f, n, rot) {
    var k = tilt(ring), cr = Math.cos(rot || 0), sr = Math.sin(rot || 0), d = '';
    for (var i = 0; i <= n; i++) {
      var p = f(i / n * TAU), x = p[0] * cr - p[1] * sr, z = p[0] * sr + p[1] * cr;
      d += (i ? 'L' : 'M') + x.toFixed(2) + ' ' + (ring.cy + k * z).toFixed(2);
    }
    return d + 'Z';
  }

  // Smooth wobble of a radius: a few harmonics, each on its own clock.
  function wob(q, t, h) {
    var r = 1;
    for (var i = 0; i < h.length; i++) r += h[i][0] * Math.sin(h[i][1] * q + h[i][2] * t + h[i][3]);
    return r;
  }

  // ---- the curves -------------------------------------------------------
  function topLoop() {
    return planar(RING.top, function (q) { return [54 * Math.cos(q), 54 * Math.sin(q)]; }, 72, 0);
  }

  // A figure-eight lying flat in the middle ring, turning slowly back and forth in its plane.
  function midLoop(t) {
    var rot = 0.07 * Math.sin(t * 0.21) + 0.03;
    return planar(RING.mid, function (q) {
      var s = Math.sin(q), c = Math.cos(q);
      var lobe = 1 + 0.06 * Math.sin(q + t * 0.33);         // lobes breathe unevenly
      return [116 * s * lobe, 150 * s * c * lobe];
    }, 140, rot);
  }

  // Bottom: three bold strands, each a loop that wanders, stretches and twists on its own clock.
  var BOTTOM = [
    { // a long sweep across the disk, crossing itself (the big S through the middle)
      cx: [-6, 14, 0.13, 0.2], cz: [4, 18, 0.11, 1.7], rot: [0.15, 0.35, 0.07, 0.4],
      f: function (q, t) {
        var r = wob(q, t, [[0.10, 3, 0.37, 0.3], [0.06, 5, -0.29, 1.1]]);
        var s = Math.sin(q), c = Math.cos(q);
        return [138 * s * r, (150 * s * c + 24 * Math.sin(q * 2 + t * 0.4)) * r];
      }
    },
    { // the inner loop near the back
      cx: [38, 20, 0.17, 0.9], cz: [-58, 18, 0.19, 2.6], rot: [0.2, 0.6, 0.11, 2.0],
      f: function (q, t) {
        var r = wob(q, t, [[0.14, 2, 0.43, 0.7], [0.08, 3, -0.31, 2.2], [0.05, 5, 0.53, 0.1]]);
        return [92 * Math.cos(q) * r, 62 * Math.sin(q) * r];
      }
    },
    { // the loop at the front left
      cx: [-72, 20, 0.15, 2.3], cz: [50, 16, 0.21, 0.5], rot: [-0.3, 0.5, 0.09, 1.3],
      f: function (q, t) {
        var r = wob(q, t, [[0.12, 2, -0.39, 1.6], [0.09, 3, 0.27, 0.4], [0.05, 4, -0.61, 2.9]]);
        return [88 * Math.cos(q) * r, 58 * Math.sin(q) * r];
      }
    }
  ];
  function bottomStrand(i, t) {
    var b = BOTTOM[i];
    var cx = b.cx[0] + b.cx[1] * Math.sin(b.cx[2] * t + b.cx[3]);
    var cz = b.cz[0] + b.cz[1] * Math.sin(b.cz[2] * t + b.cz[3]);
    var rot = b.rot[0] + b.rot[1] * Math.sin(b.rot[2] * t + b.rot[3]);
    var cr = Math.cos(rot), sr = Math.sin(rot);
    return planar(RING.bot, function (q) {
      var p = b.f(q, t);
      return [cx + p[0] * cr - p[1] * sr, cz + p[0] * sr + p[1] * cr];
    }, 160, 0);
  }

  // ---- build ------------------------------------------------------------
  function mount(host) {
    if (!host || host.__retEmblem) return;
    host.__retEmblem = true;
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    var uid = 'ret' + Math.random().toString(36).slice(2, 8);
    // data-stroke thickens every line, for small copies of the emblem (e.g. inside a figure)
    var S = parseFloat(host.getAttribute('data-stroke')) || 1;

    var svg = el('svg', { viewBox: '-215 -150 430 322', width: '100%', height: '100%', 'aria-hidden': 'true', focusable: 'false' });
    svg.style.display = 'block';
    svg.style.overflow = 'visible';

    var defs = el('defs', {}, svg);
    var grad = el('linearGradient', { id: uid + 'g', x1: '0', y1: '0', x2: '1', y2: '0' }, defs);
    el('stop', { offset: '0', 'stop-color': C.loopA }, grad);
    el('stop', { offset: '0.55', 'stop-color': C.loopB }, grad);
    el('stop', { offset: '1', 'stop-color': C.loopA }, grad);
    var blur = el('filter', { id: uid + 'b', x: '-50%', y: '-50%', width: '200%', height: '200%' }, defs);
    el('feGaussianBlur', { stdDeviation: '2.4' }, blur);
    var soft = el('filter', { id: uid + 's', x: '-20%', y: '-20%', width: '140%', height: '140%' }, defs);
    el('feGaussianBlur', { stdDeviation: '2.2' }, soft);
    // funnels fade toward their wide ends, as in the original
    var fg = el('linearGradient', { id: uid + 'f', x1: '0', y1: '0', x2: '0', y2: '1' }, defs);
    el('stop', { offset: '0', 'stop-color': C.glow, 'stop-opacity': '0.95' }, fg);
    el('stop', { offset: '0.55', 'stop-color': C.glow, 'stop-opacity': '0.85' }, fg);
    el('stop', { offset: '1', 'stop-color': C.glow, 'stop-opacity': '0.25' }, fg);

    // Glow funnels, wide trumpets as in the original: a narrow neck under the upper ring
    // flaring out into the ring below.
    var glow = el('g', { filter: 'url(#' + uid + 's)' }, svg);
    var funnels = [
      // top: neck under the top loop, flaring across the middle ring
      'M-38 -101 Q-28 -70 -48 -46 Q-74 -24 -112 -10 Q0 26 112 -10 Q74 -24 48 -46 Q28 -70 38 -101 Q0 -92 -38 -101 Z',
      // lower left: neck under the left lobe, flaring down and out to the bottom ring
      'M-98 12 Q-58 22 -32 12 Q-34 52 -16 84 Q-8 100 -2 110 Q-90 126 -176 104 Q-150 80 -122 58 Q-96 40 -98 12 Z',
      // lower right
      'M98 12 Q58 22 32 12 Q34 52 16 84 Q8 100 2 110 Q90 126 176 104 Q150 80 122 58 Q96 40 98 12 Z'
    ];
    var funnelEls = funnels.map(function (d) { return el('path', { d: d, fill: 'url(#' + uid + 'f)' }, glow); });

    // dashed cone
    var cone = el('g', { fill: 'none', stroke: C.cone, 'stroke-width': 1.2 * S, 'stroke-dasharray': (4.5 * S) + ' ' + (4.5 * S), 'stroke-linecap': 'round' }, svg);
    var rings = [RING.top, RING.mid, RING.bot].map(function (r) { return el('ellipse', { cx: 0, cy: r.cy, rx: r.rx, ry: r.ry }, cone); });
    el('path', { d: 'M-76 -112 Q-104 -60 -140 -4 Q-170 50 -190 112 M76 -112 Q104 -60 140 -4 Q170 50 190 112' }, cone);

    // micro-noise strands, drawn in each ring's plane: many at the bottom, a few faint in the middle
    var R = rng(11);
    function strands(n, ring, r0, spread, amp, op) {
      var g = el('g', { fill: 'none', stroke: C.noise, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, svg), list = [];
      for (var i = 0; i < n; i++) {
        list.push({
          el: el('path', { 'stroke-width': ((0.5 + R() * 0.7) * Math.sqrt(S)).toFixed(2), opacity: (op * (0.5 + R() * 0.5)).toFixed(2) }, g),
          a: R() * TAU, span: 0.8 + R() * 1.5, r: r0 + (R() - 0.5) * spread,
          k: 3 + Math.floor(R() * 5), ph: R() * TAU, sp: 0.5 + R() * 1.4, drift: (R() - 0.5) * 0.25, ring: ring, amp: amp
        });
      }
      return list;
    }
    var noise = strands(28, RING.bot, 140, 90, 12, 0.75).concat(strands(9, RING.mid, 96, 50, 7, 0.4));

    // rising motes up the funnels
    var motes = [];
    var mg = el('g', { fill: C.mote }, svg);
    for (var m = 0; m < 14; m++) {
      motes.push({ el: el('circle', { r: (0.9 + R() * 1.3).toFixed(2) }, mg), lower: m < 10, side: R() < 0.5 ? -1 : 1, x0: R(), period: 3.5 + R() * 3, ph: R() });
    }

    // the curves: a bold base line, then light flowing along it at unrelated speeds
    var curves = [
      { f: topLoop, w: 3.2, comets: [[0.047, 0.0]], tail: 0.17 },
      { f: midLoop, w: 3.1, comets: [[0.071, 0.0], [0.058, 0.37]], tail: 0.12 },
      { f: function (t) { return bottomStrand(0, t); }, w: 3.0, comets: [[0.083, 0.12]], tail: 0.1 },
      { f: function (t) { return bottomStrand(1, t); }, w: 3.0, comets: [[-0.121, 0.55]], tail: 0.14 },
      { f: function (t) { return bottomStrand(2, t); }, w: 3.0, comets: [[0.137, 0.81]], tail: 0.14 }
    ];
    curves.forEach(function (L) {
      L.w *= S;
      L.base = el('path', { fill: 'none', stroke: 'url(#' + uid + 'g)', 'stroke-width': L.w, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', pathLength: 1 }, svg);
      L.layers = [];
      L.comets.forEach(function (cm) {
        // a soft glow, then a tail in three steps that brighten toward the head
        [[L.w * 2.8, 0.2, 1.0, true], [L.w * 1.25, 0.35, 1.0], [L.w * 1.25, 0.6, 0.55], [L.w * 1.4, 0.95, 0.22]].forEach(function (s) {
          var p = el('path', { fill: 'none', stroke: C.comet, 'stroke-width': s[0], 'stroke-linecap': 'round', 'stroke-linejoin': 'round', pathLength: 1, opacity: s[1] }, svg);
          if (s[3]) p.setAttribute('filter', 'url(#' + uid + 'b)');
          L.layers.push({ el: p, speed: cm[0], off: cm[1], frac: s[2] });
        });
      });
    });

    host.textContent = '';
    host.appendChild(svg);

    function frame(t) {
      rings.forEach(function (r, i) { r.setAttribute('stroke-dashoffset', (-t * (2 + i)).toFixed(2)); });
      funnelEls.forEach(function (f, i) { f.setAttribute('opacity', (0.85 + 0.15 * Math.sin(t * 0.6 + i * 2.1)).toFixed(3)); });

      curves.forEach(function (L) {
        var d = L.f(t);
        L.base.setAttribute('d', d);
        L.layers.forEach(function (ly) {
          ly.el.setAttribute('d', d);
          var len = L.tail * ly.frac;
          var head = ((t * ly.speed + ly.off) % 1 + 1) % 1;
          if (ly.speed < 0) {
            // running backwards: the tail trails behind on the other side
            ly.el.setAttribute('stroke-dasharray', len.toFixed(4) + ' ' + (1 - len).toFixed(4));
            ly.el.setAttribute('stroke-dashoffset', (-head).toFixed(4));
          } else {
            ly.el.setAttribute('stroke-dasharray', len.toFixed(4) + ' ' + (1 - len).toFixed(4));
            ly.el.setAttribute('stroke-dashoffset', (len - head).toFixed(4));
          }
        });
      });

      noise.forEach(function (n) {
        var k = tilt(n.ring), d = '', a0 = n.a + t * n.drift;
        for (var i = 0; i <= 22; i++) {
          var u = i / 22, a = a0 + u * n.span, w = n.amp * Math.sin(u * n.k * TAU + t * n.sp * 2.4 + n.ph) * Math.sin(u * Math.PI);
          d += (i ? 'L' : 'M') + ((n.r + w) * Math.cos(a)).toFixed(1) + ' ' + (n.ring.cy + k * (n.r + w) * Math.sin(a)).toFixed(1);
        }
        n.el.setAttribute('d', d);
      });

      motes.forEach(function (o) {
        var u = ((t / o.period + o.ph) % 1);
        var y0 = o.lower ? 100 : -12, y1 = o.lower ? 14 : -100;
        var y = y0 + (y1 - y0) * u, f = (y - y1) / (y0 - y1);     // 0 at the neck, 1 at the wide end
        var x = o.lower ? o.side * (62 + 50 * f) + (o.x0 - 0.5) * (40 + 90 * f)
                        : (o.x0 - 0.5) * (60 + 180 * (1 - f) * 0 + 160 * (1 - u));
        x += 3 * Math.sin(t * 1.7 + o.ph * 9);
        o.el.setAttribute('cx', x.toFixed(1));
        o.el.setAttribute('cy', y.toFixed(1));
        o.el.setAttribute('opacity', (Math.sin(u * Math.PI) * 0.75).toFixed(2));
      });
    }

    if (reduce) { frame(4.2); return; }

    var running = false, visible = true, t0 = null, last = 0, raf = 0;
    function loop(now) {
      if (t0 === null) t0 = now - last * 1000;
      last = (now - t0) / 1000;
      frame(last);
      raf = requestAnimationFrame(loop);
    }
    function update() {
      var go = visible && !document.hidden;
      if (go && !running) { running = true; t0 = null; raf = requestAnimationFrame(loop); }
      if (!go && running) { running = false; cancelAnimationFrame(raf); }
    }
    frame(0);
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) { visible = es[0].isIntersecting; update(); }).observe(host);
    }
    document.addEventListener('visibilitychange', update);
    update();
  }

  function init() {
    var hosts = document.querySelectorAll('[data-ret-emblem]');
    for (var i = 0; i < hosts.length; i++) mount(hosts[i]);
  }
  window.RETEmblem = { mount: mount };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
