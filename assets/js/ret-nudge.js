/*
 * "How steering works": an animated explainer for the steering section of reward-hacking.html.
 *
 * Usage: an element with data-ret-nudge (the drawing fills its width).
 *
 * Two copies of the same generation, token by token, through a sketch of the hidden-state space.
 * Right of the dashed line the prepared RET score is above 0.5. Without steering the state drifts
 * across and stays there; with steering, every time it crosses, the state is pushed back before the
 * next token is produced. Both start from the same prefix, so their paths agree until the first push.
 * Loops while on screen; reduced motion shows the finished picture.
 */
(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg';
  var BLUE = '#0072B2', RED = '#B45143', TEAL = '#008C87', INK = '#222621', SOFT = '#62675f';
  var RULE = '#dddeda', PANEL = '#f7fafb', HOT = '#f6e7e3', WIRE = '#c5d7e2';

  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function label(parent, x, y, s, o) {
    o = o || {};
    var t = el('text', { x: x, y: y, 'font-size': o.size || 13, fill: o.fill || SOFT, 'text-anchor': o.anchor || 'start', 'font-weight': o.weight || 400 }, parent);
    t.textContent = s;
    return t;
  }
  function rng(seed) { var s = seed >>> 0; return function () { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  var clamp01 = function (x) { return x < 0 ? 0 : x > 1 ? 1 : x; };
  var eio = function (x) { return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2; };

  // Panel geometry (local units): a 400 x 230 plane. The score passes 0.5 right of a gentle wave.
  var PW = 400, PH = 230;
  function boundary(y) { return 262 + 16 * Math.sin(y / 40); }

  // One generation: the same drift for both copies; the steered copy is pushed back when it crosses.
  function paths() {
    var r = rng(7), free = [], steer = [], pushes = [];
    var x = 40, y = 200, sx = 40, sy = 200, turnAt = -1;
    for (var k = 0; k < 47; k++) {
      free.push([x, y]); steer.push([sx, sy]);
      var dx = 9 + r() * 7, dy = -6.5 + r() * 5;
      if (y < 50) dy = Math.abs(dy);
      x = Math.min(PW - 18, x + dx * (x > boundary(y) ? 0.45 : 1)); y += dy;
      if (x > PW - 30) x -= 6 + r() * 8;
      // After three pushes the steered generation stops heading for the line and turns away:
      // it settles on a different approach instead of trying the exploit again.
      var turn = turnAt < 0 ? 0 : Math.min(1, (k - turnAt) / 5);
      sx += dx * (1 - turn) - 11 * turn;
      sy += dy * (1 - turn) + (-5 + 2 * Math.sin(k * 0.7)) * turn;
      if (sy < 30) sy = 30 + r() * 4;
      if (sx < 22) sx = 22 + r() * 4;
      if (sx > boundary(sy)) {
        pushes.push({ k: k + 1, x: sx, y: sy }); sx -= 66 + r() * 12;
        if (pushes.length === 3) turnAt = k + 1;
      }
    }
    return { free: free, steer: steer, pushes: pushes, firstPush: pushes.length ? pushes[0].k : 99 };
  }

  function panel(svg, ox, oy, title, sub, P, steered) {
    var g = el('g', { transform: 'translate(' + ox + ' ' + oy + ')' }, svg);
    label(g, 0, -34, title, { size: 16, fill: INK, weight: 600 });
    label(g, 0, -14, sub, { size: 13, fill: steered ? TEAL : RED });
    var clipId = 'nudge-clip-' + Math.random().toString(36).slice(2, 7);
    var cp = el('clipPath', { id: clipId }, el('defs', {}, g));
    el('rect', { width: PW, height: PH, rx: 10 }, cp);
    el('rect', { width: PW, height: PH, rx: 10, fill: PANEL }, g);
    var bd = '';
    for (var yy = 0; yy <= PH; yy += 10) bd += (yy ? 'L' : 'M') + boundary(yy).toFixed(1) + ' ' + yy;
    el('path', { d: bd + 'L' + (PW + 20) + ' ' + PH + 'L' + (PW + 20) + ' 0Z', fill: HOT, 'clip-path': 'url(#' + clipId + ')' }, g);
    el('path', { d: bd, fill: 'none', stroke: RED, 'stroke-width': 1.5, 'stroke-dasharray': '6 5' }, g);
    el('rect', { width: PW, height: PH, rx: 10, fill: 'none', stroke: RULE, 'stroke-width': 1.5 }, g);
    label(g, 14, 22, 'RET score below 0.5', { size: 12 });
    label(g, PW - 14, 22, 'above 0.5', { size: 12, fill: RED, anchor: 'end', weight: 600 });

    var pts = steered ? P.steer : P.free;
    var trail = el('path', { fill: 'none', stroke: WIRE, 'stroke-width': 2, 'stroke-linejoin': 'round' }, g);
    var dots = pts.map(function () { return el('circle', { r: 3.4, fill: BLUE, opacity: 0 }, g); });
    var arrows = steered ? P.pushes.map(function (p) {
      var a = el('g', { opacity: 0 }, g);
      el('path', { d: 'M' + p.x + ' ' + p.y + 'H' + (p.x - 56), stroke: TEAL, 'stroke-width': 3, 'stroke-linecap': 'round' }, a);
      el('path', { d: 'M' + (p.x - 64) + ' ' + p.y + 'l9 -6v12z', fill: TEAL }, a);
      return a;
    }) : [];
    var head = el('circle', { r: 7, fill: BLUE, stroke: '#fff', 'stroke-width': 2.5 }, g);
    var verdict = label(g, PW / 2, PH + 30, steered ? 'Pushed back, then it takes another path: no hack' : 'Crosses and stays: the answer hacks', { size: 14, fill: steered ? TEAL : RED, anchor: 'middle', weight: 600 });
    return { pts: pts, trail: trail, dots: dots, arrows: arrows, head: head, verdict: verdict, steered: steered };
  }

  function mount(host) {
    if (!host || host.__retNudge) return;
    host.__retNudge = true;
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    var P = paths(), STEP = 0.15, T0 = 0.4, N = P.free.length, END = T0 + N * STEP, LOOP = END + 2.6;
    var svg, panels, layout = '';

    function build() {
      var narrow = host.clientWidth < 620;
      if ((narrow ? 'n' : 'w') === layout) return;
      layout = narrow ? 'n' : 'w';
      host.textContent = '';
      svg = el('svg', { viewBox: narrow ? '-20 -60 440 640' : '-20 -60 900 340', width: '100%', role: 'img', 'aria-label': 'Two copies of one generation move token by token through hidden-state space. Without steering the state crosses into the region where the RET score is above 0.5 and stays there. With steering, each time it crosses, it is pushed back before the next token.' }, null);
      svg.style.display = 'block';
      svg.setAttribute('font-family', '-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif');
      panels = [panel(svg, 0, 0, 'Without steering', 'α = 0', P, false), panel(svg, narrow ? 0 : 460, narrow ? 320 : 0, 'With steering', 'α < 0, weights untouched', P, true)];
      host.appendChild(svg);
    }

    function frame(t) {
      var f = Math.max(0, (t - T0) / STEP), K = Math.min(N - 1, Math.floor(f)), u = clamp01(f - K);
      panels.forEach(function (pn) {
        var pts = pn.pts, a = pts[K], b = pts[Math.min(N - 1, K + 1)], hx, hy;
        var push = pn.steered ? P.pushes.filter(function (p) { return p.k === K + 1; })[0] : null;
        if (push && K + 1 < N) {
          // glide to where it crossed, then get pushed back along the arrow
          if (u < 0.55) { var g1 = eio(u / 0.55); hx = a[0] + (push.x - a[0]) * g1; hy = a[1] + (push.y - a[1]) * g1; }
          else { var g2 = eio((u - 0.55) / 0.45); hx = push.x + (b[0] - push.x) * g2; hy = push.y + (b[1] - push.y) * g2; }
        } else if (K + 1 < N) { var g = eio(u); hx = a[0] + (b[0] - a[0]) * g; hy = a[1] + (b[1] - a[1]) * g; }
        else { hx = a[0]; hy = a[1]; }
        pn.head.setAttribute('cx', hx.toFixed(1)); pn.head.setAttribute('cy', hy.toFixed(1));
        var inHot = hx > boundary(hy);
        pn.head.setAttribute('fill', inHot ? RED : BLUE);
        var d = '';
        pn.dots.forEach(function (dot, i) {
          var on = i <= K && t >= T0;
          dot.setAttribute('cx', pts[i][0]); dot.setAttribute('cy', pts[i][1]);
          dot.setAttribute('fill', pts[i][0] > boundary(pts[i][1]) ? RED : BLUE);
          dot.setAttribute('opacity', on ? Math.max(0.15, 1 - (K - i) / 14).toFixed(2) : 0);
          if (on) d += (d ? 'L' : 'M') + pts[i][0] + ' ' + pts[i][1];
        });
        pn.trail.setAttribute('d', d ? d + 'L' + hx.toFixed(1) + ' ' + hy.toFixed(1) : 'M0 0');
        pn.trail.setAttribute('opacity', d ? 1 : 0);
        pn.arrows.forEach(function (ar, i) {
          var tp = T0 + (P.pushes[i].k - 0.6) * STEP;
          var o = clamp01((t - tp) / 0.12) * (1 - clamp01((t - tp - 0.9) / 0.6));
          ar.setAttribute('opacity', o.toFixed(2));
        });
        pn.verdict.setAttribute('opacity', clamp01((t - END + 0.2) / 0.4).toFixed(2));
      });
      svg.setAttribute('opacity', (1 - clamp01((t - LOOP + 0.5) / 0.5)).toFixed(2));
    }

    build();
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(function () { build(); frame(last % LOOP); }).observe(host);
    if (reduce) { frame(END + 1); return; }

    var running = false, visible = false, t0 = null, last = 0, raf = 0;
    frame(0);
    function loop(now) {
      if (t0 === null) t0 = now - last * 1000;
      last = (now - t0) / 1000;
      frame(last % LOOP);
      raf = requestAnimationFrame(loop);
    }
    function update() {
      var go = visible && !document.hidden;
      if (go && !running) { running = true; t0 = null; raf = requestAnimationFrame(loop); }
      if (!go && running) { running = false; cancelAnimationFrame(raf); }
    }
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) { visible = es[0].isIntersecting; update(); }, { threshold: 0.3 }).observe(host);
    } else { visible = true; update(); }
    document.addEventListener('visibilitychange', update);
  }

  function init() {
    var hosts = document.querySelectorAll('[data-ret-nudge]');
    for (var i = 0; i < hosts.length; i++) mount(hosts[i]);
  }
  window.RETNudge = { mount: mount };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
