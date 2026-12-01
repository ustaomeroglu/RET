/* One explanatory animation; no experimental values or trace playback are changed. */
(() => {
  'use strict';
  if (!('IntersectionObserver' in window) || !Element.prototype.animate) return;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const mobile = matchMedia('(max-width: 650px)');
  const intro = document.querySelector('.teaser-intro');
  const image = intro?.querySelector('.teaser-pipeline-desktop');
  const heading = intro?.querySelector('h2');
  if (!image || !heading) return;

  const headingRow = document.createElement('div');
  headingRow.className = 'pipeline-motion-heading';
  heading.before(headingRow);
  headingRow.append(heading);
  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'pipeline-motion-toggle';
  toggle.textContent = 'Play pipeline';
  toggle.hidden = reduced.matches;
  headingRow.append(toggle);

  const stage = document.createElement('div');
  stage.className = 'pipeline-motion-stage';
  image.before(stage);
  stage.append(image);
  const svgNS = 'http://www.w3.org/2000/svg';
  const overlay = document.createElementNS(svgNS, 'svg');
  overlay.setAttribute('viewBox', '0 0 960 154');
  overlay.setAttribute('class', 'pipeline-motion-overlay');
  overlay.setAttribute('aria-hidden', 'true');
  overlay.setAttribute('focusable', 'false');
  stage.append(overlay);
  function shape(tag, attrs) {
    const node = document.createElementNS(svgNS, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    overlay.append(node);
    return node;
  }
  const documentLines = shape('path', {d:'M71 67H85M71 75H85M71 83H81', fill:'none', stroke:'#0072b2', 'stroke-width':2.2});
  const connectors = ['M113 70H262','M342 70H451','M550 70H809'].map(d =>
    shape('path', {d, fill:'none', stroke:'#0072b2', 'stroke-width':2.8, 'stroke-linecap':'round', pathLength:100, 'stroke-dasharray':'15 120'})
  );
  const retRing = shape('ellipse', {cx:501, cy:70, rx:48, ry:33, fill:'none', stroke:'#0072b2', 'stroke-width':1.5});
  function network(offset) {
    return [[278,[53,70,87]],[303,[46,62,78,94]],[328,[53,70,87]]].map(([x, ys]) =>
      ys.map(y => shape('circle', {cx:x+offset, cy:y, r:3.8, fill:offset && ((x===278 && y===53) || (x===303 && y===62) || (x===328 && y===70)) ? '#b45143' : '#0072b2'}))
    );
  }
  const earlierNodes = network(0);
  const updatedNodes = network(551);
  const exploitPath = shape('path', {d:'M829 53L854 62L879 70', fill:'none', stroke:'#b45143', 'stroke-width':2.3});

  let animations = [];
  let generation = 0;
  let started = false;
  let active = false;
  let manualPause = false;
  let inView = false;
  function animate(node, frames, delay, duration) {
    const animation = node.animate(frames, {delay, duration, easing:'ease-in-out', fill:'none'});
    animations.push(animation);
    return animation;
  }
  const pulse = [{opacity:0},{opacity:0.85,offset:0.38},{opacity:0.85,offset:0.65},{opacity:0}];
  function flow(node, delay, duration) {
    animate(node, [
      {opacity:0, strokeDashoffset:30},
      {opacity:1, strokeDashoffset:12, offset:0.16},
      {opacity:1, strokeDashoffset:-94, offset:0.85},
      {opacity:0, strokeDashoffset:-114}
    ], delay, duration);
  }
  function sync() {
    if (!active) return;
    const paused = manualPause || !inView || document.hidden;
    for (const animation of animations) {
      if (animation.playState !== 'finished') paused ? animation.pause() : animation.play();
    }
    toggle.textContent = paused ? 'Resume pipeline' : 'Pause pipeline';
    intro.dataset.motionState = paused ? 'paused' : 'playing';
  }
  function stop() {
    generation++;
    for (const animation of animations) animation.cancel();
    animations = [];
    active = false;
    toggle.textContent = 'Replay pipeline';
    intro.dataset.motionState = 'complete';
  }
  function start() {
    if (reduced.matches) return;
    stop();
    started = true;
    active = true;
    manualPause = false;
    const thisRun = generation;
    if (mobile.matches) {
      const nodes = intro.querySelectorAll('.teaser-pipeline-mobile .ret-pipeline-node');
      const arrows = intro.querySelectorAll('.teaser-pipeline-mobile .ret-pipeline-arrow');
      nodes.forEach((node, i) => {
        const icon = node.querySelector('svg, img');
        if (icon) animate(icon, [
          {transform:'scale(1)'},
          {transform:'scale(1.08)', offset:0.45},
          {transform:'scale(1)'}
        ], i*1150, 900);
      });
      arrows.forEach((arrow, i) => animate(arrow,
        [{opacity:1},{opacity:0.4,offset:0.25},{opacity:1}], 450+i*1150, 850));
      const uses = intro.querySelector('.ret-pipeline-uses');
      if (uses) animate(uses, [{opacity:1},{opacity:0.55},{opacity:1}], 4100, 700);
    } else {
      animate(documentLines, pulse, 0, 750);
      flow(connectors[0], 350, 1000);
      earlierNodes.forEach((column, i) => column.forEach(node => animate(node, pulse, 1050+i*180, 650)));
      flow(connectors[1], 1650, 900);
      animate(retRing, pulse, 2200, 1200);
      flow(connectors[2], 2850, 1250);
      updatedNodes.forEach((column, i) => column.forEach(node => animate(node, pulse, 3800+i*180, 600)));
      animate(exploitPath, pulse, 4200, 600);
    }
    Promise.all(animations.map(a => a.finished)).then(() => {
      if (generation === thisRun) stop();
    }).catch(() => { /* Cancellation restores the static illustration. */ });
    sync();
  }
  toggle.addEventListener('click', () => {
    if (!active) start();
    else { manualPause = !manualPause; sync(); }
  });
  // Observe the compact diagram, not the much taller interactive figure below it.
  const pipelineObserver = new IntersectionObserver(entries => {
    inView = entries[0].isIntersecting;
    if (inView && !started && !reduced.matches) start();
    else sync();
  }, {threshold:0.22});
  pipelineObserver.observe(intro);
  document.addEventListener('visibilitychange', sync);
  mobile.addEventListener('change', () => { if (active) stop(); });

  // Headings enter once; body copy and plots are always fully visible and still.
  const entrances = new Set();
  const headingObserver = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      headingObserver.unobserve(entry.target);
      if (reduced.matches) continue;
      const animation = entry.target.animate([
        {opacity:0.65, transform:'translateY(6px)'},
        {opacity:1, transform:'translateY(0)'}
      ], {duration:380, easing:'cubic-bezier(.2,.7,.2,1)'});
      entrances.add(animation);
      animation.finished.then(() => entrances.delete(animation)).catch(() => {});
    }
  }, {threshold:0.5});
  document.querySelectorAll('main .section h2').forEach(node => headingObserver.observe(node));
  reduced.addEventListener('change', () => {
    toggle.hidden = reduced.matches;
    if (reduced.matches) {
      stop();
      for (const animation of entrances) animation.cancel();
      entrances.clear();
    }
  });
})();
