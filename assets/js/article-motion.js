/* Section headings enter once; body copy and plots are always fully visible and still.
   (Figure 1's animation now lives in ret-pipeline.js.) */
(() => {
  'use strict';
  if (!('IntersectionObserver' in window) || !Element.prototype.animate) return;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');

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
    if (reduced.matches) {
      for (const animation of entrances) animation.cancel();
      entrances.clear();
    }
  });
})();
