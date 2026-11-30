(() => {
  const guide=document.querySelector('.section-guide');
  if(!guide)return;
  const links=[...guide.querySelectorAll('a[href^="#"]')];
  const sections=links.map(a=>document.getElementById(a.hash.slice(1)));
  const toggle=guide.querySelector('.section-guide-toggle');
  const current=document.getElementById('section-guide-current');
  function open(value){guide.classList.toggle('is-open',value);toggle.setAttribute('aria-expanded',String(value));}
  function update(){
    const probe=Math.min(innerHeight*.25,170);let active=0;
    sections.forEach((section,i)=>{if(section&&section.getBoundingClientRect().top<=probe)active=i;});
    if(scrollY+innerHeight>=document.documentElement.scrollHeight-3)active=links.length-1;
    links.forEach((link,i)=>{if(i===active)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current');});
    current.textContent=links[active].textContent;
  }
  let scheduled=false;
  function schedule(){if(scheduled)return;scheduled=true;requestAnimationFrame(()=>{scheduled=false;update();});}
  toggle.addEventListener('click',()=>open(toggle.getAttribute('aria-expanded')!=='true'));
  links.forEach(link=>link.addEventListener('click',()=>open(false)));
  guide.addEventListener('keydown',event=>{if(event.key==='Escape'){open(false);toggle.focus();}});
  document.addEventListener('click',event=>{if(!guide.contains(event.target))open(false);});
  addEventListener('scroll',schedule,{passive:true});
  addEventListener('resize',schedule);
  addEventListener('hashchange',schedule);
  new ResizeObserver(schedule).observe(document.querySelector('main'));
  update();
})();

(() => {
  const button = document.getElementById('cite-copy');
  const code = document.getElementById('paper-bibtex');
  const status = document.getElementById('cite-copy-status');
  if (!button || !code || !status) return;
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      status.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = 'BibTeX selected. Copy it with your keyboard.';
    }
  });
})();
