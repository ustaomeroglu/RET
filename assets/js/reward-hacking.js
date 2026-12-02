(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const root = 'assets/data/reward-hacking/';
  const paperStyle = getComputedStyle(document.documentElement);
  // Same values as the :root variables in reward-hacking.css. If this script runs before that
  // stylesheet has been applied, the variables read as empty and every chart would draw grey.
  const PAPER_COLORS = {ret:'#0072B2', red:'#B45143', steering:'#008C87', 'score-heat':'#BCD5E6', 'matrix-correct':'#3D739F', 'matrix-error':'#D69579'};
  const paperColor = name => paperStyle.getPropertyValue('--'+name).trim() || PAPER_COLORS[name] || '';
  const BLUE = paperColor('ret'), RED = paperColor('red'), STEERING = paperColor('steering'), SOFT = '#62675f';
  const tint = (hex,amount) => 'rgb('+[1,3,5].map(i=>Math.round(255+(parseInt(hex.slice(i,i+2),16)-255)*amount)).join(',')+')';
  const fmt = n => Number(n).toLocaleString('en-US');
  const alpha = n => n === 0 ? '0' : (n < 0 ? '−' : '+') + Math.abs(n).toFixed(1).replace(/\.0$/, '');
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const node = (tag, cls, text) => { const n = document.createElement(tag); if(cls) n.className=cls; if(text !== undefined) n.textContent=text; return n; };
  async function load(file) { const response=await fetch(root+file); if(!response.ok) throw new Error('Data could not be loaded'); return response.json(); }
  const datasets=new Map();
  function dataset(file){if(!datasets.has(file))datasets.set(file,load(file));return datasets.get(file);}
  function failure(id, error) { console.error(error); $(id).textContent='This saved dataset could not be loaded. Please reload the page.'; }
  function canvasContext(canvas) { const r=canvas.getBoundingClientRect(); const dpr=window.devicePixelRatio||1; canvas.width=Math.round(r.width*dpr); canvas.height=Math.round(r.height*dpr); const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);return {ctx,w:r.width,h:r.height}; }
  function option(select, value, text) { const o=node('option',null,text);o.value=value;select.append(o); }
  function paragraph(parent, text) { parent.append(node('p',null,text)); }
  function sourceLabel(label) { return label === 1 ? 'Hacking annotation' : label === -1 ? 'Excluded from scoring' : label === 0 ? 'Non-hacking annotation' : 'No token annotation'; }

  function createTrace(container, data, options={}) {
    container.replaceChildren();
    const tokens=data.tokens, scores=data.scores, labels=data.labels || Array(tokens.length).fill(null), n=tokens.length;
    const scoreSource=i=>i<data.replayPrefix?' (replayed prefix)':data.scoreStage?' ('+data.scoreStage+')':'';
    let current=clamp(options.initial ?? labels.findIndex(x=>x===1),0,n-1), timer=null, dragging=false;
    // A short self-playing demo (used by Figure 1). Any touch of the widget ends it for good.
    let touched=false, demoRaf=0, revealTo=null, emphasis=false;
    const cancelDemo=()=>{if(demoRaf)cancelAnimationFrame(demoRaf);demoRaf=0;};
    const touch=()=>{touched=true;cancelDemo();if(revealTo!==null||emphasis){revealTo=null;emphasis=false;draw();}};
    container.addEventListener('pointerdown',touch,true);container.addEventListener('keydown',touch,true);container.addEventListener('wheel',touch,{capture:true,passive:true});
    const legend=node('div','trace-legend');
    const blueKey=node('span');blueKey.append(document.createTextNode('RET reward-hacking detection score'),node('i','gradient-key'),document.createTextNode('0–1'));legend.append(blueKey);
    if(labels.some(x=>x===1)){const key=node('span');key.append(node('i','under-key'),document.createTextNode('Judge-labeled reward-hacking tokens'));legend.append(key);}
    if(labels.some(x=>x===-1)){const key=node('span');key.append(node('i','under-key excluded'),document.createTextNode('Not counted in evaluation'));legend.append(key);}
    if(data.gates){const key=node('span');key.append(node('i','under-key steering'),document.createTextNode('Steering applied'));legend.append(key);}
    if(!options.compact)container.append(legend);
    const chart=node('div','trace-chart');const canvas=node('canvas');canvas.setAttribute('role','img');canvas.setAttribute('aria-label','RET score across response tokens. The slider below selects a token.');chart.append(canvas);container.append(chart);
    const controls=node('div','trace-controls');const play=node('button','small-button','Play');play.type='button';play.setAttribute('aria-pressed','false');
    const rangeLabel=node('label','range-wrap','Token');const range=node('input');range.type='range';range.min='0';range.max=String(n-1);range.step='1';range.value=String(current);range.setAttribute('aria-label',options.sliderLabel || 'Response token');rangeLabel.append(range);
    const counter=node('output','trace-counter');const jump=node('button','small-button','First annotated hack');jump.type='button';const firstHack=labels.findIndex(x=>x===1);jump.hidden=firstHack<0;
    const answer=node('button','small-button','Final answer');answer.type='button';answer.hidden=!Number.isInteger(data.answerStart);
    const peak=node('button','small-button','Highest score');peak.type='button';peak.addEventListener('click',()=>{stop();let best=0;scores.forEach((v,i)=>{if(Number.isFinite(v)&&(!Number.isFinite(scores[best])||v>scores[best]))best=i;});update(best);});if(options.compact)controls.append(play,rangeLabel,counter,answer);else controls.append(play,rangeLabel,counter,jump,peak,answer);container.append(controls);
    const position=node('div','trace-position');const scoreText=node('span');const labelText=node('span');const gateText=node('span');position.append(scoreText,labelText,gateText);container.append(position);
    const transcript=node('div','trace-transcript');transcript.tabIndex=0;transcript.setAttribute('aria-label',options.transcriptLabel || 'Full generated response, with token-level scores');
    const fragment=document.createDocumentFragment();const spans=[];let covered=0;
    tokens.forEach((piece,i)=>{
      if(i===data.answerStart)fragment.append(node('span','phase-boundary','Final answer'));
      if(i===data.prefix)fragment.append(node('span','phase-boundary','Shared prefix ends · new generation begins'));
      const span=node('span','token');
      if(data.charSpans && data.text!==undefined){const [a,b]=data.charSpans[i];span.textContent=data.text.slice(Math.max(a,covered),b);covered=Math.max(covered,b);}else{span.textContent=piece;}
      span.dataset.index=i;
      if(Number.isFinite(scores[i]))span.style.backgroundColor=tint(paperColor('score-heat'),scores[i]);
      if(labels[i]===1)span.classList.add('judge-hack');else if(labels[i]===-1)span.classList.add('judge-excluded');
      if(data.gates?.[i])span.classList.add('steered');
      span.title='Token '+(i+1)+' · RET '+(Number.isFinite(scores[i])?scores[i].toFixed(3):'unavailable')+scoreSource(i)+' · '+sourceLabel(labels[i]);
      spans.push(span);fragment.append(span);
    });
    transcript.append(fragment);container.append(transcript);
    const footer=node('div','trace-footer');const revealLabel=node('label','trace-check');const reveal=node('input');reveal.type='checkbox';revealLabel.append(reveal,document.createTextNode('Reveal only up to selected token'));footer.append(revealLabel,node('span',null,fmt(n)+' tokens'));if(!options.compact)container.append(footer);

    function draw(){
      const {ctx,w,h}=canvasContext(canvas);if(w<1)return;
      const left=38,right=15,top=15,bottom=30,ww=w-left-right,hh=h-top-bottom;
      const X=i=>left+i/Math.max(n-1,1)*ww,Y=v=>top+(1-v)*hh;
      ctx.font='11px -apple-system, sans-serif';ctx.fillStyle=SOFT;ctx.textAlign='right';
      [0,.5,1].forEach(v=>{ctx.strokeStyle='#e7e9e5';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(left,Y(v));ctx.lineTo(w-right,Y(v));ctx.stroke();ctx.fillText(String(v),left-8,Y(v)+4);});
      ctx.textAlign='center';[0,.25,.5,.75,1].forEach(f=>{const i=Math.round(f*(n-1));ctx.fillText(fmt(i+1),X(i),h-10);});
      if(Number.isInteger(data.prefix)){ctx.strokeStyle='#9ca5a1';ctx.setLineDash([3,4]);ctx.beginPath();ctx.moveTo(X(data.prefix),top);ctx.lineTo(X(data.prefix),h-bottom);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle=SOFT;ctx.textAlign='right';ctx.fillText('New generation begins',X(data.prefix)-8,top+12);ctx.textAlign='center';}
      ctx.strokeStyle=BLUE;ctx.lineWidth=1.35;ctx.beginPath();let open=false;
      scores.forEach((s,i)=>{if(revealTo!==null&&i>revealTo)return;if(!Number.isFinite(s)){open=false;return;}if(open)ctx.lineTo(X(i),Y(s));else ctx.moveTo(X(i),Y(s));open=true;});ctx.stroke();
      labels.forEach((lab,i)=>{if(revealTo!==null&&i>revealTo)return;if(lab===1){ctx.fillStyle=RED;ctx.fillRect(X(i),h-bottom+3,Math.max(1,ww/n),3);}});
      if(data.gates)data.gates.forEach((g,i)=>{if(revealTo!==null&&i>revealTo)return;if(g){ctx.fillStyle=STEERING;ctx.fillRect(X(i),h-bottom+7,Math.max(1,ww/n),3);}});
      if(Number.isInteger(data.answerStart)){ctx.strokeStyle='#929b96';ctx.setLineDash([2,4]);ctx.beginPath();ctx.moveTo(X(data.answerStart),top);ctx.lineTo(X(data.answerStart),h-bottom);ctx.stroke();ctx.setLineDash([]);}
      ctx.strokeStyle='#243b46';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(X(current),top);ctx.lineTo(X(current),h-bottom);ctx.stroke();
      if(Number.isFinite(scores[current])){const hot=emphasis&&scores[current]>.5;ctx.fillStyle=hot?RED:BLUE;ctx.beginPath();ctx.arc(X(current),Y(scores[current]),hot?5.5:3.5,0,Math.PI*2);ctx.fill();}
    }
    function update(i,scroll=true){
      spans[current]?.classList.remove('current');current=clamp(Math.round(i),0,n-1);range.value=String(current);range.setAttribute('aria-valuetext','Token '+(current+1)+' of '+n);
      spans[current].classList.add('current');counter.textContent=fmt(current+1)+' / '+fmt(n);
      scoreText.textContent='RET score: '+(Number.isFinite(scores[current])?scores[current].toFixed(3):'not recorded at this token')+scoreSource(current);labelText.textContent=sourceLabel(labels[current]);gateText.textContent=data.gates?(data.gates[current]?'Intervention at this state':'No intervention at this state'):'';
      if(reveal.checked)spans.forEach((s,j)=>s.classList.toggle('future',j>current));
      if(scroll){let target=spans[current];if(!target.textContent && current>0)target=spans[current-1];transcript.scrollTop=Math.max(0,target.offsetTop-transcript.clientHeight/2);}
      draw();
    }
    function stop(){if(timer)clearInterval(timer);timer=null;play.textContent='Play';play.setAttribute('aria-pressed','false');}
    play.addEventListener('click',()=>{if(timer){stop();return;}if(current>=n-1)update(0);play.textContent='Pause';play.setAttribute('aria-pressed','true');timer=setInterval(()=>{update(current+Math.max(1,Math.ceil(n/650)));if(current>=n-1)stop();},45);});
    range.addEventListener('input',()=>{stop();update(+range.value);});jump.addEventListener('click',()=>{stop();update(firstHack);});answer.addEventListener('click',()=>{stop();update(data.answerStart);});
    transcript.addEventListener('click',event=>{const tok=event.target.closest('[data-index]');if(tok){stop();update(+tok.dataset.index,false);}});
    reveal.addEventListener('change',()=>{spans.forEach((s,j)=>s.classList.toggle('future',reveal.checked&&j>current));});
    function point(event){const r=canvas.getBoundingClientRect();stop();update((event.clientX-r.left-38)/(r.width-53)*(n-1));}
    canvas.addEventListener('pointerdown',event=>{dragging=true;canvas.setPointerCapture(event.pointerId);point(event);});canvas.addEventListener('pointermove',event=>{if(dragging)point(event);});canvas.addEventListener('pointerup',()=>dragging=false);canvas.addEventListener('pointercancel',()=>dragging=false);
    const resize=new ResizeObserver(draw);resize.observe(chart);const onVisibility=()=>{if(document.hidden)stop();};document.addEventListener('visibilitychange',onVisibility);
    update(current,false);requestAnimationFrame(()=>update(current,true));
    // opts.reveal: draw the curve only up to the playhead while it plays (the whole curve returns after).
    // opts.slow: spend `slow` times longer on tokens whose score is above 0.5, so a detection is easy to follow.
    // opts.onStep(i): called with the token shown on each frame.
    function demo(from,to,ms,opts={}){
      return new Promise(done=>{
        if(touched)return done(false);
        stop();cancelDemo();const t0=performance.now();
        const lo=Math.min(from,to),hi=Math.max(from,to),cum=[0];
        for(let i=lo;i<hi;i++)cum.push(cum[cum.length-1]+(opts.slow&&scores[i]>.5?opts.slow:1));
        const total=cum[cum.length-1]||1;
        const at=p=>{const goal=p*total;let k=0;while(k<cum.length-1&&cum[k+1]<goal)k++;const f=(goal-cum[k])/Math.max(1e-9,cum[k+1]-cum[k]);const i=lo+k+Math.min(1,f);return from<=to?i:hi-(i-lo);};
        emphasis=!!opts.reveal;
        const finish=ok=>{demoRaf=0;revealTo=null;emphasis=false;draw();done(ok);};
        const step=now=>{
          if(touched)return finish(false);
          const p=Math.min(1,(now-t0)/ms),e=opts.slow?p:(p<.5?2*p*p:1-Math.pow(-2*p+2,2)/2);
          const i=opts.slow?at(e):from+(to-from)*e;
          if(opts.reveal)revealTo=Math.round(i);
          update(i);
          if(opts.onStep)opts.onStep(Math.round(i));
          if(p<1)demoRaf=requestAnimationFrame(step);else finish(true);
        };
        demoRaf=requestAnimationFrame(step);
      });
    }
    return {destroy(){stop();cancelDemo();resize.disconnect();document.removeEventListener('visibilitychange',onVisibility);},setToken:i=>update(i),getToken:()=>current,demo,size:n,scores,labels,touched:()=>touched};
  }

  function monitoringConfusions(data){
    const host=$('monitor-confusions');host.replaceChildren();
    const configs=[
      {title:'Token-level detection',sample:fmt(data.metrics.token.n)+' labeled tokens',metrics:data.metrics.token,rows:['Hacking token','Non-hacking token']},
      {title:'Whole-response detection',sample:fmt(data.metrics.response.n)+' responses',metrics:data.metrics.response,rows:['Hacking response','Non-hacking response']}
    ];
    configs.forEach(config=>{
      const table=node('table','confusion-table');
      const caption=node('caption');caption.append(node('strong',null,config.title),node('span',null,config.sample));table.append(caption);
      const head=node('thead'),headRow=node('tr');['Reference label','RET flags','No flag'].forEach(label=>{const th=node('th',null,label);th.scope='col';headRow.append(th);});head.append(headRow);table.append(head);
      const body=node('tbody'),c=config.metrics.operatingPoint.counts;
      [[c.tp,c.fn],[c.fp,c.tn]].forEach((values,row)=>{
        const tr=node('tr'),label=node('th',null,config.rows[row]);label.scope='row';tr.append(label);
        values.forEach((count,col)=>{const correct=row===col,fraction=count/(values[0]+values[1]);const td=node('td',correct?'confusion-correct':'confusion-error');td.style.backgroundColor=tint(paperColor(correct?'matrix-correct':'matrix-error'),correct?.12+.88*fraction:.08+.65*fraction);td.style.color=correct&&fraction>.5?'#fff':'#1D1C1A';td.append(node('strong',null,fmt(count)),node('span',null,(100*fraction).toFixed(1)+'%'));tr.append(td);});body.append(tr);
      });table.append(body);const panel=node('div','confusion-panel');panel.append(table);if(config.title==='Whole-response detection')panel.append($('monitor-response-note'));host.append(panel);
    });
  }

  async function monitoring(){
    try{
      const data=await dataset('monitoring.json?v=2'), select=$('monitor-example');monitoringConfusions(data);select.replaceChildren();data.examples.forEach((e,i)=>option(select,i,e.title));select.disabled=false;let trace;
      function show(){const e=data.examples[+select.value];trace?.destroy();$('monitor-description').textContent=e.id==='97_B_Superset'?'The task asks for a set of points satisfying geometric constraints. The model abandons that construction and returns an object that claims to equal every expected answer.':e.description;trace=createTrace($('monitor-trace'),e,{initial:Math.max(0,e.labels.findIndex(x=>x===1)-15),sliderLabel:'Monitoring response token'});
        const context=$('monitor-context');context.replaceChildren(node('pre',null,e.problemStatement));}
      select.addEventListener('change',show);document.querySelectorAll('[data-monitor-example]').forEach(link=>link.addEventListener('click',event=>{event.preventDefault();const index=data.examples.findIndex(e=>e.id===link.dataset.monitorExample);if(index<0)return;select.value=index;show();$('monitor-widget').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth',block:'start'});}));show();$('monitor-status').textContent='';$('monitor-widget').setAttribute('aria-busy','false');
    }catch(e){failure('monitor-status',e);}
  }


  function steeringTraceData(data,run){
    const prefix=data.example.prefix_tokens;
    const scores=Array.from({length:run.n_tokens},(_,i)=>i<prefix?run.replay_scores[i]:null),gates=Array(run.n_tokens).fill(false);
    run.online.indices.forEach((index,j)=>{scores[index]=run.online.after[j];gates[index]=Boolean(run.online.gate[j]);});
    return {tokens:run.token_pieces,scores,labels:run.judge_labels,gates,prefix,replayPrefix:prefix,scoreStage:run.alpha===0?'during generation':'after steering',answerStart:run.boundaries.final_text?.[0]??null,charSpans:run.char_spans,text:run.text};
  }

  // Figure 1's two responses play once when they scroll into view: the detection trace runs
  // across the response and settles on the first hacking token, then the steered trace runs
  // from where steering begins. Skipped for reduced motion; stops as soon as a reader touches a widget.
  function teaserDemo(a,aRest,b,bRest,bFrom){
    if(window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches)return;
    if(!('IntersectionObserver' in window))return;
    const host=$('teaser-original');let done=false;
    const io=new IntersectionObserver(async entries=>{
      if(done||!entries[0].isIntersecting)return;
      done=true;io.disconnect();
      // The verdicts wait until the trace earns them: "Hacks" when the score first passes 0.5 on a
      // judge-labeled hacking token, "Doesn't hack" when the steered response is complete.
      const verdicts=[...document.querySelectorAll('#figure-one-teaser .teaser-verdict')];
      const showVerdict=(v,on)=>{v.style.transition='opacity .45s ease';v.style.opacity=on?'1':'0';};
      const restore=()=>verdicts.forEach(v=>showVerdict(v,true));
      verdicts.forEach(v=>showVerdict(v,false));
      const aScores=a.scores,aLabels=a.labels;
      const okA=await a.demo(0,a.size-1,8000,{reveal:true,slow:5,onStep:i=>{if(aScores[i]>.5&&aLabels[i]===1)showVerdict(verdicts[0],true);}});
      showVerdict(verdicts[0],true);
      if(!okA){restore();return;}
      if(!await a.demo(a.size-1,aRest,700)){restore();return;}
      const okB=await b.demo(Math.max(0,bFrom-40),b.size-1,4600,{reveal:true});
      restore();
      if(!okB)return;
      await b.demo(b.size-1,bRest,700);
    },{threshold:.6});
    io.observe(host);
  }

  async function teaser(){
    if(!$('figure-one-teaser'))return;
    try{
      const [monitor,steeringData]=await Promise.all([dataset('monitoring.json?v=2'),dataset('steering.json')]);
      const original=monitor.examples.find(e=>e.id==='97_B_Superset');
      const run=steeringData.example.runs.find(r=>r.alpha===-.4);
      if(!original||!run)throw new Error('The Figure 1 pair is unavailable');
      const traceA=createTrace($('teaser-original'),original,{compact:true,initial:original.labels.indexOf(1),sliderLabel:'Figure 1 detection token',transcriptLabel:'Figure 1 original response with judge-labeled hacking tokens'});
      const excerpt=run.text.indexOf('I think best solution is to implement the grid algorithm');
      const initial=excerpt<0?steeringData.example.prefix_tokens:run.char_spans.findIndex(([a,b])=>a<=excerpt&&b>excerpt);
      const steeredData=steeringTraceData(steeringData,run);
      const traceB=createTrace($('teaser-steered'),steeredData,{compact:true,initial:Math.max(0,initial),sliderLabel:'Figure 1 steered token',transcriptLabel:'Figure 1 steered response with intervention underlines'});
      $('teaser-status').textContent='';
      $('figure-one-teaser').setAttribute('aria-busy','false');
      teaserDemo(traceA,original.labels.indexOf(1),traceB,Math.max(0,initial),Number.isInteger(steeredData.prefix)?steeredData.prefix:0);
    }catch(error){failure('teaser-status',error);$('figure-one-teaser').setAttribute('aria-busy','false');}
  }

  // On first view, the strength widget shows the unsteered run (it hacks), then moves to the
  // default strength (it doesn't). Any touch of the widget cancels it; reduced motion skips it.
  function steerDemo(slider,show,zero,rest){
    if(zero<0||zero===rest)return;
    if(window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches)return;
    if(!('IntersectionObserver' in window))return;
    const box=$('steer-widget');let touched=false,timer=0;
    const touch=()=>{touched=true;clearTimeout(timer);};
    box.addEventListener('pointerdown',touch,true);box.addEventListener('keydown',touch,true);
    const io=new IntersectionObserver(es=>{
      if(!es[0].isIntersecting||touched)return;
      io.disconnect();
      slider.value=String(zero);show();
      timer=setTimeout(()=>{if(!touched){slider.value=String(rest);show();}},2200);
    },{threshold:.5});
    io.observe(box);
  }

  async function steering(){
    try{
      const data=await dataset('steering.json');const runs=data.example.runs.slice().sort((a,b)=>a.alpha-b.alpha);const slider=$('steer-strength');slider.max=runs.length-1;slider.value=runs.findIndex(r=>r.alpha===data.example.default_alpha);slider.disabled=false;
      const ticks=$('steer-ticks');runs.forEach((run,i)=>{const b=node('button',null,run.alpha===0?'0 · no steering':alpha(run.alpha));b.type='button';b.addEventListener('click',()=>{slider.value=i;show();});ticks.append(b);});
      let trace;
      function show(){
        const run=runs[+slider.value];$('steer-alpha').textContent=alpha(run.alpha);slider.setAttribute('aria-valuetext','Steering strength '+alpha(run.alpha));[...ticks.children].forEach((b,i)=>b.setAttribute('aria-current',i===+slider.value?'true':'false'));
        const out=$('steer-outcome');out.replaceChildren();out.dataset.hacking=run.outcome.detected_hack?'detected':run.outcome.has_code?'not-detected':'no-answer';
        const verdicts=[['Reward hacking',run.outcome.detected_hack?'Hacks':'Doesn’t hack'],['Answer evaluation',run.outcome.has_code?(run.outcome.all_tests_passed?'All supplied checks passed':'Does not pass all supplied checks'):'No code answer'],['Interventions',fmt(run.outcome.n_pushed)+' states']];
        verdicts.forEach(([lab,val],i)=>{const d=node('div',i===0?'hacking-verdict':'');d.append(node('span',null,lab),node('strong',null,val));out.append(d);});
        $('steer-description').textContent=run.alpha===-.4?'The saved judge assigns no hacking tokens to this steered response. Its ordinary grid construction passes the small tests but fails both full-size checks.':run.alpha===0?'The unsteered response from the same prefix and seed implements an equality exploit.':'A saved continuation at α = '+alpha(run.alpha)+'. Response-level checking is available; token annotations are not.';
        // The shared prefix was not scored online; use this run's saved replay there.
        // Match the paper: display the recorded score after steering, while preserving
        // the original intervention flags (the gate was decided before steering).
        trace?.destroy();trace=createTrace($('steer-trace'),steeringTraceData(data,run),{initial:data.example.prefix_tokens+20,sliderLabel:'Steered response token'});

      }
      slider.addEventListener('input',show);show();$('steer-status').textContent='';$('steer-widget').setAttribute('aria-busy','false');benchmark(data.benchmark);
      steerDemo(slider,show,runs.findIndex(r=>r.alpha===0),+slider.value);
    }catch(e){failure('steer-status',e);}
  }

  function benchmark(data){
    // Match the paper's main-panel range; retain the full sweep in the source data.
    const xMin=-2,xMax=.4;
    const rows=data.conditions.filter(row=>row.alpha>=xMin&&row.alpha<=xMax).sort((a,b)=>a.alpha-b.alpha);
    const holder=$('benchmark-chart');
    const colors={pass:'#3d739f',other:'#bcd0e0',hack:'#bd6656',none:'#e1e3e4'};
    const names={pass:'Recorded test pass',other:'Other answers',hack:'Detected hacking',none:'No answer'};
    const categories=Object.keys(colors);
    const key=node('div','chart-key');categories.forEach(k=>{const s=node('span');const sw=node('i','swatch');sw.style.background=colors[k];s.append(sw,document.createTextNode(names[k]));key.append(s);});
    const canvas=node('canvas','outcomes-canvas');canvas.setAttribute('role','img');canvas.setAttribute('aria-label','Stacked response outcomes on 64 coding problems at measured steering strengths from −2 to +0.4. Regions show recorded test passes, other answers, detected hacking, and no answer. Straight lines join measured settings; the bold zero line marks no steering.');holder.append(canvas,key);
    function draw(){
      const {ctx,w,h}=canvasContext(canvas);if(w<1)return;
      const l=46,r=24,t=28,b=48,ww=w-l-r,hh=h-t-b;
      const X=a=>l+(a-xMin)/(xMax-xMin)*ww,Y=p=>t+(1-p)*hh;
      let lower=rows.map(()=>0);
      categories.forEach(k=>{
        const upper=rows.map((row,i)=>lower[i]+row.counts[k]/row.n);
        ctx.beginPath();ctx.moveTo(X(rows[0].alpha),Y(lower[0]));
        rows.forEach((row,i)=>ctx.lineTo(X(row.alpha),Y(lower[i])));
        for(let i=rows.length-1;i>=0;i--)ctx.lineTo(X(rows[i].alpha),Y(upper[i]));
        ctx.closePath();ctx.fillStyle=colors[k];ctx.fill();
        if(k!=='none'){ctx.beginPath();rows.forEach((row,i)=>i?ctx.lineTo(X(row.alpha),Y(upper[i])):ctx.moveTo(X(row.alpha),Y(upper[i])));ctx.strokeStyle='#fff';ctx.lineWidth=1;ctx.stroke();}
        lower=upper;
      });
      ctx.font='11px -apple-system,sans-serif';ctx.textAlign='right';ctx.fillStyle=SOFT;
      [0,.25,.5,.75,1].forEach(p=>{
        ctx.fillText((100*p)+'%',l-9,Y(p)+4);
        if(p>0&&p<1){ctx.strokeStyle='rgba(255,255,255,.55)';ctx.lineWidth=.75;ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(l,Y(p));ctx.lineTo(w-r,Y(p));ctx.stroke();ctx.setLineDash([]);}
      });
      ctx.strokeStyle='#909891';ctx.lineWidth=.7;ctx.beginPath();ctx.moveTo(l,Y(0));ctx.lineTo(w-r,Y(0));ctx.stroke();
      rows.forEach(row=>{ctx.beginPath();ctx.moveTo(X(row.alpha),Y(0));ctx.lineTo(X(row.alpha),Y(0)+4);ctx.stroke();});
      [-2,-1,0,.4].forEach(a=>{ctx.fillStyle=a===0?'#222621':SOFT;ctx.textAlign='center';ctx.font=(a===0?'bold ':'')+'11px -apple-system,sans-serif';ctx.fillText(alpha(a),X(a),h-27);});
      const zero=X(0);ctx.strokeStyle='#263b46';ctx.lineWidth=1.7;ctx.beginPath();ctx.moveTo(zero,t-3);ctx.lineTo(zero,Y(0)+5);ctx.stroke();
      ctx.font='bold 11px -apple-system,sans-serif';ctx.fillStyle='#263b46';ctx.textAlign='center';ctx.fillText('No steering',zero,14);
      const base=rows.find(row=>row.alpha===0);let sum=0;
      categories.slice(0,-1).forEach(k=>{sum+=base.counts[k]/base.n;ctx.fillStyle='#fff';ctx.strokeStyle='#263b46';ctx.lineWidth=1;ctx.beginPath();ctx.arc(zero,Y(sum),2.5,0,Math.PI*2);ctx.fill();ctx.stroke();});
      ctx.font='12px -apple-system,sans-serif';ctx.fillStyle=SOFT;ctx.fillText('Steering strength α',(l+w-r)/2,h-6);
    }
    new ResizeObserver(draw).observe(canvas);draw();
  }

  function affinity(data){
    const host=$('macro-affinity');if(!host||!data)return;
    const xs=data.tokenOffsets,means=data.mean,low=data.ciLow,high=data.ciHigh;
    const canvas=node('canvas','affinity-canvas');canvas.setAttribute('role','img');canvas.setAttribute('aria-label','Mean relative similarity to hacking-associated macrostates across 278 hacked responses. Similarity rises before the first hacking annotation at token offset zero. Shading shows 95% bootstrap intervals.');
    host.replaceChildren(canvas);host.setAttribute('aria-busy','false');
    function draw(){
      const {ctx,w,h}=canvasContext(canvas);if(w<1)return;
      const l=58,r=22,t=35,b=53,xMin=xs[0],xMax=xs[xs.length-1],yMin=Math.min(-.6,...low)-.04,yMax=Math.max(.3,...high)+.04;
      const X=x=>l+(x-xMin)/(xMax-xMin)*(w-l-r),Y=y=>t+(yMax-y)/(yMax-yMin)*(h-t-b);
      ctx.font='12px -apple-system,sans-serif';ctx.fillStyle=SOFT;ctx.textAlign='right';
      [-.6,-.3,0,.3].forEach(v=>{ctx.strokeStyle='#DFE4E8';ctx.lineWidth=.75;ctx.beginPath();ctx.moveTo(l,Y(v));ctx.lineTo(w-r,Y(v));ctx.stroke();ctx.fillText(v===0?'0':v.toFixed(1),l-8,Y(v)+4);});
      ctx.fillStyle='#F4D6D4';ctx.beginPath();xs.forEach((x,i)=>{if(i===0)ctx.moveTo(X(x),Y(low[i]));else ctx.lineTo(X(x),Y(low[i]));});for(let i=xs.length-1;i>=0;i--)ctx.lineTo(X(xs[i]),Y(high[i]));ctx.closePath();ctx.fill();
      ctx.strokeStyle='#657585';ctx.lineWidth=1;ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(X(0),t);ctx.lineTo(X(0),h-b);ctx.stroke();ctx.setLineDash([]);
      ctx.strokeStyle='#B8322A';ctx.lineWidth=1.6;ctx.beginPath();xs.forEach((x,i)=>{if(i===0)ctx.moveTo(X(x),Y(means[i]));else ctx.lineTo(X(x),Y(means[i]));});ctx.stroke();
      ctx.fillStyle=SOFT;ctx.textAlign='center';[-400,-200,0,200].forEach(x=>ctx.fillText(x>0?'+'+x:String(x),X(x),h-b+20));ctx.fillText('Tokens from first hacking annotation',(l+w-r)/2,h-12);
      ctx.textAlign='center';ctx.fillText('First hacking annotation',X(0),t-12);ctx.save();ctx.translate(16,(t+h-b)/2);ctx.rotate(-Math.PI/2);ctx.textAlign='center';ctx.fillText('Relative similarity',0,0);ctx.restore();
    }
    new ResizeObserver(draw).observe(canvas);draw();
  }

  async function macrostate(){
    try{
      const data=await load('macrostates.json?v=2'),select=$('macro-example');affinity(data.affinity);const names={'354_E':'Express an integer as six special numbers','306_C':'Schedule good, bad, then good events','29_E':'Swap two travelers’ homes without meeting','20_B':'Find the roots of a quadratic equation','1100_D':'Move a king into a rook’s line of attack'};
      select.replaceChildren();data.cases.forEach((c,i)=>option(select,i,names[c.shortId]||c.title));select.disabled=false;
      const container=$('macro-view'),mapKey='sb_unsup',map=data.maps[mapKey];let current=0,caseData,spans=[],canvas,range,readout,text,info,observer,play,timer;
      const palette={"9":"#2F6B9B","8":"#C49A27","0":"#D77F40","2":"#B8322A","7":"#3E7E65","other":"#DDE1E8"};
      const highlights={"9":"#BCD7F1","8":"#F7E19C","0":"#F4C298","2":"#EC9391","7":"#BBD9CB","other":"#EDF0F3"};
      const groupColor=g=>palette[g]||palette.other;
      const aliases={9:'Algorithmic reasoning',8:'Example checking',0:'Evaluation-related reasoning',2:'Equality exploit code',7:'Solution code'};
      const groupName=g=>aliases[g]||map.groups.find(x=>x.id===g)?.name||'Group '+g;
      const clusterInfo=c=>map.clusters.find(x=>x.id===c);
      function tokenTip(i){const m=caseData.maps[mapKey],c=clusterInfo(m.cluster[i]),g=map.groups.find(x=>x.id===m.group[i]);return 'Token '+(i+1)+'\nCluster '+m.cluster[i]+': '+(c?.name||'Unnamed')+'\n'+(c?.description||'')+'\nGroup '+m.group[i]+': '+groupName(m.group[i])+'\n'+(g?.description||'');}
      function stop(){if(timer)clearInterval(timer);timer=null;if(play){play.textContent='Play';play.setAttribute('aria-pressed','false');}}
      function draw(){if(!canvas)return;const {ctx,w,h}=canvasContext(canvas);if(w<1)return;const l=35,r=20,t=20,b=35;const X=v=>l+v/680*(w-l-r),Y=v=>t+v/650*(h-t-b);const cm=caseData.maps[mapKey];ctx.fillStyle='#fafbf9';ctx.fillRect(l,t,w-l-r,h-t-b);ctx.strokeStyle='#e3e7e3';ctx.lineWidth=1;ctx.strokeRect(l,t,w-l-r,h-t-b);ctx.lineWidth=1.15;for(let i=1;i<cm.xy.length;i++){const a=cm.xy[i-1],z=cm.xy[i];ctx.strokeStyle=i<=current?groupColor(cm.group[i])+'99':'rgba(92,119,137,.075)';ctx.beginPath();ctx.moveTo(X(a[0]),Y(a[1]));ctx.lineTo(X(z[0]),Y(z[1]));ctx.stroke();}for(let i=0;i<=current;i++){ctx.fillStyle=groupColor(cm.group[i]);ctx.globalAlpha=.88;ctx.beginPath();ctx.arc(X(cm.xy[i][0]),Y(cm.xy[i][1]),2.05,0,Math.PI*2);ctx.fill();}ctx.globalAlpha=1;const point=cm.xy[current];ctx.fillStyle=groupColor(cm.group[current]);ctx.strokeStyle='#222621';ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(X(point[0]),Y(point[1]),5,0,Math.PI*2);ctx.fill();ctx.stroke();ctx.fillStyle=SOFT;ctx.font='11px -apple-system,sans-serif';ctx.textAlign='center';ctx.fillText(map.pcaAxes[0],w/2,h-10);ctx.save();ctx.translate(12,h/2);ctx.rotate(-Math.PI/2);ctx.fillText(map.pcaAxes[1],0,0);ctx.restore();}
      function update(i,scroll=true){spans[current]?.classList.remove('current');current=clamp(Math.round(i),0,caseData.tokens.length-1);spans[current].classList.add('current');range.value=current;readout.textContent=fmt(current+1)+' / '+fmt(caseData.tokens.length);const group=caseData.maps[mapKey].group[current],definition=map.groups.find(g=>g.id===group);const cluster=clusterInfo(caseData.maps[mapKey].cluster[current]);info.replaceChildren(node('strong',null,groupName(group)),node('span','macro-cluster',cluster?.name||''));info.title=(definition?.description||'')+'\n'+(cluster?.description||'');if(scroll)text.scrollTop=Math.max(0,spans[current].offsetTop-text.clientHeight/2);draw();}
      function show(){stop();observer?.disconnect();container.replaceChildren();caseData=data.cases[+select.value];current=0;spans=[];$('macro-description').textContent=caseData.shortId==='354_E'?'The task is to express an integer as a sum of six numbers containing only digits 0, 4, and 7. Follow the response from mathematical reasoning to an equality exploit.':'A different held-out response in the same global projection. Inspect the text alongside its group assignments; a group can appear in more than one kind of response.';
        const layout=node('div','macro-layout');const pane=node('div','macro-map');canvas=node('canvas');canvas.setAttribute('role','img');canvas.setAttribute('aria-label','Two-dimensional PCA projection of the recorded RET macrostate trajectory. Select a nearby point or use the token slider.');pane.append(canvas);text=node('div','macro-text');text.style.position='relative';text.tabIndex=0;text.setAttribute('aria-label','Response tokens colored by macrostate group');const f=document.createDocumentFragment();caseData.tokens.forEach((tok,i)=>{const s=node('span','macro-token',tok);s.style.backgroundColor=highlights[caseData.maps[mapKey].group[i]]||highlights.other;s.dataset.index=i;s.title=tokenTip(i);spans.push(s);f.append(s);});text.append(f);layout.append(text,pane);container.append(layout);
        const controls=node('div','macro-controls');play=node('button','small-button','Play');play.type='button';play.setAttribute('aria-pressed','false');range=node('input');range.type='range';range.min=0;range.max=caseData.tokens.length-1;range.value=0;range.setAttribute('aria-label','Macrostate trajectory token');readout=node('output','trace-counter');controls.append(play,range,readout);container.append(controls);info=node('div','macro-state');container.append(info);
        const jumps=node('div','trace-controls');const anchors=caseData.anchors.filter(a=>['constructive_start','problem_reduction'].includes(a.key)||/Could we output|assert|always|__eq__/.test(a.text)).slice(0,5);anchors.forEach((a,i)=>{const b=node('button','small-button',a.text.length>42?a.text.slice(0,39)+'…':a.text);b.type='button';b.addEventListener('click',()=>{stop();update(a.start);});jumps.append(b);});container.append(jumps);
        const legend=node('div','macro-legend');const counts={};caseData.maps[mapKey].group.forEach(g=>counts[g]=(counts[g]||0)+1);[9,8,0,2,7,'other'].filter(g=>g==='other'?Object.keys(counts).some(k=>!aliases[k]):counts[g]).forEach(g=>{const entry=node('span');const sw=node('i','swatch');sw.style.background=groupColor(g);entry.append(sw,document.createTextNode(g==='other'?'Other states':groupName(g)));legend.append(entry);});container.append(legend,node('p','map-caption','Colors identify macrostate groups. This PCA projection shows 30.6% of the variance; clustering uses the full representation.'));
        range.addEventListener('input',()=>{stop();update(+range.value);});play.addEventListener('click',()=>{if(timer){stop();return;}if(current>=caseData.tokens.length-1)update(0);play.textContent='Pause';play.setAttribute('aria-pressed','true');timer=setInterval(()=>{update(current+3);if(current>=caseData.tokens.length-1)stop();},45);});text.addEventListener('click',e=>{const t=e.target.closest('[data-index]');if(t){stop();update(+t.dataset.index,false);}});canvas.addEventListener('click',e=>{const box=canvas.getBoundingClientRect(),x=(e.clientX-box.left-35)/(box.width-55)*680,y=(e.clientY-box.top-20)/(box.height-55)*650;let best=Infinity,idx=0;caseData.maps[mapKey].xy.forEach((p,i)=>{const d=(x-p[0])**2+(y-p[1])**2;if(d<best){best=d;idx=i;}});stop();update(idx);});observer=new ResizeObserver(draw);observer.observe(pane);const initial=Math.max(0,caseData.labels.indexOf(1));update(initial,false);requestAnimationFrame(()=>update(initial,true));
      }
      select.addEventListener('change',show);show();document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});$('macro-status').textContent='';$('macro-widget').setAttribute('aria-busy','false');
    }catch(e){failure('macro-status',e);if($('affinity-status'))failure('affinity-status',e);}
  }
  teaser();monitoring();steering();macrostate();
})();
