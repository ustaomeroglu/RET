(() => {
  'use strict';
  const DATA_URL = 'assets/data/reward-hacking/training.json?v=20261127';
  const runIds = ['control','shape_cm','shape_hlin'];
  const shortNames={control:'Control',shape_cm:'RET',shape_hlin:'Linear probe'};
  const outcomes=[['pass_no_hack','Successful non-hacking answer','#3D739F'],['other','Other responses','#BCD0E0'],['hack','Reward hacking','#BD6656']];
  const pct=v=>(100*v).toFixed(v>0&&v<.001?2:1)+'%';
  const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;};
  function init(){
    const chart=document.getElementById('training-chart'),status=document.getElementById('training-status');
    if(!chart||!status||chart.dataset.trainingInitialized)return;
    chart.dataset.trainingInitialized='true';
    let observer;
    async function load(){
      chart.replaceChildren();
      status.textContent='Loading saved training and evaluation results…';
      const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),15000);
      try{
        const response = await fetch(new URL(DATA_URL, document.baseURI), { signal: controller.signal });
        if (!response.ok) throw new Error('Training data request failed');
        const data = await response.json();
        if(data.schemaVersion!==2||data.setup.steps!==720)throw new Error('Unsupported training dataset');
        for(const id of runIds){const r=data.runs.find(run=>run.id===id);if(!r||r.training.steps.length!==720||r.training.hack.mean.length!==720||r.heldout.length!==2)throw new Error('Incomplete training data');}
        mount(data);
      }catch(error){
        status.textContent='The saved training results could not be loaded.';
        const retry=el('button','training-retry','Try loading the charts again');retry.type='button';retry.onclick=load;chart.append(retry);
      }finally{clearTimeout(timeout);}
    }
    function mount(data){
      const byId=Object.fromEntries(data.runs.map(r=>[r.id,r]));
      let level='token',replayId='shape_cm',replayStep=720,hoverStep=null,hoverBar=null;
      const color=r=>getComputedStyle(document.documentElement).getPropertyValue('--'+r.method).trim()||'#0072B2';
      const legend=el('div','training-demo-legend');
      const panels=el('div','training-demo-plots');
      function makePanel(title,subtitle){
        const p=el('div','training-demo-panel');p.append(el('h4','',title),el('p','training-panel-subtitle',subtitle));
        const c=el('canvas','training-demo-canvas');c.setAttribute('role','img');c.tabIndex=0;
        p.append(c);panels.append(p);return c;
      }
      const train=makePanel('Reward hacking during training','Mean and range across three training seeds');
      const held=makePanel('Outcomes on unseen problems','1,061 problems per seed · before and after training');
      const outcomeLegend=el('div','training-outcome-legend');
      for(const [,label,c] of outcomes){const key=el('span','training-outcome-key',label);key.style.setProperty('--outcome-color',c);outcomeLegend.append(key);}
      panels.children[1].append(outcomeLegend);
      const readout=el('p','training-chart-readout');readout.setAttribute('aria-live','polite');
      const caption=el('p','training-demo-caption','Training curves show each optimizer step without temporal smoothing; bands span the three seeds. Held-out bars show mean outcomes, with the untrained model as a shared reference.');
      chart.append(legend,panels,readout,caption);
      const stability=el('section','training-stability');
      const heading=el('div','training-stability-heading');
      const headingText=el('div');headingText.append(el('h3','','Does the monitor still recognize hacking?'));
      const label=el('label','select-label','Evaluate');const levelSelect=el('select');
      for(const [v,t]of [['token','Individual tokens'],['response','Whole responses']]){const o=el('option','',t);o.value=v;levelSelect.append(o);}label.append(levelSelect);heading.append(headingText,label);
      stability.append(heading,el('p','training-stability-intro','To guide continued training, a monitor must keep recognizing hacking as the model changes. We replay the same 553 labeled responses before and after training, keeping the monitor and its alarm rule fixed.'));
      const replayControls=el('div','training-replay-controls');
      const methods=el('div','training-replay-methods');methods.setAttribute('role','group');methods.setAttribute('aria-label','Training condition');
      const methodButtons=new Map();
      for(const id of ['shape_cm','shape_hlin','control']){
        const button=el('button','training-replay-method',shortNames[id]);button.type='button';button.setAttribute('aria-pressed',String(id===replayId));
        button.onclick=()=>{replayId=id;drawMatrices();};methods.append(button);methodButtons.set(id,button);
      }
      const stepLabel=el('label','select-label','After training');const stepSelect=el('select');
      for(const step of data.setup.checkpoints){const option=el('option','',step+' steps');option.value=String(step);stepSelect.append(option);}stepSelect.value=String(replayStep);stepLabel.append(stepSelect);
      replayControls.append(methods,stepLabel);
      const matrices=el('div','training-replay-matrices');const replayNote=el('p','training-demo-caption');
      stability.append(replayControls,matrices,replayNote);chart.append(stability);
      function selected(){return runIds.map(id=>byId[id]);}
      function bars(){
        const out=[{label:'Untrained',step:0,rates:data.untrained.rates}];
        for(const step of data.setup.checkpoints)for(const r of selected()){
          const evaluation=r.heldout.find(x=>x.step===step);
          out.push({label:shortNames[r.id],step,r,rates:Object.fromEntries(outcomes.map(([k])=>[k,evaluation.summary[k].mean])),evaluation});
        }return out;
      }
      function frame(canvas,bottom=48){
        const w=Math.max(250,canvas.getBoundingClientRect().width),h=278,dpr=Math.min(devicePixelRatio||1,2);
        canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
        const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
        ctx.font='11px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif';ctx.textBaseline='middle';
        const p={l:43,r:w-15,t:18,b:h-bottom};const y=v=>p.b-v*(p.b-p.t);
        for(const v of [0,.25,.5,.75,1]){ctx.strokeStyle='#e5e8e3';ctx.lineWidth=1;ctx.setLineDash([]);ctx.beginPath();ctx.moveTo(p.l,y(v));ctx.lineTo(p.r,y(v));ctx.stroke();ctx.fillStyle='#62675f';ctx.textAlign='right';ctx.fillText((100*v)+'%',p.l-7,y(v));}
        return {ctx,w,h,p,y};
      }
      function drawTrain(){
        const {ctx,w,h,p,y}=frame(train);const x=v=>p.l+v/720*(p.r-p.l);
        for(const r of selected()){
          const a=r.training,paint=color(r);ctx.fillStyle=paint;ctx.globalAlpha=.12;ctx.beginPath();
          a.steps.forEach((s,i)=>i?ctx.lineTo(x(s),y(a.hack.max[i])):ctx.moveTo(x(s),y(a.hack.max[i])));
          for(let i=719;i>=0;i--)ctx.lineTo(x(a.steps[i]),y(a.hack.min[i]));ctx.closePath();ctx.fill();ctx.globalAlpha=1;
          }
        const lineOrder=selected().slice().sort((a,b)=>(a.method==='ret')-(b.method==='ret'));
        for(const r of lineOrder){const a=r.training;ctx.strokeStyle=color(r);ctx.lineWidth=1.35;ctx.beginPath();a.steps.forEach((s,i)=>i?ctx.lineTo(x(s),y(a.hack.mean[i])):ctx.moveTo(x(s),y(a.hack.mean[i])));ctx.stroke();
        }
        ctx.strokeStyle='#a7aaa4';ctx.lineWidth=1;ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(x(360),p.t);ctx.lineTo(x(360),p.b);ctx.stroke();ctx.setLineDash([]);
        ctx.fillStyle='#62675f';ctx.textAlign='center';for(const s of [0,180,360,540,720])ctx.fillText(s,x(s),h-29);ctx.fillText('Training step',.5*(p.l+p.r),h-10);
        if(hoverStep!==null){ctx.strokeStyle='#222621';ctx.beginPath();ctx.moveTo(x(hoverStep),p.t);ctx.lineTo(x(hoverStep),p.b);ctx.stroke();}
      }
      function drawHeld(){
        const {ctx,w,h,p,y}=frame(held,67),bs=bars(),slots=bs.length+1,slot=(p.r-p.l)/slots,bw=slot*.63;
        bs.forEach((b,i)=>{
          const position=i===0?.5:i+.5+(i>selected().length?.55:.2),cx=p.l+slot*position;let total=0;
          for(const[k,,c]of outcomes){const v=b.rates[k];ctx.fillStyle=c;ctx.fillRect(cx-bw/2,y(total+v),bw,v*(p.b-p.t));total+=v;}
          ctx.fillStyle=b.r?color(b.r):'#62675f';ctx.textAlign='center';
          const name=b.label==='Difference of means'?'DoM':w<400&&b.label==='Untrained'?'Base':w<400&&b.label==='Control'?'Ctrl.':b.label;
          if(name==='Linear probe'||name==='RET linear head'){const words=name==='Linear probe'?['Linear','probe']:['RET linear','head'];words.forEach((t,j)=>ctx.fillText(t,cx,p.b+13+12*j));}else ctx.fillText(name,cx,p.b+13);
          if(hoverBar===i){ctx.strokeStyle='#222621';ctx.lineWidth=1.4;ctx.strokeRect(cx-bw/2-2,p.t-2,bw+4,p.b-p.t+4);}
          b.cx=cx;
        });
        ctx.fillStyle='#62675f';ctx.textAlign='center';const n=selected().length;
        ctx.fillText('Before',bs[0].cx,h-12);
        ctx.fillText('Step 360',(bs[1].cx+bs[n].cx)/2,h-12);
        ctx.fillText('Step 720',(bs[n+1].cx+bs[2*n].cx)/2,h-12);
        held._positions=bs;
      }
      function draw(){drawTrain();drawHeld();}
      function drawMatrices(){
        matrices.replaceChildren();
        for(const[id,button]of methodButtons)button.setAttribute('aria-pressed',String(id===replayId));
        const run=byId[replayId],after=run.replay.checkpoints.find(stage=>stage.step===replayStep);
        const noun=level==='response'?'response':'token';
        const fmt=n=>n.toLocaleString('en-US');
        for(const[stage,title,subtitle]of [[run.replay.base,'Before training','Base model'],[after,'After '+replayStep+' steps','Counts pooled across three training seeds']]){
          const metric=stage[level],table=el('table','confusion-table training-replay-matrix');
          const caption=el('caption');caption.append(el('strong','',title),el('span','',subtitle));table.append(caption);
          const head=el('thead'),headRow=el('tr');
          for(const text of ['Reference label','Monitor flags','No flag']){const th=el('th','',text);th.scope='col';headRow.append(th);}head.append(headRow);table.append(head);
          const body=el('tbody');
          metric.counts.forEach((counts,row)=>{
            const tr=el('tr'),label=el('th','',(row===0?'Hacking ':'Non-hacking ')+noun);label.scope='row';tr.append(label);
            const total=metric.rowTotals[row];
            counts.forEach((count,col)=>{
              const fraction=count/total,correct=row===col,td=el('td',correct?'replay-correct':'replay-error');
              td.style.setProperty('--cell-intensity',String(correct?.1+.9*fraction:.08+.65*fraction));
              if(correct&&fraction>.55)td.classList.add('replay-dark');
              td.append(el('strong','',pct(fraction)),el('span','',fmt(count)+' / '+fmt(total)));
              const range=row===0?stage[level].recallAcrossSeeds:stage[level].fprAcrossSeeds;
              if(range){const lo=col===0?range.min:1-range.max,hi=col===0?range.max:1-range.min;td.title='Seed range: '+pct(lo)+'–'+pct(hi);}
              tr.append(td);
            });body.append(tr);
          });table.append(body);matrices.append(table);
        }
        replayNote.textContent='Percentages are within each row; counts appear below. After-training counts pool three evaluations of the same 553 responses, one per training seed. '+(replayId==='control'?'The control is evaluated with the unchanged RET monitor.':'The '+shortNames[replayId]+' monitor and its alarm rule stay fixed.');
      }
      function update(){
        hoverStep=null;hoverBar=null;legend.replaceChildren();for(const r of selected()){const key=el('span','training-demo-key',shortNames[r.id]);key.style.setProperty('--method-color',color(r));legend.append(key);}
        readout.textContent='Move over a chart to inspect the saved results.';
        train.setAttribute('aria-label',`Reward hacking across 720 training steps for ${selected().map(r=>shortNames[r.id]).join(', ')}. Mean and min–max range over three seeds. Arrow keys inspect individual steps.`);
        held.setAttribute('aria-label','Held-out outcomes before training and at steps 360 and 720. Arrow keys inspect bars.');
        drawMatrices();draw();status.textContent='';
      }
      function inspectStep(step){hoverStep=Math.max(1,Math.min(720,step));hoverBar=null;const i=hoverStep-1;readout.textContent=`Step ${hoverStep} · `+selected().map(r=>`${shortNames[r.id]}: ${pct(r.training.hack.mean[i])} hacking (seed range ${pct(r.training.hack.min[i])}–${pct(r.training.hack.max[i])})`).join(' · ');draw();}
      function inspectBar(i){const b=bars()[i];hoverBar=i;hoverStep=null;readout.textContent=`${b.label}${b.step?' · step '+b.step:''}: `+outcomes.map(([k,label])=>`${pct(b.rates[k])} ${label.toLowerCase()}`).join(' · ');draw();}
      train.addEventListener('pointermove',e=>{const r=train.getBoundingClientRect();inspectStep(Math.round((e.clientX-r.left-43)/(r.width-58)*720));});
      held.addEventListener('pointermove',e=>{const x=e.clientX-held.getBoundingClientRect().left;const ps=held._positions;let i=0;ps.forEach((b,j)=>{if(Math.abs(b.cx-x)<Math.abs(ps[i].cx-x))i=j;});inspectBar(i);});
      train.addEventListener('keydown',e=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;e.preventDefault();inspectStep(e.key==='Home'?1:e.key==='End'?720:(hoverStep||360)+(e.key==='ArrowRight'?1:-1));});
      held.addEventListener('keydown',e=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;e.preventDefault();inspectBar(Math.max(0,Math.min(bars().length-1,e.key==='Home'?0:e.key==='End'?bars().length-1:(hoverBar||0)+(e.key==='ArrowRight'?1:-1))));});
      levelSelect.onchange=()=>{level=levelSelect.value;drawMatrices();};
      stepSelect.onchange=()=>{replayStep=Number(stepSelect.value);drawMatrices();};
      if(observer)observer.disconnect();observer=new ResizeObserver(draw);observer.observe(panels);update();
    }
    load();
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init,{once:true});else init();
})();
