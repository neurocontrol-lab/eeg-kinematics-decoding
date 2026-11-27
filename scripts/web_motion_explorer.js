/* Standalone R6 explorer: no external scripts or runtime data fetches. */
function renderMotionExplorer(parent, data, options={}) {
  const controls=element('div',null,parent,{class:'controls'});
  const state=options.selections||new Map();const registered=[];const make=(name,values,initial)=>{const s=selector(controls,name,values,false),remembered=state.get(name);s.value=String(values.indexOf(values.includes(remembered)?remembered:initial));const c={name,s,values,get:()=>values[Number(s.value)]};registered.push(c);return c;};
  const mode=make('Display',['Aligned time series','Correlation heatmap'],options.mode||'Aligned time series');if(options.mode){mode.s.value=String(mode.values.indexOf(options.mode));mode.s.closest('label').hidden=true;}
  const level=make('Average level',['Single trial','Condition average','Series average','Participant average','Cohort average'],'Cohort average');
  const people=ordered(data.trials.map(t=>t.participant));
  const person=make('Participant',people,'P1');
  const series=make('Series',['All','8','9'],'All');
  const model=make('Decoder',data.decoders.map(d=>d.label),'Ridge');
  const weight=make('Current weight',['All','165 g','330 g','660 g'],'All');
  const surface=make('Surface',ordered(data.trials.map(t=>t.surface)),'sandpaper');
  const history=make('Weight history',['All','Repeat','Switch','First trial'],'All');
  const surfaceHistory=make('Surface history',['All','Repeat','First trial'],'All');
  const trialSelect=selector(controls,'Trial',[],false);
  const stage=make('Correlation stage',['Whole trial',...data.stages],'Whole trial');
  const errorView=make('Error representation',['Absolute error','Signed error'],'Absolute error');
  const quantity=make('Observed quantity',['Velocity','Acceleration','Jerk','Position'],'Velocity');
  const status=element('p',null,parent,{class:'chart-note','aria-live':'polite'});
  const output=element('div',null,parent,{class:'motion-output'});
  const cache=new Map();
  const variableNames=['Velocity X','Velocity Y','Velocity Z','Acceleration X','Acceleration Y','Acceleration Z','Jerk X','Jerk Y','Jerk Z','Speed','Acceleration norm','Jerk norm','3D curvature'];
  const colors=['#147884','#61629b','#a44825','#273f50'];
  const key=t=>`${t.participant}/${t.series}/${t.trial}`;
  const finiteMean=a=>{const v=a.filter(Number.isFinite);return v.length?v.reduce((s,x)=>s+x,0)/v.length:null;};
  function rank(a){const order=a.map((x,i)=>[x,i]).sort((a,b)=>a[0]-b[0]),r=Array(a.length);for(let i=0;i<a.length;){let j=i+1;while(j<a.length&&order[j][0]===order[i][0])j++;for(let k=i;k<j;k++)r[order[k][1]]=(i+j-1)/2;i=j;}return r;}
  function rho(x,y){const pairs=x.map((v,i)=>[v,y[i]]).filter(p=>p.every(Number.isFinite));if(pairs.length<6)return [null,pairs.length];const a=rank(pairs.map(p=>p[0])),b=rank(pairs.map(p=>p[1])),ma=finiteMean(a),mb=finiteMean(b);let ab=0,aa=0,bb=0;for(let i=0;i<a.length;i++){ab+=(a[i]-ma)*(b[i]-mb);aa+=(a[i]-ma)**2;bb+=(b[i]-mb)**2;}return [aa>0&&bb>0?Math.max(-1,Math.min(1,ab/Math.sqrt(aa*bb))):null,pairs.length];}
  function seedOffsets(){return data.decoders.find(d=>d.label===model.get()).offsets;}
  function rowValues(r){const obs=r.slice(3,6),preds=seedOffsets().map(i=>r.slice(i,i+3));const errors=preds.map(p=>p.map((x,i)=>x-obs[i]));const average=arrays=>arrays[0].map((_,i)=>finiteMean(arrays.map(a=>a[i])));const err=average(errors.map(a=>errorView.get()==='Absolute error'?a.map(Math.abs):a));const norm=a=>Math.hypot(...a);const v=r.slice(18,21),a=r.slice(21,24),j=r.slice(24,27);return [...obs,...average(preds),...err,finiteMean(errors.map(norm)),...v,norm(v),...a,norm(a),...j,norm(j),r[27],norm(obs),finiteMean(preds.map(norm))];}
  function groupedMean(items,groups,extract){if(!items.length)return null;if(!groups.length)return extract(items);const by=new Map();for(const t of items){const k=groups[0](t);if(!by.has(k))by.set(k,[]);by.get(k).push(t);}return finiteMean([...by.values()].map(t=>groupedMean(t,groups.slice(1),extract)));}
  function hierarchical(items,value){return groupedMean(items,[t=>t.participant,t=>t.series],group=>finiteMean(group.map(value)));}
  function selectedTrials(){return data.trials.filter(t=>(level.get()==='Cohort average'||t.participant===person.get())&&(series.get()==='All'||String(t.series)===series.get())&&(weight.get()==='All'||t.weight===parseInt(weight.get()))&&t.surface===surface.get()&&(history.get()==='All'||t.history===history.get())&&(surfaceHistory.get()==='All'||t.surface_history===surfaceHistory.get()));}
  function trialProfile(t){const bins=Array.from({length:96},()=>[]);for(const r of t.rows)bins[Math.min(95,Math.floor(r[2]*12))].push(rowValues(r));return bins.map(a=>a.length?Array.from({length:25},(_,i)=>finiteMean(a.map(r=>r[i]))):null);}
  function averageProfile(trials){const profiles=new Map(trials.map(t=>[key(t),trialProfile(t)]));return Array.from({length:96},(_,bin)=>{const row=Array.from({length:25},(_,value)=>hierarchical(trials,t=>profiles.get(key(t))[bin]?.[value]??null));row.support=Array.from({length:25},(_,value)=>trials.filter(t=>Number.isFinite(profiles.get(key(t))[bin]?.[value])).length);row.participants=Array.from({length:25},(_,value)=>new Set(trials.filter(t=>Number.isFinite(profiles.get(key(t))[bin]?.[value])).map(t=>t.participant)).size);return row;});}
  function timelineTrialMatrix(t,config,signal){
    const id=['timeline-matrix',key(t),model.get(),errorView.get(),config.key,signal].join('|');
    if(cache.has(id))return cache.get(id);
    const seedMatrices=seedOffsets().map(offset=>{
      const xs=config.components.map(component=>t.rows.map(r=>{
        if(config.key==='Curvature')return r[27];
        const start=config.key==='Position'?(signal==='Predicted'?offset:3):config.nativeOffset;
        return component==='Magnitude'?Math.hypot(...r.slice(start,start+3)):r[start+'XYZ'.indexOf(component)];
      }));
      const ys=['X','Y','Z','Euclidean'].map(errorComponent=>t.rows.map(r=>{const e=r.slice(offset,offset+3).map((v,i)=>v-r[3+i]);if(errorComponent==='Euclidean')return Math.hypot(...e);const value=e['XYZ'.indexOf(errorComponent)];return errorView.get()==='Absolute error'?Math.abs(value):value;}));
      const keep=t.rows.map((_,i)=>i).filter(i=>xs.every(v=>Number.isFinite(v[i]))&&ys.every(v=>Number.isFinite(v[i])));
      function ranked(values){const ranks=rank(keep.map(i=>values[i])),center=finiteMean(ranks),v=ranks.map(x=>x-center);return {v,norm:Math.sqrt(v.reduce((s,x)=>s+x*x,0))};}
      const xr=xs.map(ranked),yr=ys.map(ranked);
      return xr.map(x=>yr.map(y=>({rho:keep.length>=6&&x.norm>0&&y.norm>0?Math.max(-1,Math.min(1,x.v.reduce((s,v,i)=>s+v*y.v[i],0)/(x.norm*y.norm))):null,n:keep.length})));
    });
    const matrix=config.components.map((_,i)=>['X','Y','Z','Euclidean'].map((_,j)=>{const cells=seedMatrices.map(m=>m[i][j]);return {rho:cells.every(c=>Number.isFinite(c.rho))?finiteMean(cells.map(c=>c.rho)):null,n:cells[0].n};}));
    cache.set(id,matrix);return matrix;
  }
  function timelineCorrelation(trials,config,component,errorComponent,signal){
    const i=config.components.indexOf(component),j=['X','Y','Z','Euclidean'].indexOf(errorComponent),estimates=new Map(trials.map(t=>[key(t),timelineTrialMatrix(t,config,signal)[i][j]]));
    const supported=trials.filter(t=>Number.isFinite(estimates.get(key(t)).rho));
    return {rho:hierarchical(supported,t=>estimates.get(key(t)).rho),trials:supported.length,participants:new Set(supported.map(t=>t.participant)).size,targets:supported.reduce((s,t)=>s+estimates.get(key(t)).n,0)};
  }
  function lineChart(title,x,values,boundaries,isSingle,trials,config){
    const panel=element('section',null,output,{class:'motion-panel','data-quantity':config.key});element('h3',title,panel);
    const components=element('div',null,panel,{class:'motion-components'});
    function choice(label,values,preference,initial){
      const input=selector(components,label,values,false);input.setAttribute('aria-label',config.key+' '+label.toLowerCase());
      const saved=state.get(preference);input.value=String(values.indexOf(values.includes(saved)?saved:initial));
      input.addEventListener('change',()=>{state.set(preference,values[Number(input.value)]);if(label==='Observed component'||label==='Error component'){selection.input.value='1';state.set('Timeline pair selection: '+config.key,'Manual');}drawPlot();});
      return {input,get:()=>values[Number(input.value)]};
    }
    const selection=choice('Pair selection',['Strongest |ρ|','Manual'],'Timeline pair selection: '+config.key,'Strongest |ρ|');
    const observed=choice('Observed component',config.components,'Timeline observed component: '+config.key,config.components[0]);
    const error=choice('Error component',['X','Y','Z','Euclidean'],'Timeline error component: '+config.key,'X');
    const positionSignal=config.key==='Position'?choice('Position signal',['Observed','Predicted'],'Timeline position signal','Observed'):null;
    const correlation=element('div',null,panel,{class:'motion-correlation','aria-live':'polite'});
    const plot=element('div',null,panel,{class:'motion-plot'});
    function drawPlot(){
      plot.replaceChildren();const signal=positionSignal?.get()||'Observed';
      const automatic=selection.get()==='Strongest |ρ|';
      if(automatic){
        let best=null;
        for(const component of config.components)for(const errorComponent of ['X','Y','Z','Euclidean']){
          const candidate=timelineCorrelation(trials,config,component,errorComponent,signal);
          if(Number.isFinite(candidate.rho)&&(!best||Math.abs(candidate.rho)>Math.abs(best.statistic.rho)+1e-12))best={component,errorComponent,statistic:candidate};
        }
        if(best){observed.input.value=String(config.components.indexOf(best.component));error.input.value=String(['X','Y','Z','Euclidean'].indexOf(best.errorComponent));state.set('Timeline observed component: '+config.key,best.component);state.set('Timeline error component: '+config.key,best.errorComponent);}
      }
      const component=observed.get(),errorComponent=error.get();
      const index=config.key==='Position'?(component==='Magnitude'?(signal==='Observed'?23:24):(signal==='Observed'?0:3)+'XYZ'.indexOf(component)):config.indices[config.components.indexOf(component)];
      const selected={name:(config.key==='Position'?signal+' position':config.key)+' '+component,index,color:colors[Math.max(0,'XYZ'.indexOf(component))]};
      const secondary={name:errorComponent==='Euclidean'?'Euclidean error (right axis)':errorView.get()+' '+errorComponent+' (right axis)',index:errorComponent==='Euclidean'?9:6+'XYZ'.indexOf(errorComponent),color:'#b13c50',dash:'6 4',right:true};
      const statistic=timelineCorrelation(trials,config,component,errorComponent,signal);
      correlation.replaceChildren();correlation.dataset.rho=statistic.rho===null?'':String(statistic.rho);correlation.dataset.trials=statistic.trials;correlation.dataset.people=statistic.participants;correlation.dataset.targets=statistic.targets;
      const label=isSingle?'Spearman ρ':'Mean within-trial Spearman ρ';
      element('strong',`${label}: ${statistic.rho===null?'unavailable':(statistic.rho>=0?'+':'')+statistic.rho.toFixed(3)}`,correlation);
      const support=isSingle?`${statistic.targets} paired targets`:`${statistic.trials} trials · ${statistic.participants} participants · ${statistic.targets} paired targets`;
      element('span',' · '+support+(automatic?' · Auto-selected from '+(config.components.length*4)+' pairs':' · Manual pair'),correlation);correlation.dataset.selection=automatic?'automatic':'manual';
      correlation.title=statistic.rho===null?'Requires at least six paired finite samples and nonconstant variables within a trial.':'Zero-lag correlation on original paired trial samples. Seed coefficients, trials, series and participants are averaged in that order.';
      if(statistic.rho===null)element('span',' · insufficient samples or constant values',correlation);
      const width=1100,height=210,left=78,right=1004,top=28,bottom=165;
      const numbers=values.map(row=>row?.[selected.index]).filter(Number.isFinite);
      if(!numbers.length){element('p','No supported observed values for this component.',plot,{class:'chart-note'});return;}
      const min=Math.min(...numbers),max=Math.max(...numbers),pad=(max-min||Math.abs(max)||1)*.08,low=min-pad,high=max+pad;
      const errors=values.map(row=>row?.[secondary.index]).filter(Number.isFinite),errorMin=errors.length?Math.min(0,...errors):0,errorMax=errors.length?Math.max(0,...errors):1,errorPad=(errorMax-errorMin||1)*.08,secondLow=errorMin<0?errorMin-errorPad:0,secondHigh=errorMax+errorPad;
      const xx=v=>left+v/(isSingle?boundaries.at(-1)[1]:8)*(right-left),yy=v=>bottom-(v-low)/(high-low)*(bottom-top),errorY=v=>bottom-(v-secondLow)/(secondHigh-secondLow)*(bottom-top);
      const svg=svgNode('svg',{viewBox:`0 0 ${width} ${height}`,role:'img','aria-label':selected.name+' versus '+secondary.name},plot);
      boundaries.forEach((b,i)=>{if(!b)return;svgNode('rect',{x:xx(b[0]),y:top,width:Math.max(0,xx(b[1])-xx(b[0])),height:bottom-top,fill:i%2?'#edf2f5':'#f8fafb'},svg);});
      for(let i=0;i<4;i++){const v=low+(high-low)*i/3;svgNode('line',{x1:left,x2:right,y1:yy(v),y2:yy(v),stroke:'#d9e3e9'},svg);svgNode('text',{x:left-8,y:yy(v)+4,'text-anchor':'end',class:'axis-label'},svg,format(Number(v.toPrecision(3))));}
      if(low<0&&high>0)svgNode('line',{x1:left,x2:right,y1:yy(0),y2:yy(0),stroke:'#9aaeba','stroke-dasharray':'4 3'},svg);
      svgNode('text',{x:right,y:13,'text-anchor':'end',class:'axis-label',style:'fill:#a62d43'},svg,'Error — right axis (reduced units)');
      for(let i=0;i<4;i++){const v=secondLow+(secondHigh-secondLow)*i/3;svgNode('line',{x1:right,x2:right+4,y1:errorY(v),y2:errorY(v),stroke:'#b13c50'},svg);svgNode('text',{x:right+8,y:errorY(v)+4,class:'axis-label',style:'fill:#a62d43'},svg,format(Number(v.toPrecision(3))));}
      for(const l of [selected,secondary]){
        const y=l.right?errorY:yy;let segment=[];
        const emit=()=>{if(segment.length>1)svgNode('polyline',{points:segment.map(p=>p.join(',')).join(' '),fill:'none',stroke:l.color,'stroke-width':1.8,...(l.dash?{'stroke-dasharray':l.dash}:{}),'data-series':l.name,'data-axis':l.right?'right':'left'},svg);segment=[];};
        for(let i=0;i<x.length;i++){
          const value=values[i]?.[l.index];if(!Number.isFinite(value)){emit();continue;}
          if(!isSingle&&i>0&&Math.floor(x[i])!==Math.floor(x[i-1]))emit();segment.push([xx(x[i]),y(value)]);
          const dot=svgNode('circle',{cx:xx(x[i]),cy:y(value),r:1.7,fill:l.color,'data-value':value,'data-index':i,'data-series':l.name,'data-axis':l.right?'right':'left'},svg);
          svgNode('title',{},dot,`${l.name}: ${format(value)}; ${isSingle?x[i].toFixed(3)+' s':data.stages[Math.min(7,Math.floor(x[i]))]}${isSingle?'':'; '+values[i].support[l.index]+' trials, '+values[i].participants[l.index]+' participants'}`);
        }
        emit();
      }
      if(isSingle){const end=boundaries.at(-1)[1];for(let i=0;i<=5;i++)svgNode('text',{x:xx(end*i/5),y:190,'text-anchor':'middle',class:'axis-label'},svg,(end*i/5).toFixed(1)+' s');}
      else boundaries.forEach((b,i)=>svgNode('text',{x:xx((b[0]+b[1])/2),y:190,'text-anchor':'middle',class:'axis-label'},svg,data.stages[i]));
      const legend=element('div',null,plot,{class:'legend'});for(const l of [selected,secondary]){const item=element('span',null,legend);element('i',null,item,{class:'swatch',style:`width:18px;height:0;border-radius:0;background:none;border-top:2px ${l.dash?'dashed':'solid'} ${l.color}`});item.append(document.createTextNode(l.name));}
    }
    drawPlot();
  }
  function timeSeries(trials){
    const single=level.get()==='Single trial',t=trials[0],values=single?t.rows.map(rowValues):averageProfile(trials),x=single?t.rows.map(r=>r[0]):Array.from({length:96},(_,i)=>(i+.5)/12),bounds=single?t.bounds.map(b=>b||[t.duration,t.duration]):data.stages.map((_,i)=>[i,i+1]);
    element('p',single?'Time is seconds since LED-on. Dots are original saved prediction targets; lines connect those targets.':'Each stage has 12 relative-time bins. Gaps have no saved targets. These averages do not preserve physical stage duration; derivative and error values were computed before averaging.',output,{class:'chart-note'});
    element('p','Each panel shows one quantity component and one error component, using separate labelled vertical scales. By default, each panel selects the largest absolute correlation among its component/error pairs for the current filters; negative and positive relationships both count. This is an exploratory selection on the viewed data, not independent confirmation. Changing either component switches that panel to Manual. Curvature is scalar. Correlations use original whole-trial paired samples, not the averaged curves: seed coefficients, trials, series and participants are averaged in that order. At least six finite paired targets and nonconstant values are required. These are descriptive associations without window-level significance tests.',output,{class:'chart-note'});
    if(single)element('p',`${key(t)} · ${t.weight} g · ${t.surface} · ${t.history}; previous weight ${t.previous_weight===null?'unavailable':t.previous_weight+' g'}.`,output,{class:'chart-note'});
    lineChart('Wrist position — reduced coordinates',x,values,bounds,single,trials,{key:'Position',components:['X','Y','Z','Magnitude']});
    lineChart('Velocity — reduced units/s',x,values,bounds,single,trials,{key:'Velocity',components:['X','Y','Z','Magnitude'],indices:[10,11,12,13],nativeOffset:18});
    lineChart('Acceleration — reduced units/s²',x,values,bounds,single,trials,{key:'Acceleration',components:['X','Y','Z','Magnitude'],indices:[14,15,16,17],nativeOffset:21});
    lineChart('Jerk — reduced units/s³',x,values,bounds,single,trials,{key:'Jerk',components:['X','Y','Z','Magnitude'],indices:[18,19,20,21],nativeOffset:24});
    lineChart('3D curvature — inverse reduced units',x,values,bounds,single,trials,{key:'Curvature',components:['Scalar'],indices:[22]});
  }
  function quantityOffset(){return {Velocity:18,Acceleration:21,Jerk:24,Position:3}[quantity.get()];}
  const binCache=new Map();
  function quantile(values,p){const sorted=[...values].sort((a,b)=>a-b),at=(sorted.length-1)*p,lo=Math.floor(at),weight=at-lo;return sorted[lo]*(1-weight)+sorted[Math.min(sorted.length-1,lo+1)]*weight;}
  function referenceBins(participant){const id=[participant,model.get(),quantity.get()].join('|');if(binCache.has(id))return binCache.get(id);const q=quantityOffset(),observed=[],error=[];for(const t of data.trials){if(t.participant!==participant)continue;for(const r of t.rows){observed.push(Math.hypot(...r.slice(q,q+3)));error.push(finiteMean(seedOffsets().map(o=>Math.hypot(...r.slice(o,o+3).map((v,i)=>v-r[3+i])))));}}const result={observed:[quantile(observed,1/3),quantile(observed,2/3)],error:[quantile(error,1/3),quantile(error,2/3)]};binCache.set(id,result);return result;}
  function nestedTrialCorrelations(t){
    const id=['nested',key(t),model.get(),stage.get(),errorView.get(),quantity.get()].join('|');if(cache.has(id))return cache.get(id);
    const cuts=referenceBins(t.participant),q=quantityOffset(),bin=(v,c)=>v<c[0]?0:v<c[1]?1:2;
    const groups=Array.from({length:9},()=>[]);
    for(const r of t.rows){if(stage.get()!=='Whole trial'&&r[1]!==data.stages.indexOf(stage.get()))continue;const observed=Math.hypot(...r.slice(q,q+3)),error=finiteMean(seedOffsets().map(o=>Math.hypot(...r.slice(o,o+3).map((v,i)=>v-r[3+i]))));groups[bin(observed,cuts.observed)*3+bin(error,cuts.error)].push(r);}
    const cells=[];
    for(let row=0;row<9;row++)for(let col=0;col<9;col++){const ob=Math.floor(row/3),eb=Math.floor(col/3),i=row%3,j=col%3,rows=groups[ob*3+eb];const estimates=seedOffsets().map(o=>rho(rows.map(r=>r[q+i]),rows.map(r=>{const e=r[o+j]-r[3+j];return errorView.get()==='Absolute error'?Math.abs(e):e;})));cells.push({rho:estimates.every(v=>Number.isFinite(v[0]))?finiteMean(estimates.map(v=>v[0])):null,n:rows.length});}
    cache.set(id,cells);return cells;
  }
  function correlationMap(trials){
    const bins=['Low','Middle','High'],axes=['X','Y','Z'];const maps=new Map(trials.map(t=>[key(t),nestedTrialCorrelations(t)]));
    element('h3',`${quantity.get()} magnitude bins × error magnitude bins`,output);
    element('p',`${errorView.get()}: each large block is a pair of magnitude bins. Inside it, rows are observed ${quantity.get().toLowerCase()} X/Y/Z and columns are error X/Y/Z. Colour shows within-trial Spearman correlation from −1 to +1. Hover or open the table for values and support. Hatched cells lack sufficient variable samples.`,output,{class:'chart-note'});
    element('p','Bin boundaries are fixed descriptive tertiles for each participant, computed over both saved series before applying condition or stage filters. Error bins use Euclidean error, averaged across seeds for CNN + ELU. Correlations are computed inside each trial/bin with at least six paired targets, then seeds, trials, series and participants are averaged in that order. Conditioning on magnitude restricts the range; differences between blocks are descriptive.',output,{class:'chart-note'});
    const box=element('div',null,output,{class:'motion-heatmap nested'}),table=element('table',null,box,{'aria-label':'Binned XYZ dynamics versus XYZ error correlations'}),thead=element('thead',null,table),top=element('tr',null,thead);
    element('th','Observed magnitude',top,{rowspan:'2',scope:'col'});element('th',quantity.get()+' axis',top,{rowspan:'2',scope:'col'});
    bins.forEach(b=>element('th','Error magnitude: '+b,top,{colspan:'3',scope:'colgroup'}));const axisHead=element('tr',null,thead);bins.forEach(()=>axes.forEach((a,i)=>element('th','Error '+a,axisHead,{scope:'col',class:i===0?'bin-start':''})));
    const body=element('tbody',null,table),details=[];const color=v=>{const rgb=v<0?[40,105,155]:[183,64,48],a=Math.abs(v);return `rgb(${rgb.map(c=>Math.round(248*(1-a)+c*a)).join(',')})`;};
    for(let row=0;row<9;row++){const ob=Math.floor(row/3),i=row%3,tr=element('tr',null,body,{class:i===0?'motion-block':''});if(i===0)element('th',bins[ob],tr,{rowspan:'3',scope:'rowgroup'});element('th',axes[i],tr,{scope:'row'});for(let col=0;col<9;col++){const eb=Math.floor(col/3),j=col%3,index=row*9+col;const supported=trials.filter(t=>Number.isFinite(maps.get(key(t))[index].rho));const value=hierarchical(supported,t=>maps.get(key(t))[index].rho),people=new Set(supported.map(t=>t.participant)).size,ss=new Set(supported.map(t=>t.participant+'/'+t.series)).size,n=supported.reduce((s,t)=>s+maps.get(key(t))[index].n,0);const label=`${bins[ob]} ${quantity.get().toLowerCase()} magnitude / ${bins[eb]} error magnitude; ${quantity.get()} ${axes[i]} versus error ${axes[j]}: ${format(value)}; ${supported.length} trials, ${people} participants, ${n} paired targets`;
      const td=element('td',null,tr,{class:[j===0?'bin-start':'',value===null?'unsupported':''].join(' '),style:value===null?'':`background:${color(value)}`,title:label,'aria-label':label,tabindex:'0'});td.dataset.rho=value===null?'':String(value);td.dataset.trials=supported.length;td.dataset.people=people;td.dataset.targets=n;details.push([bins[ob],bins[eb],quantity.get()+' '+axes[i],'Error '+axes[j],value,people,ss,supported.length,n]);}}
    const legend=element('div',null,output,{class:'motion-scale'});element('span','−1',legend);element('i',null,legend);element('span','0',legend);element('i',null,legend,{class:'positive'});element('span','+1',legend);
    const detail=element('details',null,output);element('summary','Correlation values and support',detail);const scroll=element('div',null,detail,{class:'table'}),dt=element('table',null,scroll),dh=element('tr',null,element('thead',null,dt));['Observed bin','Error bin','Observed axis','Error axis','Mean Spearman ρ','Participants','Series','Trials','Paired targets'].forEach(c=>element('th',c,dh));const db=element('tbody',null,dt);details.forEach(r=>{const tr=element('tr',null,db);r.forEach(v=>element('td',format(v),tr));});
    const boundaries=element('details',null,output);element('summary','Bin boundaries and interpretation',boundaries);element('p','Low is below the lower tertile; Middle is from the lower tertile up to the upper tertile; High starts at the upper tertile. Magnitudes use reduced-coordinate units. The same boundaries apply when selecting another stage or condition. Whole-trial associations can reflect stage composition. No window-level p-values are reported.',boundaries,{class:'chart-note'});const bt=element('table',null,element('div',null,boundaries,{class:'table'})),bh=element('tr',null,element('thead',null,bt));['Participant','Observed lower','Observed upper','Error lower','Error upper'].forEach(c=>element('th',c,bh));const bb=element('tbody',null,bt);ordered(trials.map(t=>t.participant)).forEach(person=>{const b=referenceBins(person),tr=element('tr',null,bb);[person,...b.observed,...b.error].forEach(v=>element('td',format(v),tr));});
  }
  function draw(){
    output.replaceChildren();person.s.disabled=level.get()==='Cohort average';person.s.closest('label').hidden=level.get()==='Cohort average';trialSelect.closest('label').hidden=level.get()!=='Single trial';quantity.s.closest('label').hidden=mode.get()!=='Correlation heatmap';stage.s.closest('label').hidden=mode.get()!=='Correlation heatmap';
    if(['Single trial','Condition average','Series average'].includes(level.get())&&series.get()==='All')series.s.value='1';
    if(level.get()==='Condition average'&&weight.get()==='All')weight.s.value=String(weight.values.indexOf('330 g'));
    let trials=selectedTrials();const old=state.get('Trial')||trialSelect.value;trialSelect.replaceChildren();for(const t of trials)element('option',`S${t.series} · Trial ${t.trial} · ${t.weight} g · ${t.history}`,trialSelect,{value:key(t)});if(trials.some(t=>key(t)===old))trialSelect.value=old;trialSelect.disabled=level.get()!=='Single trial';if(level.get()==='Single trial')trials=trials.filter(t=>key(t)===trialSelect.value);
    const p=new Set(trials.map(t=>t.participant)).size,ss=new Set(trials.map(t=>t.participant+'/'+t.series)).size;status.textContent=`${trials.length} trials · ${ss} series · ${p} ${p===1?'participant':'participants'}. Surface is fixed sandpaper in these saved series. ${level.get()==='Single trial'?'':'Averages weight trials equally within series, series within participant, and participants within cohort.'}`;
    for(const c of registered)if(c.name!=='Display')state.set(c.name,c.get());if(level.get()==='Single trial')state.set('Trial',trialSelect.value);if(!trials.length){element('p','No trials match these conditions.',output);return;}if(mode.get()==='Correlation heatmap')correlationMap(trials);else timeSeries(trials);
  }
  [mode,person,series,model,weight,surface,history,surfaceHistory,stage,errorView,quantity].forEach(c=>c.s.addEventListener('change',draw));trialSelect.addEventListener('change',()=>{state.set('Trial',trialSelect.value);draw();});level.s.addEventListener('change',()=>{series.s.value=String(['Single trial','Condition average','Series average'].includes(level.get())?1:0);draw();});draw();return {refresh(){for(const c of registered){if(c.name==='Display')continue;const v=state.get(c.name);if(c.values.includes(v))c.s.value=String(c.values.indexOf(v));}draw();}};
}
