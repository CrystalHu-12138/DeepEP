import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';

const dir=path.dirname(fileURLToPath(import.meta.url));
const plan=JSON.parse(fs.readFileSync(path.join(dir,'plan.json')));
const source=process.argv.slice(2).find(x=>!x.startsWith('--')) || path.resolve(dir,'../../megamoe');
const range=n=>Array.from({length:n},(_,i)=>i);
const sum=a=>a.reduce((x,y)=>x+y,0);
const max=a=>Math.max(0,...a);
const q=(a,p)=>{const n=p*(a.length-1);return a[Math.floor(n)]+(n%1)*(a[Math.ceil(n)]-a[Math.floor(n)])};
const round=n=>Math.round(n*1000)/1000;
const write=(f,d)=>fs.writeFileSync(path.join(dir,f),JSON.stringify(d,(_,x)=>typeof x==='number'?round(x):x,2)+'\n');
const read=f=>fs.readFileSync(path.join(dir,f),'utf8');
function extract(){
 const all={},sources=[];
 for(const r of range(8)){
   const file=path.join(source,r?'rsi-ep8-results/urshare21/critical19':'rsi-history/rsi/ep8/urshare21/export/timer/insight','rank000'+r+'_step19.csv');
   const raw=fs.readFileSync(file);
   const [h,...rows]=raw.toString().trim().split(/\r?\n/);
   assert(h.startsWith('rank,path,core,lane,index,stage,slot,x,y,start_cycle,end_cycle,duration_us'));
   sources.push({file:path.relative(source,file),rows:rows.length,sha256:createHash('sha256').update(raw).digest('hex')});
   for(const row of rows){
     const v=row.split(',',13);assert.equal(+v[0],r);
     const key=v[3]+'.'+v[5]+(+v[6]===-1?'.shared':'');
     (all[key]??=[]).push(+v[11]);
   }
 }
 const stats={};
 for(const k of Object.keys(all).sort()){
   const a=all[k].sort((x,y)=>x-y);
   stats[k]={n:a.length,p10:q(a,.1),p50:q(a,.5),mean:sum(a)/a.length,p90:q(a,.9),sum:sum(a)};
 }
 assert.equal(stats['AIV0.GetPair'].n,8*128*32);
 assert.equal(stats['AIC.DownDgrad'].n,8*128*7);
 assert.equal(stats['AIC.GateUpWgrad'].n,8*16*392);
 assert.equal(stats['AIV0.PutDw1'].n,8*8*28*4);
 write('timer.json',{sources,stats});
}
if(!process.argv.includes('--cached'))extract();
const stats=JSON.parse(read('timer.json')).stats;
const M=(stage,metric='p50')=>stats[stage][metric];
const mean=stage=>M(stage,'mean');
const tasks={};
for(const s of [false,true]){
 const k=s?'.shared':'';
 const V=t=>M('AIV1.'+t+k);
 const A=t=>M('AIC.'+t+k);
 tasks['C3'+k]=A('DownDgrad');tasks['C5'+k]=A('GateUpDgrad');
 tasks['C4'+k]=A('DownWgrad');tasks['C6'+k]=A('GateUpWgrad');
 tasks['Input'+k]=s?V('PackDy')+V('PackDyTokens')+V('PackXTokens'):['PackDy','PackDyTokens','PackXTokens'].reduce((z,x)=>z+M('AIV0.'+x),0);
 tasks['U'+k]=V('Activation')+V('PackUTokens');
 tasks['Z'+k]=V('ActivationGrad')+(s?0:V('GradDot'))+2*(V('PackZ')+V('PackZTokens'));
}
const quiet=stats['AIV0.UrmaDwQuiet'].sum/(stats['AIV0.PutDw1'].n+stats['AIV0.PutDw2'].n);
Object.assign(tasks,{
  Metadata:M('AIV0.Metadata'), GetPair:M('AIV0.GetPair'), PutDx:mean('AIV0.PutDx'), DxReady:M('AIV1.DxReady'), ReduceDp:M('AIV1.ReduceDp'),
  PutDw1:mean('AIV0.PutDw1')+quiet, PutDw2:mean('AIV0.PutDw2')+quiet,
  PackW1tile:M('AIV0.OwnerTileW1'), PackW2tile:M('AIV0.OwnerTileW2'),
  Combine32:2*(M('AIV1.Combine')+M('AIV1.GatherDp')),ReduceDw32:2*(M('AIV0.ReduceDw1')+M('AIV0.ReduceDw2')),
  PullW2:M('AIV0.GetPair')*(3584*1792*33/32)/(8*2*3584*33/32)
});
tasks.PullW1=2*tasks.PullW2;
const correction=process.argv.find(x=>x.startsWith('--costs='));
if(correction){
 const measured=JSON.parse(fs.readFileSync(correction.slice(8),'utf8'));
 for(const [key,value] of Object.entries(measured)){
  assert(Object.hasOwn(tasks,key)&&Number.isFinite(value)&&value>0,'invalid task cost '+key);
  tasks[key]=value;
 }
}
write('task-costs.json',tasks);

// Directed acyclic graph. Each edge is a local producer-to-consumer relation.
// Task resources are physical cores AIC 0..31, AIV0 32..63 and AIV1 64..95.
const grids={
  shared:[[7,6,6,6,6,6,6,6],[3,4,4,4,4,3,3,3],[7,7,7,7,7,7,7,7],[12,12,12,12,11,13,13,13]],
  8:[[7,5,5,5,7,7,7,6],[2,2,2,2,2,1,1,2],[3,4,3,3,3,4,4,4],[13,10,13,13,13,13,13,10]],
  9:[[6,6,7,6,6,6,6,6],[2,2,1,2,2,2,1,2],[3,3,4,4,4,3,4,3],[13,13,13,10,10,13,13,13]],
  0:[[6,6,6,6,6,6,7,6],[2,2,2,1,2,2,1,2],[4,4,3,4,3,3,4,3],[10,10,13,13,13,13,13,13]],
  1:[[6,6,7,6,6,6,6,6],[2,2,1,2,2,2,1,2],[3,3,4,3,4,4,4,3],[13,13,13,13,10,10,13,13]],
  2:[[6,6,6,6,6,6,6,7],[2,2,1,2,2,2,2,1],[4,4,4,3,3,3,3,4],[10,10,13,13,13,13,13,13]],
  3:[[6,6,6,7,6,6,6,6],[2,2,2,1,2,2,2,1],[3,3,3,4,4,4,3,4],[13,13,13,13,10,10,13,13]]
};
function cubeMap(s,blocks){
 if(s!==16&&blocks!==8)return (_,i)=>i%32;
 const maps=grids[s===16?'shared':s===8||s===9?s:s%4].map(a=>{
   const waves=Math.min(...a),out=range(32*waves).map(i=>i%32);
   a.forEach((v,j)=>{for(let i=waves;i<v;i++)for(let c=0;c<4;c++)out.push(4*j+c)});
   return out;
 });
 assert.deepEqual(maps.map(x=>x.length),[196,7*blocks,14*blocks,392]);
 return (op,i)=>maps[op][i];
}
function build(rank,{reserve=true,pull=1,tail=1.5,dx=1,pack=1,castOnly=false,repWave=true}={}){
 const nodes=[], incoming=plan.replicas[rank], slots=plan.slots[rank], n=incoming.length;
 assert.equal(sum(slots),32768);assert.equal(slots.length,8+n);
 const workers=32-(reserve?n:0), endHome=[], pulls=[], returns=[], dw=[], active=[];
 const mk=(op,s,c,d,deps=[],idx=0)=>{
  const t={id:nodes.length,op,s,c,d,idx,out:[],dep:deps.length};
  nodes.push(t);for(const p of deps)p.out.push(t);
  return t;
 };
 const fence=(s,deps)=>mk('join',s,-1,0,deps);
 for(let i=0;i<n;i++){
  const w2=mk('pull2',8+i,64-n+i,tasks.PullW2*pull);
  const w1=mk('pull1',8+i,64-n+i,tasks.PullW1*pull,[w2]);
  pulls[i]=[w2,w1];
 }
 for(const s of [16,...range(n).map(i=>8+i),...range(8)]){
  const shared=s===16,rep=s>=8&&!shared;
  const rows=shared?4096:slots[s],blocks=Math.ceil(rows/256);
  if(!rows)continue;
  active.push(s);
  const k=shared?'.shared':'';
  const core=cubeMap(s,blocks);
  const homeWait=s<8&&endHome[s]?[endHome[s]]:[];
  const firstReturn=returns.length;
  const gate=rep?pulls[s-8]:[];
  const weight=(op,count,ready)=>fence(s,range(workers).map(c=>
      mk(op,s,32+c,Math.ceil((count-c)/workers)*tasks['PackW'+op.at(-1)+'tile']*pack,ready?[ready]:homeWait)));
  const w2=weight('w2',196,gate[0]),w1=weight('w1',392,gate[1]);
  const u=[],z=range(7).map(()=>[]),casts=[],input=[];
  const owner=i=>(i+(shared?0:(s%4)*Math.floor(workers/4)))%workers;
  for(let b=0;b<blocks;b++){
   const last=rows-b*256<256,scale=last?tail:1;
   const pair=shared?null:fence(s,range(32).map(c=>mk('dispatch',s,64+c,tasks.GetPair,homeWait,b)));
   const packed=fence(s,range(8).map(sh=>mk('input',s,shared?32+(8*b+sh)%workers:64+(8*b+sh)%32,
      tasks['Input'+k]*scale,pair?[pair]:[],b)));
   input.push(packed);
   const stripes=[];
   for(let j=0;j<7;j++){
    const i=7*b+j,c=owner(i);
    const d=mk('C3',s,core(1,i),tasks['C3'+k],[w2,packed],i);
    u.push(mk('U',s,32+c,tasks['U'+k]*scale,pair?[pair]:[],i));
    const g=mk('Z',s,32+c,tasks['Z'+k]*scale,[d],i);
    z[j].push(g);stripes.push(g);
   }
   const ready=fence(s,stripes);
   const c5=fence(s,range(14).map(col=>mk('C5',s,core(2,14*b+col),tasks['C5'+k],[w1,ready],14*b+col)));
   if(!shared){
    const dp=mk('dp',s,32+b%workers,tasks.ReduceDp*scale,[ready],b);
    const cast=fence(s,range(4).map(sh=>mk('cast',s,32+(4*b+sh)%workers,last?tasks.PutDx:tasks.DxReady,[c5],b)));
    casts.push(cast);
    for(let c=0;c<32;c++)returns.push(mk('dx',s,64+c,tasks.PutDx*dx,[dp,cast],b));
   }
  }
  if(rep)endHome[s-8]=fence(s,castOnly?casts:returns.slice(firstReturn));
  const x=fence(s,input),uReady=fence(s,[x,...u]),zReady=z.map(a=>fence(s,[x,...a]));
  for(const part of [2,1]){
   const cols=14,rowsDW=part===2?14:28;
   // K steps scale with padded panel count. Use the measured 8/16-panel
   // anchors, a nonnegative slope and a floor of one half the 8-panel time.
   const base=tasks[part===2?'C4':'C6'];
   const cost=shared?tasks[part===2?'C4.shared':'C6.shared']:
      Math.max(base*.5,base+(blocks-8)*(Math.min(2*base,tasks[part===2?'C4.shared':'C6.shared'])-base)/8);
   for(let m=0;m<rowsDW;m++){
    const row=[];
    for(let col=0;col<cols;col++){
     const i=part===2?m*14+col:(col%7)*56+2*m+Math.floor(col/7);
     row.push(mk(part===2?'C4':'C6',s,core(part===2?0:3,i),cost,[part===2?uReady:zReady[col%7]],i));
    }
    if(!rep)continue;
    const peer=Math.floor(incoming[s-8]/8);
    const g=part===2?4:8,first=part===2?(peer+2*s+m)%4:(4*s+m)%8;
    const done=fence(s,row);
    for(let c=first;c<32;c+=g)dw.push(mk('dw',s,64+c,tasks['PutDw'+part],[done],m));
   }
  }
 }
 const load=Array(96).fill(0);
 for(const t of nodes)if(t.c>=0)load[t.c]+=t.d;
 const bound=[0,32,64].map(i=>max(load.slice(i,i+32)));
 return {nodes,rank,slots,workers,pulls,returns,dw,active,bound,repWave};
}
function push(h,x){
 let i=h.length;
 while(i){const p=(i-1)>>1;if(h[p].key<=x.key)break;h[i]=h[p];i=p}
 h[i]=x;
}
function pop(h){
 const root=h[0],last=h.pop();
 if(h.length){
  let i=0;
  while(2*i+1<h.length){
   let k=2*i+1;if(k+1<h.length&&h[k+1].key<h[k].key)k++;
   if(h[k].key>=last.key)break;
   h[i]=h[k];i=k;
  }
  h[i]=last;
 }
 return root;
}
function simulate(g,p,detail=false){
 const {nodes,rank,slots,workers,pulls,returns,dw,active,bound}=g;
 const order=Array(17).fill(0);
 const by=(s,t)=>p.order==='slot'?s-t:p.order==='long'?slots[t]-slots[s]:slots[s]-slots[t];
 const ranking=[16,...active.filter(s=>s>=8&&s<16).sort(by),...active.filter(s=>s<8).sort(by)];
 ranking.forEach((s,i)=>order[s]=i);
 const v=p.vector==='grad'?['pull2','pull1','cast','dp','w2','input','Z','w1','U']:
          ['pull2','pull1','cast','dp','w2','input','U','Z','w1'];
 const a=p.cube==='grad'?['C3','C5','C6','C4']:['C4','C3','C5','C6'];
 const comm=p.comm==='return'?['dx','dw','input','dispatch']:p.comm==='dw'?['dw','dx','input','dispatch']:['input','dispatch','dx','dw'];
 const priority={};for(const list of [a,v,comm])for(const [i,k] of list.entries())priority[k]=i;
 const avail=range(96).map(()=>[]),busy=Array(96).fill(false),heap=[],ids=range(96),last=Array(96).fill(null);
 for(const t of nodes){
  t.left=t.dep;t.prev=null;
  const level=t.op==='input'&&t.c<64?v.indexOf(t.op):priority[t.op];
  t.key=t.c<0?0:((p.scan==='slot'?order[t.s]*16+level:level*20+order[t.s])*1024+t.idx)*1e5+t.id;
  if(t.op.startsWith('pull'))t.key=-2e10+t.id;
  if(g.repWave&&t.op==='dispatch'&&t.s>=8)t.key=-1e10+1000*t.idx+t.s;
  if(!t.dep)push(avail[t.c],t);
 }
 let total=0,now=0,critical=null;
 function finish(t){
  t.end=now;total++;
  for(const s of t.out)if(!--s.left){
   s.prev=t;
   if(s.c<0)finish(s);else push(avail[s.c],s);
  }
 }
 for(;;){
  for(const c of ids)if(!busy[c]&&avail[c].length){
   const t=pop(avail[c]);busy[c]=true;
   if(last[c]?.end===now)t.prev=last[c];
   push(heap,{key:now+t.d,t});
  }
  if(!heap.length)break;
  now=heap[0].key;
  do{
   const {t}=pop(heap);busy[t.c]=false;last[t.c]=t;critical=t;finish(t);
  }while(heap.length&&heap[0].key===now);
 }
 assert.equal(total,nodes.length);
 const peak=tt=>tt.reduce((a,t)=>Math.max(a,t.end),0);
 const out={rank,workers,duration:now,dx:peak(returns),dw:peak(dw),bound,ranking};
 if(detail){
  const chain={};
  for(let t=critical;t;t=t.prev)if(t.d)chain[t.op]=(chain[t.op]||0)+t.d;
  assert(Math.abs(sum(Object.values(chain))-now)<1e-5);
  out.chain=chain;
  out.pullEnd=peak(pulls.flat());
  out.end=[0,32,64].map(i=>peak(last.slice(i,i+32).filter(Boolean)));
 }
 return out;
}

const policies=[];
for(const order of ['slot','long','short'])for(const vector of ['grad','up'])for(const cube of ['grad','wgrad'])
 for(const comm of ['input','return','dw'])for(const scan of ['slot','op'])policies.push({order,vector,cube,comm,scan});
const graphs=opts=>range(8).map(r=>build(r,opts));
function trial(gs,p,detail=false){
 const ranks=gs.map(g=>simulate(g,p,detail));
 const home=Array(8).fill(0);
 for(const row of plan.replicas)for(const expert of row)home[Math.floor(expert/8)]++;
 const end=max(ranks.map(r=>r.duration)), dx=max(ranks.map(r=>r.dx)),dw=max(ranks.map(r=>r.dw));
 const bound=max(ranks.map(r=>max(r.bound)));
 // All rank flows are independent until the synthetic return join. Allow
 // rank-local completion overlap but use worst sender as a conservative gate.
 for(const r of ranks){
   r.combineEnd=Math.max(r.duration,dx)+tasks.Combine32;
   r.reduceEnd=Math.max(r.duration,home[r.rank]?dw:0)+home[r.rank]*tasks.ReduceDw32;
   r.finish=tasks.Metadata+Math.max(r.combineEnd,r.reduceEnd);
 }
 const sorted=ranks.toSorted((a,b)=>b.finish-a.finish||b.duration-a.duration);
 return {p,us:sorted[0].finish,slowest:sorted[0].rank,second:sorted[1].rank,mean:sum(ranks.map(r=>r.finish))/8,
    computeEnd:end,dx,dw,bound:tasks.Metadata+bound,...(detail?{ranks}: {})};
}
const gs=graphs({});
const results=policies.map(p=>trial(gs,p)).sort((a,b)=>a.us-b.us||a.mean-b.mean);
const best=results[0].p;
console.log('best',results[0]);
const baseline={order:'slot',vector:'grad',cube:'wgrad',comm:'input',scan:'slot'};
const ref=trial(gs,baseline,true);
const winner=trial(gs,best,true);
const changes={};
const regret=results.map(x=>({p:x.p,maxRegret:x.us/results[0].us-1,summedRegret:x.us/results[0].us-1}));
// Restore the best nominal placement before exporting per-core intervals.
trial(gs,best,true);
const rows=['rank,task,lane,core,op,slot,index,start_us,end_us,duration_us,critical_predecessor'];
for(const g of gs){
  const check=Array(96).fill(0);
  for(const t of g.nodes.toSorted((a,b)=>a.end-b.end)){
    for(const o of t.out)assert(o.end-o.d+1e-6>=t.end);
    if(t.c<0)continue;
    assert(t.end-t.d+1e-6>=check[t.c]);check[t.c]=t.end;
    let prev=t.prev;
    while(prev&&prev.c<0)prev=prev.prev;
    const name=t.op==='dw'?(t.d===tasks.PutDw1?'dw1':'dw2'):t.op;
    const start=prev?.end??0;
    assert(Math.abs(start+t.d-t.end)<1e-6);
    rows.push([g.rank,t.id,['AIC','AIV0','AIV1'][t.c>>5],t.c%32,name,t.s,t.idx,round(start),round(t.end),round(t.d),prev?.id??''].join(','));
  }
}
fs.writeFileSync(path.join(dir,'schedule.csv'),rows.join('\n')+'\n');
console.log(rows.length-1,'non-overlapping task intervals verified');
for(const [k,opts] of Object.entries({castOnly:{castOnly:true},interleave:{repWave:false},static:{reserve:false},fastPull:{pull:.5},slowPull:{pull:2},
  tail1:{tail:1},tail3:{tail:3},fastDx:{dx:.7},slowDx:{dx:1.3},slowPack:{pack:1.5}})){
 const gg=graphs(opts);
 changes[k]={fixed:trial(gg,best),ref:trial(gg,baseline)};
 if(k!=='static' && k!=='interleave' && k!=='castOnly'){
  const scenarios=regret.map(x=>trial(gg,x.p).us);
  const minimum=Math.min(...scenarios);
  changes[k].minimum=minimum;
  regret.forEach((x,i)=>{const v=scenarios[i]/minimum-1;x.maxRegret=Math.max(x.maxRegret,v);x.summedRegret+=v});
 }
}
regret.sort((a,b)=>a.maxRegret-b.maxRegret||a.summedRegret-b.summedRegret);
const robust=trial(gs,regret[0].p);
const table=['policy,nominal_us,max_regret_percent'];
for(const x of regret)table.push([Object.values(x.p).join('/'),round(results.find(r=>r.p===x.p).us),round(100*x.maxRegret)].join(','));
fs.writeFileSync(path.join(dir,'policy.csv'),table.join('\n')+'\n');
write('solution.json',{winner,ref,changes,robust,results,regret:regret.map(({p,maxRegret,summedRegret})=>({p,maxRegretPercent:100*maxRegret,meanRegretPercent:100*summedRegret/8}))});
console.log('ref',ref.us,'static',changes.static.fixed.us,'critical',winner.ranks[winner.slowest]);
