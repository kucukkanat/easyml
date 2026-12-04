import {dot,unit,type Vector} from './index';
// Compact supervised classifier: shuffled minibatch AdamW, optional nonlinear hidden layer.
export type Classifier={labels:string[];input:number;hidden:number;w:number[];b:number[];out:number[];bias:number[]};
export type ClassRow={x:Vector;y:string};
const softmax=(v:number[])=>{const m=Math.max(...v),e=v.map(x=>Math.exp(x-m)),s=e.reduce((a,b)=>a+b,0);return e.map(x=>x/s)};
function forward(m:Classifier,x:Vector){const z=m.hidden?Array.from({length:m.hidden},(_,j)=>Math.tanh(m.b[j]+dot(m.w.slice(j*m.input,(j+1)*m.input),x))):x;const p=softmax(m.labels.map((_,j)=>m.bias[j]+dot(m.out.slice(j*z.length,(j+1)*z.length),z)));return {z,p}}
export function classifyHead(m:Classifier,x:Vector){return forward(m,x).p}
export async function trainClassifier(rows:ClassRow[],epochs:number,lr:number,hidden=32,onEpoch?:(epoch:number,loss:number)=>void,balance=false):Promise<Classifier>{
 if(!rows.length)throw Error('Empty classifier');let seed=17;const rand=()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296;
 const labels=[...new Set(rows.map(r=>r.y))],input=rows[0].x.length,d=hidden||input,n=labels.length;
 const init=(n:number,s:number)=>Array.from({length:n},()=> (rand()*2-1)*s);
 const m:Classifier={labels,input,hidden,w:init(hidden*input,Math.sqrt(6/(input+hidden))),b:Array(hidden).fill(0),out:init(n*d,Math.sqrt(6/(d+n))),bias:Array(n).fill(0)};
 const params=[m.w,m.b,m.out,m.bias],mom=params.map(p=>p.map(()=>0)),vel=params.map(p=>p.map(()=>0));let step=0;
 const order=rows.map((_,i)=>i);const counts=new Map<string,number>();for(const row of rows)counts.set(row.y,(counts.get(row.y)??0)+1);const weights=labels.map(l=>balance?Math.sqrt(rows.length/(labels.length*counts.get(l)!)):1);
 for(let e=1;e<=epochs;e++){for(let i=order.length-1;i>0;i--){const j=Math.floor(rand()*(i+1));[order[i],order[j]]=[order[j],order[i]]}let loss=0;
 for(let offset=0;offset<order.length;offset+=16){const batch=order.slice(offset,offset+16),g=params.map(p=>p.map(()=>0));for(const idx of batch){const r=rows[idx],y=labels.indexOf(r.y),{z,p}=forward(m,r.x);loss-=weights[y]*Math.log(Math.max(p[y],1e-12));const dz=Array(d).fill(0);for(let j=0;j<n;j++){const v=weights[y]*(p[j]-(j===y?1:0));g[3][j]+=v;for(let k=0;k<d;k++){g[2][j*d+k]+=v*z[k];dz[k]+=v*m.out[j*d+k]}}if(hidden)for(let j=0;j<hidden;j++){const v=dz[j]*(1-z[j]*z[j]);g[1][j]+=v;for(let k=0;k<input;k++)g[0][j*input+k]+=v*r.x[k]}}
 step++;for(let j=0;j<params.length;j++)for(let k=0;k<params[j].length;k++){const a=g[j][k]/batch.length;mom[j][k]=.9*mom[j][k]+.1*a;vel[j][k]=.999*vel[j][k]+.001*a*a;params[j][k]-=lr*(mom[j][k]/(1-.9**step)/(Math.sqrt(vel[j][k]/(1-.999**step))+1e-8)+(j%2===0?.001*params[j][k]:0))}}
 onEpoch?.(e,loss/rows.length);await new Promise<void>(resolve=>setTimeout(resolve,0))}
 return m
}
export function scaled(v:Vector){const s=Math.sqrt(v.length);return unit(v).map(x=>x*s)}
