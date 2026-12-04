import {scaled,trainClassifier,classifyHead,type Classifier,type ClassRow} from './classifier';
import {unit,dot,type Encoder,type Vector} from './index';
export type CompatibilityMode='bi'|'cross';
export type Candidate={label:string;description:string};
export type CompatibilityGroup={kind:string;question:string;state:string;options:Candidate[];order:string[]};
export type CompatibilityArtifact={mode:CompatibilityMode;modes?:Record<string,CompatibilityMode>;heads:Record<string,Classifier>};
export type Embed=(text:string)=>Promise<Vector>;
export const candidateText=(question:string,c:Candidate)=>'Question: '+question+' Candidate: '+c.description;
export async function candidateFeatures(mode:CompatibilityMode,embed:Embed,state:string,question:string,c:Candidate):Promise<Vector>{
 const q=candidateText(question,c);
 if(mode==='cross')return scaled(await embed('State: '+state+' '+q));
 const a=unit(await embed(state)),b=unit(await embed(q));
 return [...scaled(a),...scaled(b),...a.map((v,i)=>v*b[i]*a.length),...a.map((v,i)=>Math.abs(v-b[i])*Math.sqrt(a.length)),dot(a,b)];
}
export function difference(a:Vector,b:Vector):Vector{return a.map((v,i)=>v-b[i])}
export async function trainCompatibility(groups:CompatibilityGroup[],embed:Embed,mode:CompatibilityMode,epochs:number,lr:number,progress?:(epoch:number,loss:number)=>void):Promise<CompatibilityArtifact>{
 const rows:Record<string,ClassRow[]>={};
 for(const g of groups){const vectors=await Promise.all(g.options.map(c=>candidateFeatures(mode,embed,g.state,g.question,c)));const target=rows[g.kind]??=[];
 if(g.kind==='rank'){for(let i=0;i<g.options.length;i++)for(let j=i+1;j<g.options.length;j++){const a=g.order.indexOf(g.options[i].label),b=g.order.indexOf(g.options[j].label),v=difference(vectors[i],vectors[j]);target.push({x:v,y:a<b?'win':'lose'},{x:v.map(x=>-x),y:a<b?'lose':'win'})}}
 else for(let i=0;i<g.options.length;i++)target.push({x:vectors[i],y:g.options[i].label===g.order[0]?'win':'lose'});
 }
 const heads:Record<string,Classifier>={};for(const [kind,examples] of Object.entries(rows))heads[kind]=await trainClassifier(examples,epochs,Math.min(lr,.005),32,progress,true);return {mode,heads};
}
export async function rankCompatibility(artifact:CompatibilityArtifact,kind:string,embed:Embed,state:string,question:string,options:Candidate[]){
 const head=artifact.heads[kind];if(!head)return undefined;
 const vectors=await Promise.all(options.map(c=>candidateFeatures(artifact.modes?.[kind]??artifact.mode,embed,state,question,c))),win=head.labels.indexOf('win');
 const p=(v:Vector)=>win<0?0:classifyHead(head,v)[win];
 if(kind==='rank'){const totals=options.map(()=>0);for(let i=0;i<options.length;i++)for(let j=i+1;j<options.length;j++){const v=difference(vectors[i],vectors[j]),prob=(p(v)+1-p(v.map(x=>-x)))/2;totals[i]+=prob;totals[j]+=1-prob}return options.map((c,i)=>({label:c.label,score:totals[i]/Math.max(1,options.length-1)})).sort((a,b)=>b.score-a.score)}
 return options.map((c,i)=>({label:c.label,score:p(vectors[i])})).sort((a,b)=>b.score-a.score);
}
