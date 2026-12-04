import {scaled,classifyHead,type Classifier} from './classifier';
import type {Encoder,Vector} from './index';
import type {Span} from './decision';
type Token=Awaited<ReturnType<Encoder['encode']>>['tokens'][number];
export type BioTransitions={start:number[];next:number[][]};
export function bioFeatures(tokens:Token[],i:number,text:string):Vector{
 const t=tokens[i],s=text.slice(t.start,t.end),zero=t.vector.map(()=>0);
 const neighbor=(j:number)=>tokens[j]?scaled(tokens[j].vector).map(x=>x*.5):zero;
 return [...scaled(t.vector),...neighbor(i-1),...neighbor(i+1),Number(/^\p{Lu}/u.test(s))*3,Number(/\d/u.test(s))*3,Number(i===0)*2,Number(i===tokens.length-1)*2,Math.min(s.length,20)/5];
}
export function bioLabels(tokens:Token[],gold:Span[]):string[]{
 const out=tokens.map(()=> 'O');
 for(const s of [...gold].sort((a,b)=>a.start-b.start)){const indices=tokens.map((t,i)=>({t,i})).filter(({t})=>t.start>=s.start&&t.end<=s.end).map(x=>x.i);
 if(!indices.length||tokens[indices[0]].start!==s.start||tokens[indices[indices.length-1]].end!==s.end||indices.some(i=>out[i]!=='O'))throw Error('BIO requires aligned, non-overlapping entity spans');
 indices.forEach((i,j)=>out[i]=(j?'I:':'B:')+s.type)}
 return out
}
export const allowed=(previous:string|undefined,next:string)=>!next.startsWith('I:')||previous==='B:'+next.slice(2)||previous===next;
export function fitTransitions(labels:string[],sequences:string[][]):BioTransitions{
 const start=labels.map(l=>allowed(undefined,l)?1:0),next=labels.map(a=>labels.map(b=>allowed(a,b)?1:0));
 for(const seq of sequences){if(!seq.length)continue;const first=labels.indexOf(seq[0]);if(first>=0)start[first]++;for(let i=1;i<seq.length;i++){const a=labels.indexOf(seq[i-1]),b=labels.indexOf(seq[i]);if(a>=0&&b>=0&&allowed(labels[a],labels[b]))next[a][b]++}}
 const normalize=(v:number[])=>{const sum=v.reduce((a,b)=>a+b,0);return v.map(x=>x?Math.log(x/sum):-1e9)};
 return {start:normalize(start),next:next.map(normalize)}
}
export function decodeBio(labels:string[],emissions:number[][],trans:BioTransitions,strength=.35):number[]{
 if(!emissions.length)return [];
 const n=labels.length,back:number[][]=[];let dp=labels.map((l,j)=>allowed(undefined,l)?Math.log(Math.max(emissions[0][j],1e-12))+strength*trans.start[j]:-Infinity);
 for(let t=1;t<emissions.length;t++){const prev=dp;const indices:number[]=[];dp=labels.map((l,j)=>{let best=-Infinity,idx=0;for(let i=0;i<n;i++){if(!allowed(labels[i],l))continue;const s=prev[i]+strength*trans.next[i][j];if(s>best){best=s;idx=i}}indices[j]=idx;return best+Math.log(Math.max(emissions[t][j],1e-12))});back.push(indices)}
 const path=[dp.indexOf(Math.max(...dp))];for(let i=back.length-1;i>=0;i--)path.unshift(back[i][path[0]]);return path
}
export function predictBio(head:Classifier,trans:BioTransitions,tokens:Token[],text:string,strength=.35){
 const emissions=tokens.map((_,i)=>classifyHead(head,bioFeatures(tokens,i,text))),path=decodeBio(head.labels,emissions,trans,strength);
 const spans:(Span&{text:string;score:number})[]=[];
 for(let i=0;i<tokens.length;i++){const label=head.labels[path[i]],t=tokens[i],score=emissions[i][path[i]];if(label.startsWith('B:'))spans.push({type:label.slice(2),start:t.start,end:t.end,text:text.slice(t.start,t.end),score});else if(label.startsWith('I:')){const last=spans.at(-1);if(last&&last.type===label.slice(2)){last.end=t.end;last.text=text.slice(last.start,last.end);last.score=Math.min(last.score,score)}}}
 return spans
}
