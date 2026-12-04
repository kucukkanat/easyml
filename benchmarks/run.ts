import {EasyML,DecisionModel,models,createEncoder,type ModelName,type Encoder,type DecisionArtifact} from '../src/index';
import {schema,test,challenge,validation,finalTest,bioTraining,stress} from './synthetic';
import {dynamicSchema,dynamicTraining,dynamicValidation,dynamicTest,dynamicFinal,extraCompatibility} from './dynamic';
const base=(process.argv[2]||'minilm') as ModelName;
if(!Object.hasOwn(models,base))throw Error('Unknown base model');
const start=performance.now(),raw=await createEncoder(base);
const cache=new Map<string,Awaited<ReturnType<Encoder['encode']>>>();
const encoder:Encoder={async encode(text){if(!cache.has(text))cache.set(text,await raw.encode(text));return cache.get(text)!}};
async function dynamicEval(model:DecisionModel<typeof schema>,data:typeof dynamicTest){const counts:Record<string,{correct:number;total:number}>={};let pairs=0,correctPairs=0;for(const sample of data){const p=await model.predict({state:sample.state,schema:dynamicSchema});for(const [k,gold] of Object.entries(sample.answers)){const t=counts[k]??={correct:0,total:0};t.total++;const actual=(p.answers as Record<string,unknown>)[k];t.correct+=Number(JSON.stringify(actual)===JSON.stringify(gold));if(k==='routing'){const a=actual as string[],b=gold as string[];for(let i=0;i<b.length;i++)for(let j=i+1;j<b.length;j++){pairs++;correctPairs+=Number(a.indexOf(b[i])<a.indexOf(b[j]))}}}}return {metrics:Object.fromEntries(Object.entries(counts).map(([k,t])=>[k,{accuracy:t.correct/t.total,samples:t.total}])),pairwiseAccuracy:correctPairs/Math.max(1,pairs)}}
const runs:unknown[]=[];let combined:DecisionArtifact<typeof schema>|undefined;
const best:Record<string,{score:number;name:string}>={};const dynamicBest:Record<string,{score:number;name:string}>={};let bestCompatibility:DecisionArtifact<typeof schema>['compatibility'];
for(const [name,architecture,data,epochs,compatibility,augment] of [
 ['BIO full control','bio',bioTraining,12,undefined,false],['Pairwise bi-encoder augmented','bio',dynamicTraining,12,'bi',true],['Pairwise cross-encoder augmented','bio',dynamicTraining,12,'cross',true]
] as const){
 const model=await EasyML.create({base,schema,encoder});
 const started=performance.now();
 await model.train(data,{architecture,epochs,learningRate:.05,compatibility,compatibilityGroups:augment?extraCompatibility(data):undefined});
 const e=model.artifact?.fixed?.entities;
 if(e?.bio){let bestF1=-1,strength=.35;for(const s of [0,.15,.35,.7,1]){e.transitionStrength=s;const f=(await model.evaluate(validation)).metrics.entities.f1??0;if(f>bestF1){bestF1=f;strength=s}}e.transitionStrength=strength}
 const val=await model.evaluate(validation);
 const artifact=model.artifact!;
 if(!combined)combined=JSON.parse(model.export()) as DecisionArtifact<typeof schema>;
 for(const [key,metric] of Object.entries(val.metrics)){const quality=key==='entities'?metric.f1??0:metric.accuracy;if(!best[key]||quality>best[key].score){best[key]={score:quality,name};combined.fixed??={};combined.fixed[key]=artifact.fixed![key];}}
 const dval=await dynamicEval(model,dynamicValidation);if(artifact.compatibility){bestCompatibility??={mode:artifact.compatibility.mode,modes:{},heads:{}};for(const [kind,key] of [['choice','action'],['noul','mutation'],['score','severity'],['rank','routing']]){const head=artifact.compatibility.heads[kind];if(!head)continue;const quality=kind==='rank'?(dval.metrics[key].accuracy+dval.pairwiseAccuracy)/2:dval.metrics[key].accuracy;if(!dynamicBest[kind]||quality>dynamicBest[kind].score){dynamicBest[kind]={score:quality,name};bestCompatibility.heads[kind]=head;bestCompatibility.modes![kind]=artifact.compatibility.mode}}}const result={name,dynamic:{validation:dval,comparison:await dynamicEval(model,dynamicTest),second:await dynamicEval(model,dynamicFinal)},train:data.length,epochs,validation:val.metrics,trained:(await model.evaluate(test)).metrics,final:(await model.evaluate(finalTest)).metrics,hard:(await model.evaluate(challenge)).metrics,stress:(await model.evaluate(stress)).metrics,transitionStrength:e?.transitionStrength,artifactBytes:new TextEncoder().encode(model.export()).length,elapsedMs:performance.now()-started};
 runs.push(result);console.log(JSON.stringify(result));
}
if(!combined)throw Error('No trained models');combined.compatibility=bestCompatibility;
const model=await DecisionModel.load<typeof schema>(JSON.stringify(combined),'wasm',encoder);
const artifact=model.export(),restored=await DecisionModel.load<typeof schema>(artifact,'wasm',encoder);
const a=await model.predict({state:stress[0].state}),b=await restored.predict({state:stress[0].state});
if(JSON.stringify(a.answers)!==JSON.stringify(b.answers))throw Error('Artifact roundtrip mismatch');
const selected={name:'Validation-selected compatibility iteration',best,dynamicBest,dynamic:{validation:await dynamicEval(model,dynamicValidation),comparison:await dynamicEval(model,dynamicTest),second:await dynamicEval(model,dynamicFinal)},validation:(await model.evaluate(validation)).metrics,trained:(await model.evaluate(test)).metrics,final:(await model.evaluate(finalTest)).metrics,hard:(await model.evaluate(challenge)).metrics,stress:(await model.evaluate(stress)).metrics,artifactBytes:new TextEncoder().encode(artifact).length,roundtrip:true};
console.log(JSON.stringify(selected));await Bun.write('benchmark-report.json',JSON.stringify({iteration:'Round 4b · paraphrased compatibility training',base,encoder:models[base],runtime:'native CPU/q8 (Bun)',runs,selected,elapsedMs:performance.now()-start},null,2));
