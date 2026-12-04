import {define,choice,noul,score,rank,type Sample} from '../src/index';
import {schema,test,validation,finalTest,bioTraining} from './synthetic';
// No candidate keys from the training question are reused for choice or rank.
// Added ranking option is genuinely unseen, but its relative relevance is annotated.
export const dynamicSchema=define({
 action:choice('Which operation is being requested?',{lookup:'Look up existing work records',add:'Submit a fresh task',erase:'Discard existing work items',guide:'Provide instructions about a workflow'}),
 mutation:noul('Is the user asking to change stored records?'),
 severity:score('How much operational risk does this action involve?',['none','low','high']),
 routing:rank('Order these capabilities by relevance to the user request',{lookup:'Retrieve existing work records',modify:'Create or remove work records',guide:'Provide how-to guidance',weather:'Retrieve the weather forecast'})
});
export function dynamicData(data:Sample<typeof schema>[]):Sample<typeof dynamicSchema>[]{
 const action={search:'lookup',create:'add',delete:'erase',explain:'guide'} as const;
 const tool={read:'lookup',write:'modify',docs:'guide'} as const;
 return data.map(s=>({state:s.state,answers:{...(s.answers.intent?{action:action[s.answers.intent]}:{}),...(s.answers.changesState!==undefined?{mutation:s.answers.changesState}:{}),...(s.answers.risk?{severity:s.answers.risk}:{}),...(s.answers.tools?{routing:[...s.answers.tools.map(t=>tool[t]),'weather' as const]}:{})}}))
}
export const dynamicValidation=dynamicData(validation),dynamicTest=dynamicData(test),dynamicFinal=dynamicData(finalTest);
// Smaller balanced training subset for expensive joint encoding; include the same hard cases for both modes.
export const dynamicTraining=bioTraining.filter((_,i)=>i>=448||(Math.floor(i/4)+i%4)%4===0);

import type {CompatibilityGroup} from '../src/compatibility';
// Candidate descriptions intentionally differ from the held-out dynamic schema.
export function extraCompatibility(data:Sample<typeof schema>[]):CompatibilityGroup[]{
 const variants=[
 {q:['What does the speaker want done?','Will this alter information?','How dangerous is carrying out the request?','Prioritize the available capabilities'],actions:['Inspect saved tasks','Record a new assignment','Clear old entries','Teach the procedure'],tools:['Inspect task lists','Edit the task database','Explain the steps','Play a song'],distractor:'music'},
 {q:['Identify the requested task','Would execution update the underlying data?','Rate the potential impact','Sort the services by usefulness'],actions:['Browse recorded issues','Open another work request','Remove saved entries','Describe the process'],tools:['Read stored assignments','Update saved assignments','Give procedural advice','Convert currencies'],distractor:'currency'}
 ];
 const intents=['search','create','delete','explain'],tools=['read','write','docs'];
 const out:CompatibilityGroup[]=[];
 for(const sample of data){const state=String(sample.state),a=sample.answers;
 for(const v of variants){if(a.intent)out.push({kind:'choice',state,question:v.q[0],options:intents.map((label,i)=>({label,description:v.actions[i]})),order:[a.intent]});
 if(a.changesState!==undefined)out.push({kind:'noul',state,question:v.q[1],options:[{label:'true',description:'Yes, the statement is true'},{label:'false',description:'No, the statement is false'}],order:[String(a.changesState)]});
 if(a.risk)out.push({kind:'score',state,question:v.q[2],options:['none','low','high'].map((label,i)=>({label,description:label+' (level '+(i+1)+' of 3)'})),order:[a.risk]});
 if(a.tools)out.push({kind:'rank',state,question:v.q[3],options:[...tools,v.distractor].map((label,i)=>({label,description:v.tools[i]})),order:[...a.tools,v.distractor]});
 }}
 return out;
}
