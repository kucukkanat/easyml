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
