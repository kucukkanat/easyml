# easy-ml

Schema-first, local decision intelligence for TypeScript. Train lightweight compatibility and entity heads over frozen transformer encoders, entirely in the browser.

[Decision Studio](https://kucukkanat.github.io/easyml/) · [Documentation](https://kucukkanat.github.io/easyml/docs/)

```ts
import { EasyML, define, choice, noul, extract } from './src/index';
const schema = define({
  intent: choice('What action?', { find: 'Retrieve records', delete: 'Remove records' }),
  destructive: noul('Is the requested action destructive?'),
  entities: extract({ person: 'A human name' })
});
const model = await EasyML.create({base:'bert-mini',schema,device:'auto'});
await model.train([
  {state:'Find Alice',answers:{intent:'find',destructive:false,entities:{person:['Alice']}}},
  {state:'Delete records',answers:{intent:'delete',destructive:true,entities:{}}}
]);
console.log(await model.predict({state:'Find Sarah'}));
const restored = await EasyML.loadDecision<typeof schema>(model.export(),'auto');
```

Also supports ordered score and rank primitives, partial labels, structured state, evaluation and validation splits. Train with exact entity strings, or optional explicit spans for ambiguous mentions. Export version 2 artifacts; base weights download separately. Five encoder presets remain available. Untrained similarity is an explicitly experimental fallback, not calibrated confidence.

## Development

```sh
bun install
bun run dev
bun run check
bun test
bun run build
```

Package not yet published. Legacy constructor/train/parse and v1 artifact loader are retained. Decision models use EasyML.create and EasyML.loadDecision or DecisionModel.load. Full encoder fine-tuning, pinned checkpoint revisions, worker isolation and calibrated uncertainty are not implemented. Checkpoint and browser compatibility need end-to-end testing. GitHub Pages deploys via Actions; select GitHub Actions under Settings → Pages.
