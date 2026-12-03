# easy-ml

Experimental TypeScript-first browser ML framework, starting with intent and entity recognition. Real softmax heads trained via SGD over frozen transformer features. No training data upload. Encoder weights are downloaded from Hugging Face.

## Documentation

[Developer documentation](https://kucukkanat.github.io/easyml/docs/) · [Interactive playground](https://kucukkanat.github.io/easyml/)

## Run

```sh
bun install
bun run dev
bun test
bun run check
bun run build
```

```ts
import {EasyML,createEncoder} from './src/index';
const ml = new EasyML(await createEncoder('bert-mini'), 'bert-mini');
await ml.train([{text:'Find Alice',intent:'search',entities:[{type:'person',start:5,end:10}]},{text:'Stop',intent:'stop',entities:[]}]);
console.log(await ml.parse('Find Alice'));
const artifact = ml.export();
const restored = await EasyML.load(artifact);
```

Dynamic schema APIs: `classify(text, {search:'Find existing information'})` and `extract(text,{person:'A person name'})`. These are **experimental cosine-similarity baselines**, not trained zero-shot span matchers. Scores are not calibrated probabilities. Fixed schema uses supervised BIO word tagging. Offsets are UTF-16, spans should align with whitespace-delimited tokens, no overlapping entities; inputs are truncated at 256 subwords. The SDK supports an injected encoder for tests and future adapters.

Five model presets are included; checkpoint availability and browser compatibility must be verified before release. WASM uses q8, WebGPU uses fp32. Artifacts include trained head weights and model identifier, not base weights; they require the same encoder. Synthetic datasets are intentionally small demos, not benchmarks. Full encoder fine-tuning, evaluation splits, worker isolation, IndexedDB artifact persistence, CSV ingestion and a production-ready dynamic matcher remain future work.

## GitHub Pages

Select GitHub Actions under Settings → Pages. The workflow typechecks, tests, builds and deploys. Intended URL: https://kucukkanat.github.io/easyml/. No deployment has been verified.
