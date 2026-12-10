import Link from '@docusaurus/Link';
import Heading from '@theme/Heading';
import Layout from '@theme/Layout';

import styles from './index.module.css';

const workspaceImage: string = require('../../../../recipes/ui/images/workspace.jpg').default;

const workflows = [
  {
    title: 'Run a model',
    description: 'Generate from a supported Hugging Face checkpoint or serve an OpenAI-compatible chat API.',
    to: '/docs/quickstart#generate-with-a-supported-hugging-face-model',
  },
  {
    title: 'Train or fine-tune',
    description: 'Train a small translation model on CPU or fine-tune Qwen with LoRA on one GPU.',
    to: '/docs/quickstart#train-a-small-translation-model',
  },
  {
    title: 'Score translations',
    description: 'Estimate translation quality with native COMET, including XCOMET-XXL and COMET-KIWI.',
    to: '/docs/quickstart#score-translations',
  },
];

export default function Home() {
  return (
    <Layout
      title="Open language modeling toolkit"
      description="Run, train, evaluate, and serve language models with Eole. Use the browser workspace or build on the PyTorch toolkit.">
      <main className={styles.home}>
        <section className={styles.hero} aria-labelledby="hero-title">
          <div className={styles.wrap + ' ' + styles.heroGrid}>
            <div className={styles.intro}>
              <p className={styles.eyebrow}>Open-source PyTorch toolkit</p>
              <Heading as="h1" id="hero-title">Run and build with Eole</Heading>
              <p className={styles.lead}>
                Chat with your models, translate documents, and extract text in the browser.
                Use the same toolkit to train, evaluate, and serve models from Python or the CLI.
              </p>
              <div className={styles.actions}>
                <Link className={styles.primary} to="/docs/workspace">Set up the workspace</Link>
                <Link className={styles.secondary} to="/docs/quickstart">Read the quickstart</Link>
              </div>
            </div>
            <figure className={styles.preview}>
              <img src={workspaceImage} alt="Eole workspace showing model chat and navigation for translation, OCR, document search, and benchmarks" width="1280" height="720" />
              <figcaption>
                Eole Workspace · <Link to="/docs/workspace#on-your-own-gpu">Run locally</Link>
                {' · '}<Link to="/docs/workspace#on-runpod">Deploy on RunPod</Link>
              </figcaption>
            </figure>
          </div>
        </section>

        <section className={styles.wrap + ' ' + styles.workflows} aria-labelledby="workflows-title">
          <Heading as="h2" id="workflows-title">Choose your workflow</Heading>
          <div className={styles.cards}>
            {workflows.map(({title, description, to}) => (
              <Link className={styles.card} key={title} to={to}>
                <Heading as="h3">{title} <span aria-hidden="true">↗</span></Heading>
                <p>{description}</p>
              </Link>
            ))}
          </div>
        </section>

        <section className={styles.wrap + ' ' + styles.community} aria-labelledby="contribute-title">
          <div>
            <Heading as="h2" id="contribute-title">Make your first contribution</Heading>
            <p>Improve a recipe, report a model compatibility issue, or work on the toolkit. Start with the architecture map and run the same checks as CI.</p>
          </div>
          <div className={styles.actions}>
            <Link className={styles.primary} to="/docs/contributing">Contributor guide</Link>
            <Link className={styles.secondary} href="https://github.com/eole-nlp/eole/discussions">Join the discussion</Link>
          </div>
        </section>
      </main>
    </Layout>
  );
}
