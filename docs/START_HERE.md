# Start here: BioInsight AI

## What is it?

BioInsight AI is a local research app for exploring how a model performs on different groups of samples and checking whether an AI explanation is supported. A model can look promising in the study that developed it and perform worse in another study. If an AI then explains why performance changed, its explanation needs checking too.

You do not need a coding background to follow the guided example. The app uses public or simulated data only and does not diagnose anyone.

## Run the full app

Extract the release to a **new folder** and open a terminal in the folder containing `app.py`. The tested Python version is 3.12.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-agent.txt -r requirements-mlops.txt
python -m streamlit run app.py
~~~

Open the Local URL shown in the terminal. Stop it with Ctrl+C. If pip cannot find `requirements-mlops.txt`, check that your terminal is in the new release folder, not an older copy.

### If you already have v1.0

Keep the old folder as a backup. With both copies stopped, you can **copy** the old project’s `data/` folder into a freshly extracted new project before first launch. It contains your saved abstracts, datasets and experiment database. Do not merge or overwrite an existing new `data/` without making a backup. Use the new virtual environment; leave the old one where it is. Ollama models installed on your computer are separate and do not need to be downloaded again.

## First walkthrough

1. On **Start here**, click **Start the guided example**.
2. Compare the two ROC-AUC scores. The model is the same; the simulated external group has different measurements. Open the chart and full table when you want more detail.
3. Press **Next step**. Read the source and decide whether the AI claim follows from it.
4. Press **Next step** again. You can move straight to evidence chat. Choose a sample question before setting up real research.

## When you want more

- **Read published evidence:** Open **Saved research**, click **Fetch and save public abstracts**, then **Ask about saved research**. Keep keyword search and evidence-only mode initially. An abstract is not the complete paper.
- **Test local AI:** Open **Test the AI**, run **Answer-key replay**, then try **Live Qwen3** after installing the local model. Read the individual cases before saving your run. Replay checks the scoring software, not the model.
- **Use meaning-based search:** In **Saved research**, select **Meaning-based search** and build the index. Then choose the same mode under **Search and AI options** in the evidence chat. Keyword search doesn’t need an index.
- **Work with real study data:** Open **Advanced tools**. Find a public study, inspect and save its expression matrix, then move to modelling or cross-study transfer as appropriate.

### Optional local models

With Ollama running, use a second terminal:

~~~sh
ollama list
ollama pull qwen3:4b
ollama pull nomic-embed-text:v1.5
~~~

Install only what is missing. **Qwen3** writes or critiques answers. **Nomic** powers meaning-based search. The guided example, source-only chat with keyword search and answer-key replay need neither model. Fetching new abstracts needs internet; reading or searching saved ones can be offline.

**When the app says a citation exists, it does not mean the claim has been proved.** Inspect the excerpt and how the model used it. The optional second AI critique reviews cited claims, not uncited limitations or all possible evidence.
