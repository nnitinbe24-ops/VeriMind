# VeriMind

VeriMind checks the individual factual claims in an AI answer against a local collection of evidence. The browser displays the claim verdicts, source passages, five scoring signals, and an overall reliability score. This project implements the core workflow from the supplied VeriMind presentation.

## Run on your computer

Extract `VeriMind.zip` first. Open Terminal in the extracted folder or change to that folder.

```bash
cd ~/Downloads/VeriMind
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

On Windows PowerShell use `py -m venv .venv`, then use `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe app.py`. Python 3.10 through 3.13 is recommended. If the terminal reports that port 8000 is already in use, pass `--port 8001`.

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Leave the terminal open while using the app. Press Ctrl+C to stop it. Package installation normally needs internet access. The default app can run offline after installation and uses no API keys.

## Demo for your presentation

1. Select **The Nobel Prize**, then **Verify claims**.
2. Open the contradicted claim about gravitational waves. The retrieved 2019 prize announcement identifies work in physical cosmology and the discovery of an exoplanet around a Sun-like star.
3. Open **Scoring signals** to inspect the features. The count of supported claims and the reliability score are two separate measures displayed together.
4. Try **Moons of Mars** for the Unknown verdict. With no evidence about caves inside the moons, the app abstains.
5. Open **Model & evaluation** to show the train/calibration/test split, metrics, confusion matrix and stress cases. **Sources** shows the passage index by topic.

Paste an answer to verify text from another AI. Include its original question if the answer uses phrases such as “the prize.” Leave the answer blank to draft from the local evidence pack. For an LLM-generated answer instead, configure Ollama below. You can export the results as JSON, along with any suggested verdict corrections entered in the UI.

## What the ML code does

| Stage | Implementation |
| --- | --- |
| Answer generation | The default drafts using indexed passages. Optional Ollama mode sends the question and top-ranked passages to a local LLM. |
| Claim extraction | Sentence and bullet segmentation with a heuristic for splitting independent clauses. The question can resolve some short references. |
| Evidence retrieval | TF-IDF word and character cosine similarity with subject and relation boosts. Multiple snippets can be shown per claim. |
| Natural language inference | A trained multinomial logistic regression on seven pair features, including directional lexical overlap, subject/relation alignment, positive and contradictory evidence cues, and negation. The offline model uses curated aliases and conservative abstention. An optional DeBERTa cross-encoder can replace the pair classifier. |
| Reliability | A second logistic regression combines evidence similarity, estimated contradiction probability, project-assigned source quality, estimated support confidence, and retrieval consistency. Agreement between distinct organizations applies a small bounded score adjustment. One source is represented by a neutral consistency value. The answer score is the mean across claims. |
| Citation and feedback | Links in an answer are compared with indexed URLs. This checks index membership. The analysis export includes user-suggested verdicts for later review. |

The bundled evidence is limited to Nobel Prizes, planetary science, and space missions. Source excerpts are short paraphrases. The local classifier targets these domains and may misread complex clauses, unusual paraphrases, or details absent from the index. The score is a project-specific estimate. Contradicted means the available evidence conflicts with the claim. Unknown means the available evidence does not resolve it.

## Retrain and evaluate

```bash
python train.py
```

This writes `artifacts/model.json` and `artifacts/metrics.json`. The trained coefficients are included in the ZIP. Evidence passages for all topics are indexed for retrieval, while labeled examples are separated by topic group for pair training, score fitting and a local test. The labels, passage metadata and curated reference values are in `data/corpus.json`. `data/challenge.json` contains separate stress cases used only for reporting. The included accuracy and calibration statistics describe these small, hand-written datasets. They do not establish performance on public benchmarks or arbitrary model answers. The interface always labels these results as the local model's evaluation, including when DeBERTa is enabled for inference.

The report includes accuracy, per-class precision/recall/F1, macro F1, contradiction recall, evidence hit@3, Brier score and expected calibration error. The always-accept baseline treats all claims as supported. The retrieval-only baseline assigns Supported to a top lexical similarity of at least 0.40, and Unknown otherwise.

### Optional DeBERTa and Ollama

For pretrained NLI inference, install the additional dependencies and start the app with the DeBERTa flag. The first run downloads the checkpoint. The reliability model remains fitted on the local baseline features, so score calibration in transformer mode is unverified.

```bash
python -m pip install -r requirements-transformer.txt
python app.py --nli deberta
```

For local LLM generation, install and run [Ollama](https://ollama.com/), then download an Ollama model. Example using an open-weight model:

```bash
ollama pull qwen2.5:1.5b
python app.py --ollama-model qwen2.5:1.5b
```

The flags can be combined. The default offline workflow and the dataset can be used without these optional downloads.

### Optional FEVER evaluation

The comparison script accepts the official FEVER labeled JSONL claims and extracted preprocessed Wikipedia `wiki-pages`. It pools the source pages for the selected claims into a small candidate corpus, so the resulting metrics are a restricted-corpus experiment and cannot be compared directly with leaderboard results. The offline classifier was trained on the bundled domain data. Use DeBERTa for general-purpose inference here.

```bash
python benchmark.py --claims /path/to/shared_task_dev.jsonl --wiki-pages /path/to/wiki-pages --limit 30 --nli deberta
```

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Local HTTP server and JSON API |
| `verimind.py` | Claim extraction, retrieval, NLI, scoring and optional answer generation |
| `train.py` | Rebuild models and calculate local evaluation metrics |
| `benchmark.py` | Optional FEVER evaluation from downloaded datasets |
| `data/` | Curated passages, labels, demo answers and stress cases |
| `artifacts/` | Trained model parameters and measured evaluation results |
| `static/` | Responsive lavender, white and cream frontend |

## References

- [2019 Physics prize press release, Royal Swedish Academy of Sciences](https://www.nobelprize.org/uploads/2019/10/press-physics2019.pdf)
- [NASA Science planet overview](https://science.nasa.gov/solar-system/planets/)
- [NASA Apollo 11 mission](https://www.nasa.gov/mission/apollo-11/)
- [DeBERTa NLI checkpoint and label order](https://huggingface.co/cross-encoder/nli-deberta-v3-small)
- [Ollama chat API](https://docs.ollama.com/api/chat)
- [Official FEVER dataset](https://fever.ai/dataset/fever.html)
