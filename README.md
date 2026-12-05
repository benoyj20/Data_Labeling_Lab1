# Data Labeling Lab 1: Snorkel Spam Tutorial (with my extension)

This is my submission for the MLOps Data Labeling Lab, **Notebook 1 (`01_spam_tutorial.ipynb`)**.

The lab uses [Snorkel](https://www.snorkel.org/) to build a training set for classifying YouTube comments as **SPAM** or **HAM** (not spam) *without hand-labeling the training data*. Instead of labeling comments by hand, you write **labeling functions (LFs)**: small noisy rules like "if the comment contains `http`, it's probably spam". Snorkel's **LabelModel** then learns how much to trust each LF and combines their votes into probabilistic labels. Finally, a normal classifier is trained on those labels.

Sections 1–5 of the notebook are the original tutorial. **Section 6 is my work.** I changed the labeling functions and the way the LabelModel's output is used, which is the core concept of the lab. All the details are in [What I changed](#what-i-changed) below.

**Headline result (test set, 250 comments):**

| | Original tutorial | My version |
|---|---|---|
| LabelModel accuracy | 86.4% | **94.4%** |
| Final classifier accuracy | 93.2% | **95.2%** |

---

## Table of contents
1. [What's in this repo](#whats-in-this-repo)
2. [What you need to install](#what-you-need-to-install)
3. [Setup (step by step)](#setup-step-by-step)
4. [Running the notebook](#running-the-notebook)
5. [What a successful run looks like](#what-a-successful-run-looks-like)
6. [What I changed](#what-i-changed)
7. [Troubleshooting](#troubleshooting)
8. [Credits](#credits)

---

## What's in this repo

```
Data_Labeling_Lab1/
├── 01_spam_tutorial.ipynb   # the notebook (original tutorial + my Section 6), saved with outputs
├── utils.py                 # helper from the course repo: load_spam_dataset() etc. (unchanged)
├── requirements.txt         # Python packages, pinned to the versions I tested with
├── data/                    # YouTube Spam Collection dataset (5 CSVs, one per video)
│   ├── Youtube01-Psy.csv
│   ├── Youtube02-KatyPerry.csv
│   ├── Youtube03-LMFAO.csv
│   ├── Youtube04-Eminem.csv
│   └── Youtube05-Shakira.csv
├── .gitignore
└── README.md
```

The dataset is already in `data/`, so nothing needs to be downloaded except the Python packages and two small NLP model files (see setup).

**How the data is split** (this is done by `load_spam_dataset()` in `utils.py`):
- **train**: 1,586 comments from videos 1–4. Labels are **hidden** (set to -1), because the whole point is to label these with Snorkel.
- **dev**: 100 comments sampled from train, *with* labels. I use these only to check how accurate each LF is.
- **valid**: 120 labeled comments from video 5. Used to compare LF sets and pick settings.
- **test**: 250 labeled comments from video 5. Only used for the final numbers.

---

## What you need to install

I did this on **Windows 11**. The steps for macOS/Linux are also listed below; they should work the same, but I only tested on Windows.

| Tool | Version | Why |
|---|---|---|
| **Python** | **3.11** (I used 3.11.8) | **This one matters.** TensorFlow and Snorkel don't reliably install on the newest Python versions. Python 3.11 works with every pinned package. |
| **Git** | any recent version | to clone the repo |
| A web browser | any | JupyterLab opens in the browser |
| VS Code | optional | I used it as my editor and terminal, but any terminal works |

You'll also need about **3 GB of free disk space**, because TensorFlow and PyTorch are big, and an internet connection for the install.

### Installing Python 3.11
- **Windows:** download the "Windows installer (64-bit)" for Python 3.11.x from https://www.python.org/downloads/windows/ . In the installer, **tick "Add python.exe to PATH"**. The installer also installs the `py` launcher, which I use below to pick 3.11 specifically.
  Check it worked by running `py -3.11 --version` in a new terminal. It should print `Python 3.11.x`.
- **macOS:** `brew install python@3.11`, or use the installer from python.org. Check with `python3.11 --version`.
- **Linux (Ubuntu/Debian):** `sudo apt install python3.11 python3.11-venv`. Check with `python3.11 --version`.

### Installing Git
- Download from https://git-scm.com/downloads, or use `brew install git` / `sudo apt install git`.
- Check with `git --version`.

---

## Setup (step by step)

Run these in a terminal. On Windows I used **PowerShell** (the VS Code terminal uses PowerShell by default).

### 1. Clone the repo
```bash
git clone https://github.com/benoyj20/Data_Labeling_Lab1.git
cd Data_Labeling_Lab1
```

### 2. Create a virtual environment with Python 3.11
Windows (PowerShell):
```powershell
py -3.11 -m venv data_labeling_env
```
macOS / Linux:
```bash
python3.11 -m venv data_labeling_env
```

### 3. Activate it
Windows (PowerShell):
```powershell
.\data_labeling_env\Scripts\Activate.ps1
```
Windows (cmd):
```cmd
data_labeling_env\Scripts\activate.bat
```
macOS / Linux:
```bash
source data_labeling_env/bin/activate
```
Once it's active, your prompt should start with `(data_labeling_env)`. Run `python --version` and make sure it says **3.11**.

> If PowerShell says "running scripts is disabled on this system", see [Troubleshooting](#troubleshooting).

### 4. Install the Python packages
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
This takes a while (around 5–10 minutes for me), because TensorFlow and PyTorch are large downloads.

### 5. Download the spaCy English model and the TextBlob data
The notebook uses spaCy (for the `has_person_nlp` LF) and TextBlob (for the sentiment LFs). Both need extra data files:
```bash
python -m spacy download en_core_web_sm
python -m textblob.download_corpora lite
```
You should see `✔ Download and installation successful` for spaCy and `Finished.` for TextBlob.

### 6. Register the environment as a Jupyter kernel
This lets JupyterLab run the notebook with the packages you just installed:
```bash
python -m ipykernel install --user --name=data_labeling_env
```
Expected output: `Installed kernelspec data_labeling_env in ...`

---

## Running the notebook

### Option A: JupyterLab (the normal way)
1. With the environment still activated, run:
   ```bash
   jupyter-lab
   ```
   A browser tab should open. If it doesn't, copy the `http://localhost:8888/lab?token=...` link from the terminal into your browser.
2. Open `01_spam_tutorial.ipynb` from the file panel on the left.
3. Go to **Kernel → Change Kernel…** and pick **data_labeling_env**.
4. Go to **Run → Run All Cells**.
5. Scroll to the bottom. Section 6 is my extension.

The whole notebook takes about **1–3 minutes** to run. The slowest step is applying the spaCy-based LF in Section 4.

> Tip from the lab instructions: right-click links inside the notebook and choose "open in new tab", otherwise they replace the notebook in your browser tab.

### Option B: Run it from the terminal without opening Jupyter
This executes every cell and saves the results to a new file, so you can check it ran without clicking anything:
```bash
jupyter nbconvert --to notebook --execute --output executed.ipynb --ExecutePreprocessor.kernel_name=data_labeling_env 01_spam_tutorial.ipynb
```
If it finishes with `[NbConvertApp] Writing ... bytes to executed.ipynb` and no `CellExecutionError`, every cell ran successfully. You can open `executed.ipynb` to see the outputs.

---

## What a successful run looks like

- No cell shows a red error. TensorFlow may print some `oneDNN` / logging messages when it is first imported, and those are normal.
- **Sections 1–5 (original tutorial):** near the end of Section 4 you should see
  ```
  Majority Vote Accuracy:   83.6%
  Label Model Accuracy:     86.4%
  ```
  and at the end of Section 5:
  ```
  Test Accuracy: 93.2%
  ```
  (The original lab handout shows 84.4% / 87.6% / 93.6%. The small difference comes from newer library versions.)
- **Section 6 (my extension):**
  - **6.2** shows a table of the original LFs with an `Emp. Acc.` column. `has_person_nlp` should be about **0.47**.
  - **6.3** shows the new LFs on dev. Most of them should be **1.00** accurate; `long_comment` should be 0.75.
  - **6.4** shows two side-by-side histograms of how many LFs voted on each comment.
  - **6.5** should show:

    | LF set | train coverage | MajorityVote valid acc | LabelModel valid acc |
    |---|---|---|---|
    | original (10 LFs) | 0.887 | 0.833 | 0.825 |
    | improved (16 LFs) | 0.933 | 0.900 | 0.908 |

  - **6.6** shows a grid of validation accuracies for soft/hard labels and different `C` values.
  - **6.7** shows the final table, and the very last cell prints:
    ```
    LabelModel test accuracy : 86.4% -> 94.4%
    End-model test accuracy  : 93.2% -> 95.2%  (soft labels, C=1, improved (16 LFs))
    ```

Everything is seeded (`seed=123` for the LabelModel and fixed seeds in `utils.py`), so with the pinned versions you should get the same numbers. On a different OS or with other package versions, they might be off by a few tenths of a percent.

---

## What I changed

All my changes are in **Section 6** of `01_spam_tutorial.ipynb`. In Sections 1–5 I only made two housekeeping edits, so you can still compare against the original tutorial directly:
- I commented out the `!pip install spacy` cell. spaCy is already in `requirements.txt`, and `!pip` uses whatever pip is on your PATH, which on my machine was my *global* Python, not the virtual environment.
- I added a warnings filter to the first setup cell, to hide a harmless scipy `FutureWarning` that Snorkel's `LFAnalysis` prints on newer scipy versions. `utils.py` and the data are unchanged from the course repo. Apart from Section 6, the only other files I changed were `requirements.txt` (pinned versions, plus `scipy` and `jupyterlab`) and this README.

### The problem I wanted to fix
In the original tutorial:
1. The LFs were written by looking at a few training examples, and there was **no way to know how accurate each LF actually was**. The `lf_summary()` table had no accuracy column because the training set has no labels.
2. After the LabelModel produced *probabilities*, the tutorial converted them to hard 0/1 labels with `probs_to_preds` before training the classifier. That throws away the confidence information, so a comment the LabelModel was 51% sure about counted the same as one it was 99.9% sure about.

### 6.1: A proper dev / valid / test protocol
I load the data with `load_spam_dataset(split_dev_valid=True)`, which gives two extra labeled splits:
- **dev** (100 comments) is used *only* for measuring LF accuracy and getting ideas for new LFs.
- **valid** (120 comments) is used for comparing LF sets and choosing hyperparameters.
- **test** (250 comments) is only looked at once, at the end.

This matters because if I tuned LFs while looking at test, the final number would be too optimistic.

### 6.2: Auditing the original LFs
With dev labels, `LFAnalysis(...).lf_summary(Y=Y_dev)` shows each LF's accuracy. What I found:

| LF | Dev accuracy | Problem |
|---|---|---|
| `has_person_nlp` | **47%** | Worse than a coin flip. Spammers name people too ("CHECK OUT Eminem - Rap God LYRIC VIDEO"), and spaCy sometimes tags URLs or "plz" as a PERSON. |
| `textblob_subjectivity` | 59% | Noisy, but covers 41% of comments |
| `short_comment` | 68% | Noisy |
| `keyword_song` | 69% | Noisy |
| `keyword_my` | 86% | Fires on *any* "my", e.g. "girl of my dreams", "In my head..." |
| all other SPAM LFs | 100% | fine |

So the SPAM side was already strong. The **HAM side was weak**: there were only a few HAM LFs, and they were noisy.

### 6.3: Eight new labeling functions

| New LF | Label | What it looks for | Dev accuracy |
|---|---|---|---|
| `regex_self_promo` | SPAM | "my/our (new) channel / video / song / page / cover..." (a precise version of `keyword_my`) | 100% |
| `regex_sub_back` | SPAM | "sub4sub", "subscribe back", "subscribers" | 100% |
| `keyword_money` | SPAM | free, win, money, earn, cash, gift card, paypal, giveaway, `$100`... | 100% |
| `regex_follow_social` | SPAM | facebook, twitter, instagram, "follow me", "add me" | 100% |
| `long_comment` | SPAM | more than 40 words (copy-pasted promo text) | 75% |
| `regex_view_count` | HAM | talks about views / "billion" / years, with no link and no "my"/"channel" | 100% |
| `regex_about_performer` | HAM | talks about the artist or the music (she, her, Katy, Eminem, lyrics, beat, dancing...) | 100% |
| `regex_reaction` | HAM | personal reactions: "I love this", "so funny", "lol", "still watching" | 100% |

The HAM LFs share a guard pattern (`PROMO_PATTERN`). If the comment contains any promo cue (my, channel, subscribe, check, http, .com...), they **abstain**. That's what keeps them precise.

To find ideas for the HAM LFs, I printed the training comments that *no* LF labeled. Most of them were fans talking about the singer or the video ("katy perry does remind me of a tiger", "SERIOUSLY HOW DID THEY COME UP WITH THAT BEAT"), so I wrote LFs for exactly that.

**An idea that didn't work:** an LF that labeled comments with 3+ exclamation marks as SPAM. It was only 45% accurate on dev, because excited fans use "!!!" too, so I left it out.

### 6.4: The improved LF set (16 LFs)
- **Replaced** `keyword_my` → `regex_self_promo`. Interestingly, keeping *both* made the LabelModel **worse** on valid (82.5% → 75%). The LabelModel assumes LFs are conditionally independent, so two near-duplicate LFs get double-counted.
- **Dropped** `has_person_nlp`, since it's below 50% accurate.
- **Kept** `textblob_subjectivity` even though it's noisy. I tried dropping it, but train coverage fell from 93% to 89% and the LabelModel's validation accuracy went down. The LabelModel learns to down-weight it on its own.
- **Added** the other 7 new LFs.

Result: train coverage went from **88.7% → 93.3%**, and LabelModel validation accuracy went from **82.5% → 90.8%**.

### 6.6: Training the classifier on soft labels (noise-aware training)
Scikit-learn's `LogisticRegression` only accepts hard labels, but it does accept `sample_weight`. So for each training comment I add **two rows**: one labeled HAM with weight P(HAM), and one labeled SPAM with weight P(SPAM). The weighted log-loss then works out to exactly the cross-entropy against the LabelModel's probabilities, i.e. the "noise-aware loss" from the Snorkel papers. This is in `train_end_model(..., soft=True)`.

I also tuned the regularization `C` on **valid**. The tutorial used `C=1000`, which is almost no regularization, on 1- to 5-gram features. I decided the tie-break rule *before* looking at test: prefer soft labels, then the smaller C.

### 6.7: Final results (test set, run once)

| Pipeline | LF set | Labels | C | LabelModel test | Classifier valid | Classifier test |
|---|---|---|---|---|---|---|
| Tutorial as-is (baseline) | original 10 | hard | 1000 | 86.4% | 85.0% | 93.2% |
| Original LFs, best on valid | original 10 | soft | 100 | 86.4% | 87.5% | 90.8% |
| **Improved LFs, best on valid (final)** | **improved 16** | **soft** | **1** | **94.4%** | **88.3%** | **95.2%** |
| Improved LFs, tutorial classifier | improved 16 | hard | 1000 | 94.4% | 86.7% | 89.6% |

### What I learned
- **Measuring LFs is worth the small labeling effort.** 100 labeled dev comments were enough to show that one of the tutorial's LFs was worse than random.
- **Correlated LFs hurt the LabelModel.** Replacing an LF worked better than adding a near-copy of it.
- **Precision vs. coverage is a real tradeoff.** Dropping noisy LFs improved the LabelModel but left more comments unlabeled, which hurt the final classifier. Writing *precise* LFs for the comments nobody was labeling fixed that.
- **Better LFs alone didn't improve the final classifier.** With hard labels and `C=1000` it actually went down (89.6%). The gain only showed up when I also used the soft labels and a regularized classifier. With the original LFs, soft labels didn't help on test. So I can't claim soft labels are always better, only that the combination worked here.
- **Caveat:** valid (120) and test (250) are small, and both come from a single video (Shakira). One test comment is worth 0.4 percentage points, so a 2-point difference is only about 5 comments. I'd want more labeled data before trusting small differences.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| PowerShell: `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try activating again. Or use cmd and `activate.bat`. |
| `py` is not recognized | Python wasn't installed with the launcher. Reinstall Python 3.11 from python.org, or use the full path to `python.exe`. |
| `pip install` fails on `tensorflow` / "No matching distribution" | You're probably not on Python 3.11. Check `python --version` inside the activated environment, then delete `data_labeling_env/` and redo step 2 with 3.11. |
| `error: Microsoft Visual C++ 14.0 or greater is required` | Install "Microsoft C++ Build Tools" from https://visualstudio.microsoft.com/visual-cpp-build-tools/ (choose "Desktop development with C++"), then run pip again. I didn't need this with Python 3.11, but the lab handout mentions it. |
| `OSError: [E050] Can't find model 'en_core_web_sm'` | Run step 5 (`python -m spacy download en_core_web_sm`) **inside the activated environment**, then restart the kernel in Jupyter (**Kernel → Restart Kernel**). |
| `MissingCorpusError` from TextBlob | Run `python -m textblob.download_corpora lite` inside the environment. |
| `data_labeling_env` doesn't show up in the kernel list | Re-run step 6 with the environment activated, then refresh the JupyterLab page. |
| `FileNotFoundError` / empty dataset | Start `jupyter-lab` from inside the repo folder. `load_spam_dataset()` reads `data/Youtube*.csv` relative to the notebook's folder. |
| Lots of TensorFlow log text when the notebook starts | That's normal. `utils.py` imports TensorFlow, and it prints startup info. |

---

## Credits
- Original notebook and `utils.py`: the Snorkel team's [spam tutorial](https://github.com/snorkel-team/snorkel-tutorials), as adapted in the course repo [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/Data_Labeling_Labs).
- Dataset: *TubeSpam: Comment Spam Filtering on YouTube*, ICMLA'15 (T.C. Alberto, J.V. Lochter, T.A. Almeida), via the UCI YouTube Spam Collection.
- Section 6 and this README are my own work.
