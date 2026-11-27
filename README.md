# StoryGenerator

A text generation project using a language model trained on story data.

This README covers setting up the Python environment, downloading and preparing the dataset, verifying the processed data, and running a smoke test or full training run.

## 1. Setup

### Create a virtual environment

```powershell
python -m venv .venv
```

### Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

## 2. Download the Dataset

Download the required raw story data:

```powershell
python script\download_data.py
```

Wait for the download to complete before proceeding.

## 3. Prepare the Dataset

### Smoke test

First, run a small preparation job to verify that the dataset preparation pipeline works correctly:

```powershell
python -m src.data.prepare --max-stories 50000
```

This processes up to 50,000 stories and should take a few minutes.

Check that the preparation completes successfully before proceeding.

### Verify the processed data

Run the dataset module to inspect a decoded batch:

```powershell
python -m src.data.dataset
```

Verify that the output contains correctly decoded story text and that the batch is loaded without errors.

### Full dataset preparation

Once the smoke test and batch verification are successful, prepare the full dataset:

```powershell
python -m src.data.prepare --force
```

The `--force` option is used to perform a full preparation run.

Wait for the process to finish before starting training.

## 4. Training

### Smoke test

Run a short training job to verify that the model, dataset, and training pipeline work together:

```powershell
python -m src.training.train --tokens 2e7 --eval-every 100 --save-every 200
```

This runs training for approximately 20 million tokens, evaluates every 100 training steps, and saves checkpoints every 200 steps.

Use this run to check for errors before starting a longer training session.

### Full training

After the smoke test completes successfully, start training for three epochs:

```powershell
python -m src.training.train --epochs 3
```

Training will proceed through the prepared dataset for the specified number of epochs.

## 5. Complete Workflow

Run the following commands in order:

```powershell
# 1. Create and activate the environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Download the dataset
python script\download_data.py --sets fineweb_edu --max-docs 0
python script\download_data.py --sets all

# 4. Prepare a small dataset for testing
python -m src.data.prepare --max-stories 50000

# 5. Verify a decoded batch
python -m src.data.dataset

# 6. Prepare the full dataset
python -m src.data.prepare --force

# 7. Run a training smoke test
python -m src.training.train --tokens 2e7 --eval-every 100 --save-every 200

# 8. Start full training
python -m src.training.train --epochs 3
```

## Notes

- Run the smoke test before preparing the full dataset or starting a long training run.
- Make sure the dataset preparation process finishes successfully before training.
- The smoke test is intended to verify the pipeline, not to produce a final trained model.
- Training duration depends on the available hardware, dataset size, and model configuration.
- The commands above assume that the project is being run from its root directory.
