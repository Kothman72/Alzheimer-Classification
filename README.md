# Alzheimer MRI Classification — Educational Project

This project demonstrates a simple image-classification workflow: a convolutional
neural network (CNN) is trained in a Kaggle notebook, then used by a Streamlit app
to display the model's output for an uploaded MRI image.

> **Educational use only.** This project is not a medical device and does not
> diagnose Alzheimer's disease. Its predictions may be wrong, are not validated for
> clinical use, and must not be used to make healthcare decisions. Consult a
> qualified healthcare professional. Do not upload identifiable patient data.

## What the project teaches

- How images are grouped and labelled for a supervised-learning task.
- Why training and inference must use consistent image size, color channels, and
  pixel scaling.
- How a CNN learns visual patterns from images and returns scores for known classes.
- How a trained model can be loaded into a small interactive Streamlit app.
- How to keep API credentials in environment variables or deployment secrets
  instead of source code.

## Project flow

1. **Prepare the data:** Attach the Alzheimer MRI dataset to the Kaggle notebook.
   The images are organized into `MildDemented`, `ModerateDemented`,
   `NonDemented`, and `VeryMildDemented` class folders.
2. **Prepare and train:** The notebook resizes images to 128 × 128 RGB, scales
   pixel values to 0–1, trains the CNN, and monitors validation performance.
   Its best checkpoint is saved as `model/best_model.keras` (under
   `/kaggle/working/model/` on Kaggle).
3. **Deploy the app:** Push the source code to GitHub and create a Streamlit
   Community Cloud app using `app.py` as the entry point. Do not add the trained
   model, dataset, `.env`, or API credentials to Git.
4. **Provide Kaggle access:** Add `KAGGLE_API_TOKEN` to the app's Streamlit Cloud
   Secrets. The token lets the app retrieve the output of the configured Kaggle
   notebook; the app does not need the token embedded in source code.
5. **Fetch and classify:** Select **Fetch model from Kaggle** in the app. It
   downloads `best_model.keras` into `model/`. Upload a PNG or JPEG MRI image;
   the app applies the same image preparation and displays the model's scores
   for the four classes.

The displayed scores are model outputs, not calibrated clinical probabilities.
The predicted class is only the model's best-scoring label; it is not a diagnosis.

## Project files

| File or folder | Purpose |
| --- | --- |
| `Alzheimer classification.ipynb` | Kaggle notebook for data preparation, training, and evaluation |
| `app.py` | Streamlit user interface and model inference |
| `requirements.txt` | Python libraries needed by the notebook and app |
| `.env` | Local Kaggle API token; keep this private and untracked |
| `model/` | Saved or downloaded model output; trained artifacts are ignored by Git |

## Run locally

Use Python 3.10–3.13. In PowerShell, from the project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Add your Kaggle API token to `.env`:

```text
KAGGLE_API_TOKEN=your-token
```

Never paste the token into the notebook, source code, or a public repository.
Then run the app:

```powershell
python -m streamlit run app.py
```

Select **Fetch model from Kaggle** in the sidebar. The Kaggle notebook must have
been run successfully, and the account associated with the token must be allowed
to access its output. Once the model is fetched, upload an image and select
**Classify image**.

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub. Do not commit `.env`, `.venv/`, trained artifacts
   in `model/`, datasets, or credentials.
2. In Streamlit Community Cloud, create an app from the repository, choose the
   correct branch, and set `app.py` as the entry point.
3. In the app's **Settings → Secrets**, add the following TOML, replacing the
   placeholder with your Kaggle API token:

   ```toml
   KAGGLE_API_TOKEN = "paste-your-kaggle-api-token-here"
   ```

   The local app reads the same variable from `.env`. Never commit either
   credential file or paste a real token into the README, source code, or chat.
4. Confirm the Kaggle notebook has completed successfully and that the token's
   Kaggle account can access its output. Open the deployed app and select
   **Fetch model from Kaggle**.

The model file is downloaded at runtime and is not included in this repository.
The deployment environment must support the TensorFlow version installed from
`requirements.txt`.

## Limitations

- The model only knows the four classes used during its training; other image
  types or data sources may produce unreliable outputs.
- A model score does not establish whether a person has a condition or its
  severity.
- Training data quality, class balance, evaluation methodology, and dataset
  representativeness affect model performance.
- Uploaded images are sent to the server running the app for processing. This
  prototype does not intentionally save them; avoid uploading identifiable or
  sensitive patient information.
