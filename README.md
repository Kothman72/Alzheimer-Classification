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

1. **Prepare the data:** The Kaggle notebook reads MRI images organized into four
   folders/classes: `MildDemented`, `ModerateDemented`, `NonDemented`, and
   `VeryMildDemented`.
2. **Prepare the images:** Each image is resized to 128 × 128 pixels, represented
   as RGB, and scaled from pixel values in the 0–255 range to 0–1.
3. **Train the CNN:** The notebook trains a convolutional neural network and
   monitors validation performance. Its best checkpoint is saved as
   `best_model.keras` under `/kaggle/working/alzheimer_checkpoints`.
4. **Get the model:** The Streamlit app can download the notebook's output from
   Kaggle into the local `models/` folder. This happens only when **Fetch model
   from Kaggle** is selected.
5. **Run inference:** Upload a PNG or JPEG MRI image. The app applies the same
   image preparation used during training, runs the model, and displays its
   scores for the four classes.

The displayed scores are model outputs, not calibrated clinical probabilities.
The predicted class is only the model's best-scoring label; it is not a diagnosis.

## Project files

| File or folder | Purpose |
| --- | --- |
| `Alzheimer classification.ipynb` | Kaggle notebook for data preparation, training, and evaluation |
| `app.py` | Streamlit user interface and model inference |
| `requirements.txt` | Python libraries needed by the notebook and app |
| `.env` | Local Kaggle API token; keep this private and untracked |
| `models/` | Downloaded model output; ignored by Git |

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
streamlit run app.py
```

Select **Fetch model from Kaggle** in the sidebar. The Kaggle notebook must have
been run successfully, and the account associated with the token must be allowed
to access its output. Once the model is fetched, upload an image and select
**Classify image**.

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub. Do not commit `.env`, `.venv/`, `models/`, datasets,
   or credentials.
2. Create a Streamlit Community Cloud app from the repository and select `app.py`
   as the entry point.
3. Add the Kaggle token in the app's **Settings → Secrets**, using the format in
   [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example).
4. Open the deployed app and fetch the model from Kaggle.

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
