# Local Doctor Support: MRI and Report Assistant

A homework prototype for the AII452 course. It reads a patient report, and an MRI image if there is one, with the Qwen2.5-VL model on your own computer, and writes a structured draft for a doctor to review.

> [!WARNING]
> This is not a medical device. Its output is not a diagnosis, can be wrong, and must not be used for real patients.

> [!IMPORTANT]
> **The code in this repository does not start yet.** `app.py` and `app_tk.py` both import `highlight.py`, which has not been uploaded. Without it, Python stops with `ModuleNotFoundError: No module named 'highlight'`. The file must provide `GROUND_PROMPT`, `parse_boxes` and `draw_highlight`.

## What it does

- Keeps patients and their records in a local SQLite database.
- Analyses an MRI together with the report, or the report alone when there is no image.
- Answers under fixed headings: findings, report summary, recommendations for the doctor, and a conclusion that says the decision belongs to the doctor.
- Asks the model where the suspected area is and marks it in red on a copy of the image.
- Shows a patient's history, exports the latest analysis as a PDF, and deletes records or patients after a confirmation.

## Two interfaces

| | `app.py` | `app_tk.py` |
|---|---|---|
| Interface | Gradio, in the browser | Tkinter desktop window |
| Extra package | `gradio` | none |
| Model loading | before the page opens | in the background, after the window opens |
| Uploaded MRI | a copy is saved in `mr_goruntuleri/` | only the path of the original is stored |
| PDF | saved in `reports/` | you choose where to save it |

Both use the same database and the same prompts.

## Installation

```bash
python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
pip install torch transformers accelerate qwen-vl-utils pillow gradio
```

Then run one of the two:

```bash
python app.py
python app_tk.py
```

The first run downloads `Qwen/Qwen2.5-VL-3B-Instruct` from Hugging Face, which is several GB. A GPU is strongly recommended; on a CPU an analysis can be very slow. To use another size, change `MODEL_ID` at the top of the file.

`baslat.bat` starts `app_tk.py`, but it contains the folder path of the original computer. Change its `cd` line to your own folder first.

## Demo data

All patients are fictional and generated from templates.

| File | Contents |
|---|---|
| `hastalar.db` | the database the apps open: 25 patients with Turkish reports and 7 saved analyses |
| `patients_english_sample.db` | 25 patients with English reports, not analysed yet |

To use the English data, replace `hastalar.db` with a copy of `patients_english_sample.db`. To add more fictional patients to `hastalar.db`:

```bash
python seed_db.py        # adds 20
python seed_db.py 50     # adds 50
```

The MRI images behind the saved analyses are not in the repository, so those records show text only.

## How it works

```
report (+ MRI) -> Qwen2.5-VL -> written analysis ----------------+
                                                                 +-> SQLite -> history, PDF
MRI -> Qwen2.5-VL -> box coordinates -> red highlight on a copy -+
```

- Images are limited to 768 × 28 × 28 pixels before they reach the model, which keeps memory use down.
- The model gives box coordinates for the resized image, and the app converts them back to the original size.
- If marking the area fails, the written analysis is still saved.
- `pdf_report.py` builds the PDF itself, using only Pillow.

## Files

```
app.py                       Gradio version
app_tk.py                    Tkinter version
pdf_report.py                PDF writer
seed_db.py                   adds fictional patients
baslat.bat                   Windows launcher for app_tk.py
hastalar.db                  demo database used by the apps
patients_english_sample.db   English demo database
```

## Limitations

- The model has not been tested against real diagnoses. The percentages, the red area and the treatment suggestions are estimates.
- There is no login, and the database is not encrypted.
- Deleting a patient in `app_tk.py` leaves the highlighted image files in `mr_goruntuleri/`. `app.py` deletes them.
- The PDF uses a basic font: the Turkish letters ş, ğ and ı are written as s, g and i.
