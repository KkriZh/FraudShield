from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from xml.sax.saxutils import escape

OUT = Path(__file__).with_name("FraudShield_Project_Guide.docx")
BLUE = "18345B"
TEAL = "0F8C79"
PALE = "EAF1F8"
GRAY = "5B6775"


def run(text, bold=False, color=None, size=22, italic=False):
    props = f'<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="{size}"/>'
    if bold:
        props += '<w:b/>'
    if italic:
        props += '<w:i/>'
    if color:
        props += f'<w:color w:val="{color}"/>'
    props += '</w:rPr>'
    pieces = str(text).split("\n")
    content = "<w:br/>".join(f'<w:t xml:space="preserve">{escape(piece)}</w:t>' for piece in pieces)
    return f'<w:r>{props}{content}</w:r>'


def para(text="", style="BodyText", bold=False, color=None, size=22, before=0, after=120, align=None, italic=False, page_before=False):
    ppr = f'<w:pStyle w:val="{style}"/><w:spacing w:before="{before}" w:after="{after}" w:line="276" w:lineRule="auto"/>'
    if align:
        ppr += f'<w:jc w:val="{align}"/>'
    if page_before:
        ppr += '<w:pageBreakBefore/>'
    return f'<w:p><w:pPr>{ppr}</w:pPr>{run(text,bold,color,size,italic)}</w:p>'


def bullet(label, text):
    return para(f"{label}  {text}", "BodyText", size=21, after=80)


def cell(text, header=False, width=2200):
    fill = BLUE if header else "F3F6F9"
    color = "FFFFFF" if header else "26374A"
    return (f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/><w:shd w:fill="{fill}"/><w:tcMar><w:top w:w="100" w:type="dxa"/><w:start w:w="120" w:type="dxa"/><w:bottom w:w="100" w:type="dxa"/><w:end w:w="120" w:type="dxa"/></w:tcMar></w:tcPr>'
            f'<w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>{run(text,header,color,18)}</w:p></w:tc>')


def table(headers, rows, widths=None):
    widths = widths or [int(9360 / len(headers))] * len(headers)
    borders = '<w:tblBorders><w:top w:val="single" w:sz="4" w:color="D5DEE8"/><w:left w:val="single" w:sz="4" w:color="D5DEE8"/><w:bottom w:val="single" w:sz="4" w:color="D5DEE8"/><w:right w:val="single" w:sz="4" w:color="D5DEE8"/><w:insideH w:val="single" w:sz="4" w:color="D5DEE8"/><w:insideV w:val="single" w:sz="4" w:color="D5DEE8"/></w:tblBorders>'
    xml = f'<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:tblLayout w:type="fixed"/>{borders}</w:tblPr><w:tblGrid>' + ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>'
    xml += '<w:tr>' + ''.join(cell(h, True, widths[i]) for i, h in enumerate(headers)) + '</w:tr>'
    for row in rows:
        xml += '<w:tr>' + ''.join(cell(str(v), False, widths[i]) for i, v in enumerate(row)) + '</w:tr>'
    return xml + '</w:tbl>'


def heading(text, level=1, page=False):
    return para(text, f"Heading{level}", color=BLUE, size=30 if level == 1 else 24, bold=True, before=130 if not page else 0, after=100, page_before=page)


body = []
# Cover
body += [para("FRAUDSHIELD  /  PROJECT WALKTHROUGH", "Kicker", color=TEAL, size=18, bold=True, before=900, after=320),
         para("A practical guide to\ntransaction risk screening", "Title", color=BLUE, size=46, bold=True, after=240),
         para("What the app does, how to use it, what each input means, and how a transaction moves through the model.", "Subtitle", color=GRAY, size=25, after=550),
         para("For project demos, class presentations, and first-time users", "BodyText", color=GRAY, size=21, after=180),
         para("FraudShield is a research and demonstration project. Its model score is a review signal, not proof of fraud.", "BodyText", color=TEAL, size=20, italic=True, after=0),
         '<w:p><w:pPr><w:spacing w:before="0" w:after="0"/></w:pPr><w:r><w:br w:type="page"/></w:r></w:p>']

# Page 2
body += [heading("1. What FraudShield does", 1),
         para("FraudShield takes a credit-card transaction represented by an amount and 28 anonymized model values. Its trained XGBoost classifier returns a fraud probability. At the configured threshold, the app marks the transaction for review. For a single transaction, SHAP adds the three strongest feature contributions to help explain the score.", size=22),
         heading("Start the app", 2),
         para("From the project folder, activate the virtual environment, install the project dependencies, and start FastAPI:", size=21),
         para(".venv\\Scripts\\Activate.ps1\npython -m pip install -r requirements.txt\npython -m uvicorn src.app:app --reload", "Code", size=19, after=120),
         para("Open http://127.0.0.1:8000 for the dashboard. The API reference is at http://127.0.0.1:8000/docs. Keep the terminal open while you use the app.", size=21),
         heading("Use the dashboard", 2),
         bullet("1.", "Choose Single transaction or Batch CSV."),
         bullet("2.", "For a single score, enter Amount, Time, and the V1–V28 values. Advanced inputs start at zero for demonstration."),
         bullet("3.", "Select Analyze transaction. Read the probability, threshold result, and top model signals."),
         bullet("4.", "For a batch, upload a CSV with Amount and V1–V28 numeric columns. Time is optional for batch scoring."),
         para("If the server reports that python-multipart is missing, run `python -m pip install -r requirements.txt` in the active environment and restart Uvicorn.", size=19, color=GRAY, italic=True)]

# Page 3
body += [heading("2. Inputs and outputs", 1, page=True),
         table(["Input", "What it represents", "How to use it"], [
             ("Amount", "Transaction amount in the source dataset’s units.", "Required. Enter a non-negative number."),
             ("Time", "Seconds from the start of the source dataset.", "Required by single-score API; accepted in the form. This trained model does not use it as a predictor."),
             ("V1–V28", "Anonymized PCA components: transformed numeric inputs from the original transaction data.", "Required. They are not human-readable transaction fields; use the source transformation or dataset values."),
             ("Class", "Historical target label: 0 for non-fraud, 1 for fraud.", "Training/evaluation only. Do not send it as a scoring feature."),
         ], [1450, 3900, 4010]),
         heading("What PCA means here", 2),
         para("PCA (principal component analysis) transforms many original transaction measurements into a smaller set of numeric components. The dataset hides the meaning of each component, so V7 does not mean a known business fact such as country or merchant type. A number can only be interpreted through the model; it cannot be entered accurately from ordinary transaction details alone.", size=21),
         heading("API routes", 2),
         table(["Route", "Purpose"], [
             ("GET /", "Serves the browser dashboard."),
             ("GET /health", "Reports that the API and XGBoost model loaded."),
             ("GET /api/summary", "Returns the threshold and model summary metadata."),
             ("POST /score", "Accepts one JSON transaction and returns probability, flag, threshold, and SHAP reasons."),
             ("POST /score/csv", "Accepts CSV upload; returns a probability and flag for each row. Maximum 5,000 rows."),
         ], [2600, 6760]),
         para("CSV headers must include Amount and V1 through V28. Extra columns are ignored. Values in model columns must be numeric and non-empty.", size=20, color=GRAY, italic=True)]

# Page 4
body += [heading("3. The project pipeline", 1, page=True),
         table(["Stage", "What happens", "Project file"], [
             ("1. Data", "Read the historical credit-card CSV. Class is the label; model predictors are Amount and V1–V28.", "data/creditcard.csv"),
             ("2. Train", "Fit XGBoost on labeled transactions. scale_pos_weight gives the rare fraud class more weight during training.", "src/train_xgboost.py"),
             ("3. Save", "Store the trained estimator and feature names so the API can load them at startup.", "models/xgboost.joblib"),
             ("4. Serve", "FastAPI validates a request, arranges model columns, and asks the estimator for a probability.", "src/app.py"),
             ("5. Explain", "For a single transaction, SHAP computes feature contributions. The app displays the three largest by absolute size.", "src/app.py"),
             ("6. Review", "Compare probability with the configured cutoff and return a flag for human review.", "Dashboard / API"),
         ], [1200, 5650, 2510]),
         heading("Pipeline at a glance", 2),
         para("Historical CSV + Class label  →  train XGBoost  →  save model bundle  →  FastAPI loads model  →  validate transaction  →  probability + SHAP  →  review flag", "Code", size=19, color=BLUE, after=170),
         heading("Other scripts", 2),
         bullet("train_baseline.py", "Fits a logistic-regression baseline for comparison."),
         bullet("evaluate.py", "Reports chronological holdout metrics and measures API latency."),
         bullet("eda.py", "Prints basic dataset size, label balance, missing values, and time range."),
         bullet("tests/test_api.py", "Checks API health, scoring response shape, and input validation."),
         para("Training needs the source CSV at data/creditcard.csv. It is excluded from Git because it is large. The existing model artifact lets the app run without retraining.", size=20, color=GRAY, italic=True)]

# Page 5
body += [heading("4. Model, imbalance, and threshold", 1, page=True),
         heading("Why XGBoost?", 2),
         para("XGBoost is a gradient-boosted decision-tree model. It combines many small trees and can learn non-linear patterns and interactions in tabular data. The project also trains logistic regression as a simpler baseline. XGBoost is the model loaded by the app.", size=22),
         heading("Why class weighting?", 2),
         para("Fraud is rare in the dataset. If a model treated every row equally, the much larger non-fraud class could dominate learning. The training script computes scale_pos_weight from the training split; the recorded XGBoost training metrics show a value near 545.4. This asks the learner to pay more attention to fraud examples. It does not mean 545 times more transactions are fraudulent.", size=21),
         heading("What the 87.2% threshold means", 2),
         para("The app flags a score when the model probability is at least 0.8720065355 (about 87.2%). This cutoff was chosen in the project’s evaluation workflow to target at least 90% precision on validation data while keeping recall as high as possible. Precision is the share of flagged transactions that were fraud in an evaluated sample. Recall is the share of all fraud cases the model found.", size=21),
         heading("Recorded held-out result", 2),
         table(["Measure", "Recorded XGBoost result", "Plain-language meaning"], [
             ("Average precision (PR-AUC)", "0.795", "Overall ranking quality under class imbalance; higher is better."),
             ("Precision at selected cutoff", "0.891", "About 89% of rows flagged in this holdout were fraud."),
             ("Recall at selected cutoff", "0.760", "The model found 57 of 75 fraud cases; it missed 18."),
             ("False positives", "7", "Non-fraud rows that were flagged in this holdout."),
         ], [2400, 1900, 5060]),
         para("These are saved project evaluation figures, not a promise about future transactions. The evaluation workflow selects the threshold on validation data; the saved app model is generated by the separate training script. Before production use, re-check the cutoff with the exact deployed model and current data. A probability is not automatically a calibrated real-world likelihood.", size=19, color=GRAY, italic=True)]

# Page 6
body += [heading("5. Reading an assessment", 1, page=True),
         table(["On screen", "Meaning"], [
             ("Fraud probability", "The model’s score for the fraud class, shown as a percentage from 0 to 100."),
             ("Flagged / Review", "The score meets or exceeds the 87.2% cutoff. It recommends review; it does not establish fraud."),
             ("Clear / Low risk", "The score is below the cutoff. It does not guarantee the transaction is safe."),
             ("Top model signals", "Three features with the largest absolute SHAP contribution for this prediction."),
             ("Positive SHAP value", "That feature pushed this model score toward fraud for this transaction."),
             ("Negative SHAP value", "That feature pushed this model score away from fraud for this transaction."),
         ], [2400, 6960]),
         heading("How to read a SHAP reason", 2),
         para("Each reason is a model contribution, not a cause. A positive contribution raises the model output relative to its baseline; a negative contribution lowers it. The size is useful for comparing signals within this prediction. Do not read V14 as a real-world event or infer that changing a feature would cause the same outcome.", size=21),
         heading("Important limitations", 2),
         bullet("Anonymized features", "V1–V28 are not understandable fields. A realistic score requires the same feature transformation as the source data."),
         bullet("Manual default", "The dashboard’s zero defaults are a demo payload, not a substitute for actual PCA values."),
         bullet("Screening only", "A false positive can inconvenience a legitimate customer; a false negative can miss fraud. Human review and other controls matter."),
         bullet("Dataset scope", "The model reflects its historical dataset and may not represent current fraud patterns or a production payment stream."),
         bullet("No calibration claim", "The returned probability comes from the estimator; the project does not establish that 20% means exactly one in five in a live population."),
         heading("Common questions", 2),
         para("Why is Class rejected by /score? It is the answer label used to train the model, so including it as an input would leak the answer. Why does Time not affect the score? The training feature list excludes Time. Why can’t I score from amount alone? The trained estimator expects Amount plus all 28 PCA components.", size=20)]

# Page 7
body += [heading("6. A short project presentation", 1, page=True),
         para("You can use this as a 60–90 second explanation:", size=22),
         para("“FraudShield is a credit-card transaction screening demo. It uses a trained XGBoost model to estimate fraud risk from the transaction amount and 28 anonymized PCA features. The API validates the inputs and returns a probability. A configurable threshold marks higher-scoring transactions for review, and SHAP lists the strongest model contributions for a single score. The dashboard supports one transaction at a time or a CSV batch. Because the dataset hides the meaning of the PCA features, the zero values in the form are only for demonstration; realistic scoring needs the original transformed values. A flag is a review signal, not proof of fraud.”", size=23, color=BLUE, italic=True, after=220),
         heading("Key terms", 2),
         table(["Term", "Simple definition"], [
             ("Classifier", "A model that estimates which class a record belongs to."),
             ("Feature", "An input value used by a model."),
             ("Label", "The known outcome used for training; here, Class 0 or 1."),
             ("PCA", "A method that transforms measurements into anonymized components."),
             ("Threshold", "A cutoff that turns a probability into a review flag."),
             ("SHAP", "A method for describing how inputs contribute to one model prediction."),
             ("False positive", "A legitimate transaction that the model flags."),
             ("False negative", "A fraudulent transaction that the model does not flag."),
         ], [2200, 7160]),
         para("Project files: src/app.py, src/train_xgboost.py, src/train_baseline.py, src/evaluate.py, src/eda.py, models/xgboost.joblib, metrics.json, and tests/test_api.py.", size=19, color=GRAY, after=0)]

document = ''.join(body)
document += '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1080" w:right="1440" w:bottom="1080" w:left="1440" w:header="500" w:footer="500"/><w:cols w:space="720"/></w:sectPr>'

styles = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="BodyText"><w:name w:val="Body Text"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="240" w:line="300" w:lineRule="auto"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="240" w:line="300" w:lineRule="auto"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="BodyText"/><w:pPr><w:keepNext/><w:spacing w:before="180" w:after="120"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="BodyText"/><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="80"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Kicker"><w:name w:val="Kicker"/><w:basedOn w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Code"><w:name w:val="Code"/><w:basedOn w:val="Normal"/><w:pPr><w:shd w:fill="EEF2F6"/><w:ind w:left="220"/><w:spacing w:before="80" w:after="140"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/></w:rPr></w:style>
</w:styles>'''

content_types = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>'''
rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'''
doc_rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>'''
core = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>FraudShield Project Guide</dc:title><dc:subject>How to use and explain the FraudShield project</dc:subject><dc:creator>FraudShield project</dc:creator></cp:coreProperties>'''
doc_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{document}</w:body></w:document>'''

OUT.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(OUT, "w", ZIP_DEFLATED) as zf:
    zf.writestr("[Content_Types].xml", content_types)
    zf.writestr("_rels/.rels", rels)
    zf.writestr("word/document.xml", doc_xml)
    zf.writestr("word/_rels/document.xml.rels", doc_rels)
    zf.writestr("word/styles.xml", styles)
    zf.writestr("docProps/core.xml", core)
print(OUT)
