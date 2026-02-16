from flask import Flask, render_template, request, jsonify, send_file
import json
import re
import io
from difflib import SequenceMatcher

app = Flask(__name__)

# ─── Field Severity Config ────────────────────────────────────────────────────
# weight = how much this field counts in weighted accuracy
FIELD_SEVERITY = {
    # CRITICAL — clinical/billing errors here = claim rejection or patient harm
    "critical": {
        "weight": 3,
        "fields": [
            "diagnosis_code", "procedure_code", "npi",
            "medical_necessity_statement", "full_justification_text",
            "document_type", "dob", "signature_found", "signature_date"
        ]
    },
    # HIGH — patient identification errors
    "high": {
        "weight": 2,
        "fields": [
            "last_name", "first_name", "phone_number",
            "address", "postal_code", "gender", "name"
        ]
    },
    # MEDIUM — supporting/contextual data
    "medium": {
        "weight": 1,
        "fields": [
            "city", "state", "title", "company_name",
            "document_title", "document_format", "confidence",
            "extraction_note", "justification_location_valid",
            "signature_count", "page", "quantity",
            "time_required", "reasoning"
        ]
    }
}

# Sections to compare (skip raw_textract_data — it's noisy OCR metadata)
COMPARE_SECTIONS = ["document_classification", "extracted_fields"]

# ICD-10 pattern: Letter + 2 digits + optional dot + 1-4 alphanumerics
ICD10_PATTERN = re.compile(r'^[A-Z]\d{2}\.?\w{0,4}$', re.IGNORECASE)


def normalize_icd10(code):
    """Normalize ICD-10 code by removing dots and uppercasing for comparison."""
    if isinstance(code, str):
        return re.sub(r'[.\s]', '', code).upper()
    return code


def normalize_date(val):
    """Normalize date formats: 10/24/1962 == 10/24/62."""
    if not isinstance(val, str):
        return val
    m = re.match(r'^(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})$', val.strip())
    if m:
        month, day, year = m.groups()
        if len(year) == 2:
            year = "19" + year if int(year) > 30 else "20" + year
        return f"{int(month):02d}/{int(day):02d}/{year}"
    return val.strip()


def normalize_phone(val):
    """Strip all non-digits from phone numbers."""
    if isinstance(val, str):
        return re.sub(r'\D', '', val)
    return val


def normalize_value(val, field_key=""):
    """Apply field-specific normalization."""
    if val is None:
        return ""
    s = str(val).strip()
    fk = field_key.lower()

    if "diagnosis_code" in fk or "procedure_code" in fk:
        return normalize_icd10(s)
    if "dob" in fk or "date" in fk or "signature_date" in fk:
        return normalize_date(s)
    if "phone" in fk or "telephone" in fk:
        return normalize_phone(s)
    return s.lower()


def validate_icd10(code):
    """Return True if code looks like a valid ICD-10."""
    if not isinstance(code, str):
        return True
    return bool(ICD10_PATTERN.match(code.strip()))


def get_severity(field_key):
    """Return severity level and weight for a flattened field key."""
    field_name = field_key.split(".")[-1].lower()
    full_key = field_key.lower()
    for level, cfg in FIELD_SEVERITY.items():
        for f in cfg["fields"]:
            if f in field_name or f in full_key:
                return level, cfg["weight"]
    return "medium", 1


def similarity_score(a, b):
    """0-100 string similarity."""
    return round(SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio() * 100, 1)


def flatten_json(obj, parent_key="", sep="."):
    """Recursively flatten nested JSON to dot-notation."""
    items = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            nk = f"{parent_key}{sep}{k}" if parent_key else str(k)
            if isinstance(v, (dict, list)):
                items.update(flatten_json(v, nk, sep))
            else:
                items[nk] = v
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            nk = f"{parent_key}{sep}{i}" if parent_key else str(i)
            if isinstance(v, (dict, list)):
                items.update(flatten_json(v, nk, sep))
            else:
                items[nk] = v
    else:
        items[parent_key] = obj
    return items


def get_section(key):
    """Map a flat key to a human-readable section."""
    k = key.lower()
    if "patient" in k:               return "Patient"
    if "ordering_doctor" in k:       return "Ordering Doctor"
    if "equipments" in k:            return "Equipment / Diagnosis"
    if "justification" in k:         return "Justification"
    if "signatures" in k:            return "Signatures"
    if "header" in k:                return "Document Header"
    if "document_classification" in k: return "Document Classification"
    if "extra_keys" in k:            return "Extra Keys"
    if "clinical" in k:              return "Clinical"
    return "Other"


def compare_medical_json(ground_truth: dict, predicted: dict):
    """
    Medical-aware JSON comparison:
    - Only compares COMPARE_SECTIONS (skips raw_textract_data)
    - Normalizes ICD-10 codes, dates, phone numbers
    - Validates ICD-10 format
    - Assigns severity (critical / high / medium) to each field
    - Computes weighted accuracy
    - Returns section-level breakdowns
    """

    # Extract only the sections we care about
    gt_focus  = {s: ground_truth.get(s, {}) for s in COMPARE_SECTIONS}
    pred_focus = {s: predicted.get(s, {}) for s in COMPARE_SECTIONS}

    gt_flat   = flatten_json(gt_focus)
    pred_flat = flatten_json(pred_focus)

    gt_keys   = set(gt_flat.keys())
    pred_keys = set(pred_flat.keys())

    results = {
        "exact_matches": [],
        "normalized_matches": [],
        "fuzzy_matches": [],
        "mismatches": [],
        "missing_keys": [],
        "extra_keys": [],
    }

    # Per-section stats
    section_stats = {}

    # Weighted counters
    w_total = w_exact = w_norm = 0

    for key in sorted(gt_keys):
        gt_val = gt_flat[key]
        severity, weight = get_severity(key)
        section = get_section(key)

        if section not in section_stats:
            section_stats[section] = {"total": 0, "correct": 0, "fields": []}

        w_total += weight
        section_stats[section]["total"] += 1

        icd_warning = None
        if "diagnosis_code" in key.lower() and isinstance(gt_val, str):
            if not validate_icd10(gt_val):
                icd_warning = f"GT value '{gt_val}' may not be a valid ICD-10 code"

        if key not in pred_flat:
            results["missing_keys"].append({
                "key": key, "section": section,
                "ground_truth": gt_val, "severity": severity, "weight": weight
            })
            section_stats[section]["fields"].append({"key": key, "status": "missing"})
            continue

        pred_val = pred_flat[key]

        # Check ICD-10 validity for predicted too
        if "diagnosis_code" in key.lower() and isinstance(pred_val, str):
            if not validate_icd10(pred_val):
                icd_warning = (icd_warning or "") + f" | Predicted '{pred_val}' is NOT a valid ICD-10 code (missing dot?)"

        entry = {
            "key": key,
            "section": section,
            "ground_truth": gt_val,
            "predicted": pred_val,
            "severity": severity,
            "weight": weight,
            "similarity": similarity_score(gt_val, pred_val),
            "icd_warning": icd_warning
        }

        # Tier 1 — exact match
        if gt_val == pred_val:
            results["exact_matches"].append(entry)
            w_exact += weight
            w_norm  += weight
            section_stats[section]["correct"] += 1
            section_stats[section]["fields"].append({"key": key, "status": "exact"})
            continue

        # Tier 2 — normalized match (date / phone / ICD-10 / case)
        gt_norm   = normalize_value(gt_val,   key)
        pred_norm = normalize_value(pred_val, key)
        if gt_norm == pred_norm:
            entry["match_reason"] = _norm_reason(key)
            results["normalized_matches"].append(entry)
            w_norm  += weight
            section_stats[section]["correct"] += 1
            section_stats[section]["fields"].append({"key": key, "status": "normalized"})
            continue

        # Tier 3 — fuzzy match (≥85% similarity, for OCR typos)
        sim = similarity_score(gt_val, pred_val)
        if sim >= 85:
            entry["similarity"] = sim
            results["fuzzy_matches"].append(entry)
            section_stats[section]["fields"].append({"key": key, "status": "fuzzy"})
            continue

        # Tier 4 — mismatch
        results["mismatches"].append(entry)
        section_stats[section]["fields"].append({"key": key, "status": "mismatch"})

    for key in sorted(pred_keys - gt_keys):
        results["extra_keys"].append({
            "key": key, "section": get_section(key),
            "predicted": pred_flat[key],
            "severity": get_severity(key)[0],
            "weight": get_severity(key)[1]
        })

    # Compute accuracies
    total_gt = len(gt_keys)
    exact_count = len(results["exact_matches"])
    norm_count  = len(results["normalized_matches"])
    fuzzy_count = len(results["fuzzy_matches"])

    exact_accuracy    = round(exact_count / total_gt * 100, 2) if total_gt else 0
    clinical_accuracy = round((exact_count + norm_count) / total_gt * 100, 2) if total_gt else 0
    fuzzy_accuracy    = round((exact_count + norm_count + fuzzy_count) / total_gt * 100, 2) if total_gt else 0
    weighted_accuracy = round(w_norm / w_total * 100, 2) if w_total else 0

    # Section accuracy %
    for sec in section_stats:
        t = section_stats[sec]["total"]
        c = section_stats[sec]["correct"]
        section_stats[sec]["accuracy"] = round(c / t * 100, 1) if t else 0

    # Severity breakdown of mismatches
    severity_counts = {"critical": 0, "high": 0, "medium": 0}
    for m in results["mismatches"] + results["missing_keys"]:
        severity_counts[m["severity"]] = severity_counts.get(m["severity"], 0) + 1

    return {
        "summary": {
            "total_gt_keys":          total_gt,
            "total_pred_keys":        len(pred_keys),
            "exact_matches":          exact_count,
            "normalized_matches":     norm_count,
            "fuzzy_matches":          fuzzy_count,
            "mismatches":             len(results["mismatches"]),
            "missing_keys":           len(results["missing_keys"]),
            "extra_keys":             len(results["extra_keys"]),
            "exact_accuracy":         exact_accuracy,
            "clinical_accuracy":      clinical_accuracy,
            "fuzzy_accuracy":         fuzzy_accuracy,
            "weighted_accuracy":      weighted_accuracy,
            "sections_skipped":       ["raw_textract_data"],
            "severity_breakdown":     severity_counts,
        },
        "section_stats": section_stats,
        "details": results,
    }


def _norm_reason(key):
    k = key.lower()
    if "diagnosis_code" in k or "procedure_code" in k:
        return "ICD-10 normalized (dot/case ignored)"
    if "dob" in k or "date" in k:
        return "Date format normalized (e.g. 10/24/62 ≡ 10/24/1962)"
    if "phone" in k or "telephone" in k:
        return "Phone normalized (non-digits stripped)"
    return "Case / whitespace normalized"


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/compare", methods=["POST"])
def compare():
    if "ground_truth" not in request.files or "predicted" not in request.files:
        return jsonify({"error": "Both files are required."}), 400

    try:
        gt_data = json.loads(request.files["ground_truth"].read().decode('utf-8'), strict=False)
    except Exception as e:
        return jsonify({"error": f"Invalid Ground Truth JSON: {e}"}), 400

    try:
        pred_data = json.loads(request.files["predicted"].read().decode('utf-8'), strict=False)
    except Exception as e:
        return jsonify({"error": f"Invalid Predicted JSON: {e}"}), 400

    result = compare_medical_json(gt_data, pred_data)
    return jsonify(result)


@app.route("/bulk_compare", methods=["POST"])
def bulk_compare():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files uploaded."}), 400

    # Sort files into categories
    gt_files = {}
    pred_files = {}

    for f in files:
        filename = f.filename
        if not filename.lower().endswith(".json"):
            continue

        # Look for Ground Truth first: Output - ID - Amended.json
        # Case insensitive, handles optional spaces around dashes
        gt_match = re.search(r"Output\s*-\s*(.*?)\s*(?:-\s*)?Amended", filename, re.IGNORECASE)
        if gt_match:
            doc_id = gt_match.group(1).strip()
            gt_files[doc_id] = f
        else:
            # Predicted: Output - ID.json
            pred_match = re.search(r"Output\s*-\s*(.*?)\.json", filename, re.IGNORECASE)
            if pred_match:
                doc_id = pred_match.group(1).strip()
                pred_files[doc_id] = f

    results = {}
    missing_pairs = []

    all_ids = set(gt_files.keys()) | set(pred_files.keys())

    for doc_id in sorted(all_ids):
        if doc_id in gt_files and doc_id in pred_files:
            try:
                # Read and decode to use strict=False with loads
                gt_content = gt_files[doc_id].read().decode('utf-8')
                pred_content = pred_files[doc_id].read().decode('utf-8')
                gt_data = json.loads(gt_content, strict=False)
                pred_data = json.loads(pred_content, strict=False)
                comparison = compare_medical_json(gt_data, pred_data)
                results[doc_id] = comparison
            except Exception as e:
                results[doc_id] = {"error": str(e)}
        else:
            missing_pairs.append(doc_id)

    # Calculate overall summary
    total_docs = len(results)
    if total_docs > 0:
        avg_weighted = round(sum(r["summary"]["weighted_accuracy"] for r in results.values() if "summary" in r) / total_docs, 2)
        avg_clinical = round(sum(r["summary"]["clinical_accuracy"] for r in results.values() if "summary" in r) / total_docs, 2)
    else:
        avg_weighted = 0
        avg_clinical = 0

    return jsonify({
        "overall_summary": {
            "total_documents": total_docs,
            "average_weighted_accuracy": avg_weighted,
            "average_clinical_accuracy": avg_clinical,
            "missing_pairs": missing_pairs
        },
        "results": results
    })


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)