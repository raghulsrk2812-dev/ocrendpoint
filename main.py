import os
import re
import uuid
import functions_framework
from flask import jsonify, make_response, request
import vertexai
from vertexai.generative_models import GenerativeModel, Part

# --- Vertex AI Init ---
PROJECT_ID = os.environ.get('PROJECT_ID', 'ocrimage-472106')
LOCATION = "us-central1"
vertexai.init(project=PROJECT_ID, location=LOCATION)

# Use a model your project has access to
model = GenerativeModel("publishers/google/models/gemini-2.5-flash")

# In-memory storage for results, keyed by request_id (resets on instance restart)
latest_data = {}

def _try_parse_response_text(resp_text: str):
    """
    Robustly parse Gemini response text.
    Returns (name, bill_no, total) — empty strings when missing.
    """
    if not resp_text:
        return "", "", ""

    # Remove ``` fences and language token like ```json
    cleaned = re.sub(r"```(?:\w*\n)?", "", resp_text).strip()
    cleaned = cleaned.replace("```", "").strip()

    # Try to extract a {...} JSON substring
    m = re.search(r"\{[\s\S]*?\}", cleaned)
    if m:
        json_text = m.group(0)
        try:
            import json
            parsed = json.loads(json_text)
            def clean_val(v):
                if v is None:
                    return ""
                if isinstance(v, (list, dict)):
                    return json.dumps(v, ensure_ascii=False)
                s = str(v).strip()
                return s.strip('\'" ,\n\r\t')
            name = clean_val(parsed.get("name") or parsed.get("customer_name") or parsed.get("customer") or "")
            bill_no = clean_val(parsed.get("bill_no") or parsed.get("invoice") or parsed.get("order_id") or parsed.get("order_uid") or parsed.get("invoice_no") or "")
            total = clean_val(parsed.get("total") or parsed.get("amount") or parsed.get("total_amount") or "")
            return name, bill_no, total
        except Exception:
            pass

    # Regex fallback
    name, bill_no, total = "", "", ""
    m = re.search(r"(?:Customer\s*Name|Customer|^Name|\"name\")\s*[:\-]?\s*['\"]?\s*([^'\",\n\r]+)", cleaned, re.IGNORECASE)
    if m:
        name = m.group(1).strip().strip('\'" ,')
    m = re.search(r"(?:Bill\s*No|Invoice\s*No|Invoice|Order\s*ID|Order\s*UID|Order\s*No|\"bill_no\")\s*[:\-]?\s*['\"]?\s*([A-Za-z0-9\-\_#]+)", cleaned, re.IGNORECASE)
    if m:
        bill_no = m.group(1).strip().strip('\'" ,')
    m = re.search(r"(?:Total\s*Amount|Bill\s*Total|Total\s*Price|Grand\s*Total|Amount\s*Due|Total|\"total\")\s*[:\-]?\s*(?:Rs\.?\s*|INR\s*|₹\s*)?['\"]?\s*([0-9\.,]+)", cleaned, re.IGNORECASE)
    if m:
        total = m.group(1).strip().strip('\'" ,')
    if not total:
        amounts = re.findall(r"(?:Rs\.?\s*|INR\s*|₹\s*)['\"]?\s*([0-9\.,]+)", cleaned, re.IGNORECASE)
        if amounts:
            total = amounts[-1].strip().strip('\'" ,')
    return name, bill_no, total

@functions_framework.http
def OCR_endpoint_function(request):

    try:
        global latest_data

        if request.path == '/' and request.method == 'GET':
            html = """
            <!DOCTYPE htm
            <html>
            <head>
                <title>OCR Upload</title>
            </head>
            <body>
                <h3>Upload Bill/Invoice</h3>
                <form action="/OCR_endpoint_function/extract" method="post" enctype="multipart/form-data">
                    <input type="file" name="file" accept=".pdf,.png,.jpg,.jpeg">
                    <input type="submit" value="Upload and Extract">
                </form>
                <p>Note: After uploading, use the returned request_id to fetch results.</p>
                <p>Example: <a href="/OCR_endpoint_function/get_name?request_id=your-request-id">Get Latest Name</a></p>
                <p>Example: <a href="/OCR_endpoint_function/get_bill_no?request_id=your-request-id">Get Latest Bill No</a></p>
                <p>Example: <a href="/OCR_endpoint_function/get_total?request_id=your-request-id">Get Latest Total</a></p>
            </body>
            </html>
            """
            return make_response(html)

        elif request.path == '/extract' and request.method == 'POST':
            if 'file' not in request.files:
                return make_response(jsonify({"error": "No file part"}), 400)
            file = request.files['file']
            if file.filename == '':
                return make_response(jsonify({"error": "No selected file"}), 400)

            content = file.read()
            filename = file.filename
            incoming_ext = os.path.splitext(filename)[1].lower()
            ext = incoming_ext.lstrip('.')

            if ext == 'pdf':
                mime_type = 'application/pdf'
            elif ext in ('png', 'jpg', 'jpeg'):
                mime_type = f'image/{ext}'
            else:
                return make_response(jsonify({"error": "Unsupported file type"}), 400)

            if len(content) > 32 * 1024 * 1024:  # 32MB limit
                return make_response(jsonify({"error": "File too large, max 32MB"}), 400)

            image_part = Part.from_data(mime_type=mime_type, data=content)
            prompt_text = (
                "You are an OCR assistant. From this bill/invoice image, extract:\n\n"
                "- Customer Name\n"
                "- Bill No / Invoice No / Order ID\n"
                "- Total Amount\n\n"
                "Return EXACTLY a JSON object with keys: name, bill_no, total. No extra text.\n"
            )

            response = model.generate_content([prompt_text, image_part])
            resp_text = (response.text or "").strip()
            name, bill_no, total = _try_parse_response_text(resp_text)

            # Generate unique request ID
            request_id = str(uuid.uuid4())

            # Store data in memory with request_id
            latest_data[request_id] = {
                "filename": filename,
                "name": name,
                "bill_no": bill_no,
                "total": total,
                "raw_text": resp_text
            }

            # Limit memory usage (keep last 100 results)
            if len(latest_data) > 100:
                oldest_key = next(iter(latest_data))
                del latest_data[oldest_key]

            return make_response(jsonify({"request_id": request_id, **latest_data[request_id]}))

        elif request.path == '/get_name' and request.method == 'GET':
            request_id = request.args.get('request_id')
            if not request_id or request_id not in latest_data:
                return make_response(jsonify({"error": "No data available or invalid request_id"}), 404)
            return make_response(jsonify({"name": latest_data[request_id].get('name', '')}))

        elif request.path == '/get_bill_no' and request.method == 'GET':
            request_id = request.args.get('request_id')
            if not request_id or request_id not in latest_data:
                return make_response(jsonify({"error": "No data available or invalid request_id"}), 404)
            return make_response(jsonify({"bill_no": latest_data[request_id].get('bill_no', '')}))

        elif request.path == '/get_total' and request.method == 'GET':
            request_id = request.args.get('request_id')
            if not request_id or request_id not in latest_data:
                return make_response(jsonify({"error": "No data available or invalid request_id"}), 404)
            return make_response(jsonify({"total": latest_data[request_id].get('total', '')}))

        else:
            return make_response(jsonify({"error": "Not Found"}), 404)

    except Exception as e:
        return make_response(jsonify({"error": str(e)}), 500)


# For local testing:
# functions-framework --target=OCR_endpoint_function --host=localhost --port=8000 --debug
# youtube/ https://www.youtube.com/watch?v=QD4y1_-vx64 11.44