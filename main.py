import cv2
import re
import numpy as np
import fitz  # PyMuPDF
from fastapi import FastAPI, HTTPException, UploadFile, File
from rapidocr_onnxruntime import RapidOCR

app = FastAPI(
    title="Slip Gaji API",
    description="API Untuk Mengekstrak Nominal Uang dalam Slip Gaji.",
    version="1.1.0"
)
engine = RapidOCR() 

# Note: The ImageURLRequest Pydantic model is no longer needed

def process_receipt_image(img_bgr):
    result, _ = engine(img_bgr)

    if not result:
        return {"match_count": 0, "final_strings": []}

    full_text = ""
    box_mapping = []
    matched_items = []
    
    current_idx = 0
    for line in result:
        box = line[0]
        text = line[1].replace(',', '.') 
        
        start_idx = current_idx
        full_text += text + "\n"
        end_idx = len(full_text)
        
        box_mapping.append((start_idx, end_idx, box))
        current_idx = end_idx
        
    pattern = r"(?:Rp\.?\s?(?:0|[1-9]\d{0,2}(?:\.\d{3})*|\d+))|(?:[1-9]\d{0,2}(?:\.\d{3})+)"
    
    for match in re.finditer(pattern, full_text, re.IGNORECASE):
        match_str = match.group()
        match_end_pos = match.end()
        
        for start_idx, end_idx, box in box_mapping:
            if start_idx <= match_end_pos <= end_idx:
                br_x = box[2][0]
                br_y = box[2][1]
                matched_items.append({
                    "amount": match_str,
                    "x": float(br_x),
                    "y": float(br_y)
                })
                break
    
    # Filter logic: return bottom-right if > 2 matches, otherwise return all
    final_strings = []
    if matched_items:
        if len(matched_items) > 2:
            matched_items.sort(key=lambda item: (item["y"], item["x"]), reverse=True)
            final_strings = [matched_items[0]["amount"]]
        else:
            final_strings = [item["amount"] for item in matched_items]

    return {
        "match_count": len(matched_items),
        "final_strings": final_strings
    }

@app.post("/extract-salary")
async def extract_salary(file: UploadFile = File(...)):
    try:
        # Read the uploaded file directly into memory
        contents = await file.read()
        
        # Get the MIME type provided by the client's browser/request
        content_type = file.content_type.lower() if file.content_type else ""

        # --- BRANCH 1: Handle Images ---
        if content_type.startswith("image/"):
            nparr = np.frombuffer(contents, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img_bgr is None:
                raise HTTPException(status_code=400, detail="Could not decode the uploaded image.")

        # --- BRANCH 2: Handle PDFs ---
        elif content_type == "application/pdf":
            # Load the PDF directly from the byte stream
            doc = fitz.open(stream=contents, filetype="pdf")
            
            if doc.page_count == 0:
                raise HTTPException(status_code=400, detail="The PDF is empty.")
            
            # Grab the first page (Assuming salary slips are 1 page)
            page = doc[0] 
            
            # Render the page to a pixmap (image) at 150 DPI for good OCR quality
            pix = page.get_pixmap(dpi=150)
            
            # Convert the PyMuPDF pixmap to a NumPy array
            img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            
            # Convert RGB/RGBA to BGR format required by OpenCV & RapidOCR
            if pix.n == 4: # Has alpha channel
                img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
            else:          # Standard RGB
                img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        # --- BRANCH 3: Unsupported Formats ---
        else:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type: {content_type}. Please upload a valid image or PDF."
            )

        # Pass the resulting BGR image to your existing OCR pipeline
        return process_receipt_image(img_bgr)
        
    except HTTPException:
        raise # Re-raise FastAPI HTTPExceptions as-is
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {str(e)}")