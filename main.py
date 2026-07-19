import cv2
import re
import numpy as np
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rapidocr_onnxruntime import RapidOCR

app = FastAPI(title="Slip Gaji API")
engine = RapidOCR() 

# Define the expected JSON input structure
class ImageURLRequest(BaseModel):
    url: str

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
async def extract_salary(request: ImageURLRequest):
    try:
        # Fetch the image bytes from the Supabase signed URL asynchronously
        async with httpx.AsyncClient() as client:
            response = await client.get(request.url)
            
            # Ensure the request was successful
            response.raise_for_status()

            # Verify it's actually an image (optional but recommended)
            content_type = response.headers.get("Content-Type", "")
            if not content_type.startswith("image/"):
                raise HTTPException(status_code=400, detail="The URL provided does not point to a valid image file.")
            
            contents = response.content

        # Decode the image directly from memory
        nparr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Could not decode the downloaded image.")
            
        return process_receipt_image(img_bgr)
        
    except httpx.RequestError as e:
        raise HTTPException(status_code=400, detail=f"Network error while fetching the image: {str(e)}")
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=f"Failed to fetch image. Status: {e.response.status_code}")
    except HTTPException:
        raise  # Re-raise FastAPIs HTTPExceptions to prevent them from being caught by the generic Exception block
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {str(e)}")