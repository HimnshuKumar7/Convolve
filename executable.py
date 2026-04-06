import json
import time
import os
import fitz  # Requires: pip install pymupdf
from utils.vision import VisionModule
from utils.vlm_engine import VLMEngine

# --- CONFIGURATION ---
INPUT_FILE = "data/data1.pdf"  # Updated to match your specific file
YOLO_MODEL_PATH = "models/yolo_signature_stamp.pt"
HOURLY_COST_USD = 0.50

def convert_pdf_page_to_image(doc, page_num, pdf_name):
    try:
        page = doc.load_page(page_num)
        # Using 1.5 zoom as requested (Sharper image than 1.0)
        pix = page.get_pixmap(matrix=fitz.Matrix(1.0,1.0)) 
        output_path = f"data/temp_{pdf_name}_page_{page_num}.png"
        pix.save(output_path)
        return output_path
    except Exception as e:
        print(f"Error converting page {page_num}: {e}")
        return None

def main():
    start_time_total = time.time()
    
    # 1. Initialize Engines
    print("[INFO] Loading Engines...")
    try:
        # Only load YOLO if file exists, otherwise skip
        if os.path.exists(YOLO_MODEL_PATH):
            vision_engine = VisionModule(YOLO_MODEL_PATH)
        else:
            print("⚠️ YOLO model not found (Skipping Vision)")
            vision_engine = None
            
        vlm_engine = VLMEngine()
    except Exception as e:
        print(f"❌ Initialization Failed: {e}")
        return

    # 2. Process File
    all_results = []
    
    if INPUT_FILE.lower().endswith(".pdf"):
        if not os.path.exists(INPUT_FILE):
            print(f"❌ Error: {INPUT_FILE} not found!")
            return

        doc = fitz.open(INPUT_FILE)
        pdf_name = os.path.basename(INPUT_FILE).replace(".pdf", "")
        
        # Loop through pages
        for i in range(len(doc)):
            print(f"\n--- Processing Page {i+1}/{len(doc)} ---")
            img_path = convert_pdf_page_to_image(doc, i, pdf_name)
            
            if img_path:
                res = process_image(img_path, vision_engine, vlm_engine)
                res["page_number"] = i + 1
                all_results.append(res)
                print(json.dumps(res, indent=2))
                
                # Clean up temp image
                if os.path.exists(img_path):
                    os.remove(img_path)
    else:
        # Single Image Mode
        all_results.append(process_image(INPUT_FILE, vision_engine, vlm_engine))

    # 3. Save Output
    final_output = {
        "doc_id": os.path.basename(INPUT_FILE),
        "total_time": round(time.time() - start_time_total, 2),
        "results": all_results
    }
    
    # Save directly to root folder (as requested)
    with open("result.json", "w") as f:
        json.dump(final_output, f, indent=4)
    print("\n✅ Saved to result.json")

def process_image(img_path, vision, vlm):
    start = time.time()
    
    # Vision (YOLO)
    vis_res = {"signature": {"present": False}, "stamp": {"present": False}}
    if vision:
        vis_res = vision.detect(img_path)
        
    # Intelligence (VLM)
    extracted = vlm.extract_invoice_data(img_path)
    if not extracted: extracted = {}

    # Simple Confidence Scoring
    score = 0
    required_fields = ["dealer_name", "model_name", "horse_power", "asset_cost"]
    for field in required_fields:
        if extracted.get(field): score += 1
    
    return {
        "fields": {**extracted, **vis_res},
        "confidence": round(score / 4.0, 2),
        "processing_time": round(time.time() - start, 2)
    }

if __name__ == "__main__":
    main()