import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import json
import re

class VLMEngine:
    def __init__(self):  # <--- No arguments here anymore
        print("[INFO] Loading Qwen2.5-VL-3B-Instruct...")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")

    def extract_invoice_data(self, image_path):
        prompt_text = """
        Analyze this invoice image and extract the following details into a JSON format:
        
        1. **dealer_name**: Name of the tractor dealer (top header).
        2. **model_name**: Model of the tractor (e.g., 'Mahindra 575', 'Swaraj 744').
        3. **horse_power**: HP value (e.g., 50).
        4. **asset_cost**: The Grand Total amount.

        Return ONLY this JSON object:
        {
            "dealer_name": "string",
            "model_name": "string",
            "horse_power": int,
            "asset_cost": int
        }
        """

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt_text}
                ],
            }
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt"
        ).to(self.model.device)

        generated_ids = self.model.generate(**inputs, max_new_tokens=512)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return self.clean_and_validate(output_text)

    def clean_and_validate(self, raw_text):
        try:
            if "```json" in raw_text:
                json_str = raw_text.split("```json")[1].split("```")[0].strip()
            elif "{" in raw_text:
                start = raw_text.find("{")
                end = raw_text.rfind("}") + 1
                json_str = raw_text[start:end]
            else:
                return {}

            data = json.loads(json_str)

            # Simple cleaning (removing commas/text from numbers)
            if data.get("asset_cost"):
                clean_cost = re.sub(r'[^\d]', '', str(data["asset_cost"]))
                data["asset_cost"] = int(clean_cost) if clean_cost else None

            if data.get("horse_power"):
                hp_match = re.search(r'\d+', str(data["horse_power"]))
                data["horse_power"] = int(hp_match.group()) if hp_match else None

            return data

        except Exception as e:
            print(f"[WARN] JSON Parsing failed: {e}")
            return {}