from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import time

app = Flask(__name__)
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

@app.route('/translate', methods=['POST'])
def translate():
    start_time = time.time()
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400

    article = data['text']
    source_lang = data.get('source_lang', 'ja')
    target_lang = data.get('target_lang', 'vi')

    lang_map = {
        'ja': 'jpn_Jpan',
        'vi': 'vie_Latn',
        'en': 'eng_Latn'
    }

    if source_lang not in lang_map or target_lang not in lang_map:
        return jsonify({'error': 'Unsupported language pair'}), 400

    tokenizer.src_lang = lang_map[source_lang]
    tokenizer.tgt_lang = lang_map[target_lang]

    prompt = f"Translate from {lang_map[source_lang]} to {lang_map[target_lang]}: {article}"

    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    max_length = 256 
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(lang_map[target_lang])

    try:
        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=max_length,
            num_beams=2,  # Reduced num_beams for faster processing
            early_stopping=True
        )
        translated_text = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]

        translated_text = translated_text.replace("\n\n", "\n").strip()

        end_time = time.time()
        inference_time = end_time - start_time

        return jsonify({
            'translated_text': translated_text,
            'inference_time': f"{inference_time:.2f}s",
            'device': "GPU" if torch.cuda.is_available() else "CPU"
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
