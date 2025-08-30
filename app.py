{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "d8b7e014-2937-468a-986a-431393e6b28c",
   "metadata": {},
   "outputs": [],
   "source": [
    "from fastapi import FastAPI, UploadFile, Form\n",
    "from transformers import AutoProcessor, Kosmos2ForConditionalGeneration\n",
    "from PIL import Image\n",
    "import torch\n",
    "import re\n",
    "\n",
    "app = FastAPI()\n",
    "\n",
    "# Load model\n",
    "model_name = \"./kosmos2_local\"  # or \"microsoft/kosmos-2-patch14-224\"\n",
    "model = Kosmos2ForConditionalGeneration.from_pretrained(model_name)\n",
    "processor = AutoProcessor.from_pretrained(model_name)\n",
    "device = torch.device(\"cuda\" if torch.cuda.is_available() else \"cpu\")\n",
    "model.to(device)\n",
    "\n",
    "def clean_kosmos_output(text):\n",
    "    cleaned = re.sub(r\"<[^>]+>\", \"\", text)\n",
    "    cleaned = re.sub(r\"\\s+\", \" \", cleaned).strip()\n",
    "    return cleaned\n",
    "\n",
    "@app.get(\"/\")\n",
    "def root():\n",
    "    return {\"message\": \"Kosmos2 API is running!\"}\n",
    "\n",
    "@app.post(\"/ask\")\n",
    "async def ask(file: UploadFile, question: str = Form(...)):\n",
    "    image = Image.open(file.file).convert(\"RGB\")\n",
    "    prompt = f\"<grounding> {question}\"\n",
    "\n",
    "    inputs = processor(text=prompt, images=image, return_tensors=\"pt\").to(device)\n",
    "    with torch.no_grad():\n",
    "        generated_ids = model.generate(\n",
    "            pixel_values=inputs[\"pixel_values\"],\n",
    "            input_ids=inputs[\"input_ids\"],\n",
    "            attention_mask=inputs[\"attention_mask\"],\n",
    "            image_embeds_position_mask=inputs[\"image_embeds_position_mask\"],\n",
    "            max_new_tokens=64,\n",
    "        )\n",
    "\n",
    "    raw_output = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]\n",
    "    clean_answer = clean_kosmos_output(raw_output)\n",
    "\n",
    "    return {\"answer\": clean_answer}"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python [conda env:base] *",
   "language": "python",
   "name": "conda-base-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.10.16"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
